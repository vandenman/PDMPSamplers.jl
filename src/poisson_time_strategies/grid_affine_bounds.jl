function _curvature_bound_value(value)
    value === nothing && return nothing
    value isa Real || throw(ArgumentError(
        "curvature_bound must be nothing, a finite number, or return one; got $(typeof(value))"))
    isfinite(value) || throw(ArgumentError("curvature_bound must be finite, got $(value)"))
    return Float64(value)
end

function _evaluate_curvature_bound(curvature_bound, state::AbstractPDMPState, flow::ContinuousDynamics,
    a::Real, b::Real, stats::Union{AbstractStatisticCounter,Nothing})
    curvature_bound === nothing && return nothing
    curvature_bound isa Real && return _curvature_bound_value(curvature_bound)
    stats !== nothing && (_inc_counter_grid_certificate_calls(stats))
    value = _curvature_bound_value(curvature_bound(state, flow, a, b))
    value === nothing && stats !== nothing && (_inc_counter_grid_certificate_fallbacks(stats, 1))
    return value
end

function _affine_cell_tolerances(a::Real, b::Real, y_a::Real, y_b::Real, d_a::Real, d_b::Real, M::Real)
    h = b - a
    rate_scale = max(1.0, abs(float(y_a)), abs(float(y_b)), abs(float(M)))
    slope_scale = max(1.0, abs(float(d_a)), abs(float(d_b)), rate_scale / max(abs(float(h)), eps(Float64)))
    time_scale = max(1.0, abs(float(a)), abs(float(b)), abs(float(h)))
    rate_tol = 256 * eps(Float64) * rate_scale
    slope_tol = 256 * eps(Float64) * slope_scale
    time_tol = 256 * eps(Float64) * time_scale
    area_tol = 256 * eps(Float64) * rate_scale * max(abs(float(h)), eps(Float64))
    return rate_tol, slope_tol, time_tol, area_tol
end

function _rate_flat_upper(a::Real, b::Real, g_a::Real, g_b::Real, dg_a::Real, dg_b::Real, L)
    h = b - a
    if !(isfinite(a) && isfinite(b) && isfinite(g_a) && isfinite(g_b) &&
         isfinite(dg_a) && isfinite(dg_b) && isfinite(L) && h > 0)
        return Inf
    end
    _, slope_tol, time_tol, _ =
        _affine_cell_tolerances(a, b, g_a, g_b, dg_a, dg_b, max(abs(g_a), abs(g_b)))

    Lbar = max(float(L), 0.0)
    beta_a = dg_a + 0.5 * Lbar * h
    beta_b = dg_b - 0.5 * Lbar * h
    alpha_a = g_a
    alpha_b = g_b - beta_b * h

    candidates = Float64[0.0, h]
    denom = beta_a - beta_b
    if abs(denom) > slope_tol
        s_star = (alpha_b - alpha_a) / denom
        if s_star > time_tol && s_star < h - time_tol
            push!(candidates, s_star)
        end
    end

    M = 0.0
    for s in candidates
        M = max(M, min(alpha_a + beta_a * s, alpha_b + beta_b * s))
    end
    return max(M, 0.0)
end


rate_and_derivative(state::AbstractPDMPState, flow::ContinuousDynamics, provider, ::AbstractVector) =
    rate_and_derivative(state, flow, provider)

function _rate_and_derivative_or_throw(
    ::NoGridBoundaryProbe,
    state::AbstractPDMPState,
    flow::ContinuousDynamics,
    provider,
    args...;
    t_valid::Float64,
    t_invalid::Float64,
)
    return rate_and_derivative(state, flow, provider, args...)
end

function _rate_and_derivative_or_throw(
    probe_failure_handler::GridBoundaryProbeHandler,
    state::AbstractPDMPState,
    flow::ContinuousDynamics,
    provider,
    args...;
    t_valid::Float64,
    t_invalid::Float64,
)
    try
        return rate_and_derivative(state, flow, provider, args...)
    catch err
        _rethrow_grid_probe_error(probe_failure_handler, state, err, t_valid, t_invalid)
    end
end


# On a fixed face with an affine potential gradient, the signed Boomerang
# rate is a linear combination of cos(t), sin(t), cos(2t), sin(2t). The
# quadratic part has no constant term because its matrix is symmetric.
# With c + i*s = exp(i*h/2), set t = 2arg(u + v*(c + i*s)), u,v >= 0.
# Multiplying by (u² + 2c*u*v + v²)² gives a homogeneous quartic. In order
# u⁴ through v⁴ its coefficients divided by those of the denominator are
# y0, p1, p2, p3, y1. Positive weights make their maximum an upper bound.
# For nonlinear gradients or approximate derivatives this is an estimate.
@inline function _harmonic_cell_upper(h, y0, y1, d0, d1)
    s,c = sincos(0.5h)
    k = s / (2c)
    p1 = y0 + k*d0
    p3 = y1 - k*d1
    c2 = c*c
    p2 = 1.5*((4c2-1)*(y0+y1) + 2c*s*(d0-d1)) / (1+2c2)^2
    return max(y0,p1,p2,p3,y1)
end

# Keep the existing tangent estimate for non-quadratic targets whenever
# it is more conservative. Ordinary cells need no extra target evaluations.
@inline function _signed_cell_upper(flow, a, b, y0, y1, d0, d1)
    upper = _tangent_intersection_bound(a,b,y0,y1,d0,d1)
    if flow isa AnyBoomerang
        upper = max(upper, _harmonic_cell_upper(b-a,y0,y1,d0,d1))
    end
    return pos(upper)
end

# Keep the proposal grid unchanged. Probe long numerical cells internally
# at most 1/8 time unit apart. This empirical spacing guards against rapid
# nonlinear changes seen on sticky trajectories, not arbitrary curvature.
function _wide_boomerang_upper(state, scratch, flow, provider, probe, stats,
        a, b, y0, y1, d0, d1, n)
    bound = 0.0
    left = a
    for j in 1:n
        right = j == n ? b : a + (b-a)*(j/n)
        if j == n
            y,d = y1,d1
        else
            copyto!(scratch,state)
            move_forward_time!(scratch,right,flow)
            if stats !== nothing
                _inc_counter_grid_endpoint_evaluations(stats)
                _inc_counter_grid_endpoint_gradient_calls(stats)
                _inc_counter_grid_endpoint_hessian_calls(stats)
            end
            y,d = _rate_and_derivative_or_throw(probe,scratch,flow,provider;
                t_valid=left,t_invalid=right)
        end
        bound = max(bound,_signed_cell_upper(flow,left,right,y0,y,d0,d))
        left,y0,d0 = right,y,d
    end
    copyto!(scratch,state)
    move_forward_time!(scratch,b,flow)
    return bound
end

function construct_rate_bound_grid!(
    pcb::PiecewiseConstantBound,
    state::AbstractPDMPState,
    flow::Union{
        BouncyParticle,
        AnyBoomerang,
        PreconditionedDynamics{<:AbstractPreconditioner,<:BouncyParticle},
    },
    provider,
    curvature_bound;
    cached_gradient::Union{AbstractVector,Nothing}=nothing,
    early_stop_threshold::Float64=Inf,
    state_cache::Union{AbstractPDMPState,Nothing}=nothing,
    stats::Union{AbstractStatisticCounter,Nothing}=nothing,
    max_time::Float64=Inf,
    probe_failure_handler::GridBoundaryProbe=NoGridBoundaryProbe(),
    start_cell::Integer=1,
    initial_integral::Float64=0.0,
    rate_value_buf::Union{Vector{Float64},Nothing}=nothing,
    rate_derivative_buf::Union{Vector{Float64},Nothing}=nothing,
)
    t_grid = pcb.t_grid
    Λ_vals = pcb.Λ_vals
    y_vals = pcb.y_vals
    d_vals = pcb.d_vals
    N = length(Λ_vals)
    state_t = state_cache === nothing ? copy(state) : (copyto!(state_cache, state); state_cache)
    iszero(t_grid[1]) || error("t_grid[1] must be zero, got $(t_grid[1])")

    n_time_cells = _grid_cell_count(t_grid, N, max_time)
    start_cell = clamp(Int(start_cell), 1, N + 1)
    start_cell > n_time_cells && return start_cell - 1
    used_batched_derivatives = probe_failure_handler isa NoGridBoundaryProbe &&
        _supports_rate_derivatives(provider, flow) && n_time_cells > 0
    loaded_batched_points = start_cell == 1 ? 0 : start_cell
    if start_cell > 1
        move_forward_time!(state_t, t_grid[start_cell], flow)
    elseif used_batched_derivatives
        loaded_batched_points = _load_rate_derivatives!(
            pcb, provider, state, flow, 1, n_time_cells + 1, loaded_batched_points, stats, state_t)
    elseif cached_gradient === nothing
        if stats !== nothing
            _inc_counter_grid_endpoint_evaluations(stats)
            _inc_counter_grid_endpoint_gradient_calls(stats)
            _inc_counter_grid_endpoint_hessian_calls(stats)
        end
        y_vals[1], d_vals[1] = _rate_and_derivative_or_throw(
            probe_failure_handler, state_t, flow, provider; t_valid=0.0, t_invalid=0.0)
    else
        if stats !== nothing
            _inc_counter_grid_cached_endpoint_reuses(stats)
            _inc_counter_grid_endpoint_hessian_calls(stats)
        end
        y_vals[1], d_vals[1] = _rate_and_derivative_or_throw(
            probe_failure_handler, state_t, flow, provider, cached_gradient; t_valid=0.0, t_invalid=0.0)
    end

    cumulative_integral = initial_integral
    N_evaluated = N
    for i in (start_cell + 1):(N + 1)
        if t_grid[i - 1] >= max_time
            for j in (i - 1):N
                Λ_vals[j] = 0.0
            end
            N_evaluated = i - 2
            if stats !== nothing
                _inc_counter_grid_points_skipped(stats, N - N_evaluated)
            end
            break
        end

        Δt = t_grid[i] - t_grid[i - 1]
        if used_batched_derivatives
            loaded_batched_points = _load_rate_derivatives!(
                pcb, provider, state, flow, i, n_time_cells + 1, loaded_batched_points, stats, state_t)
        else
            move_forward_time!(state_t, Δt, flow)
            if stats !== nothing
                _inc_counter_grid_endpoint_evaluations(stats)
                _inc_counter_grid_endpoint_gradient_calls(stats)
                _inc_counter_grid_endpoint_hessian_calls(stats)
            end
            y_vals[i], d_vals[i] = _rate_and_derivative_or_throw(
                probe_failure_handler, state_t, flow, provider; t_valid=t_grid[i - 1], t_invalid=t_grid[i])
        end

        cell = i - 1
        a = t_grid[cell]
        b = t_grid[cell + 1]
        L_value = _evaluate_curvature_bound(
            curvature_bound, state, flow, a, b, stats)
        y0,y1 = y_vals[cell],y_vals[cell+1]
        d0,d1 = d_vals[cell],d_vals[cell+1]
        max_width = 0.125
        M = if L_value !== nothing
            _rate_flat_upper(a,b,y0,y1,d0,d1,L_value)
        elseif flow isa AnyBoomerang && Δt > max_width
            _wide_boomerang_upper(state,state_t,flow,provider,probe_failure_handler,
                stats,a,b,y0,y1,d0,d1,ceil(Int,Δt/max_width))
        else
            _signed_cell_upper(flow,Float64(a),Float64(b),y0,y1,d0,d1)
        end
        Λ_vals[cell] = M

        cell_area = M * Δt

        cumulative_integral += cell_area
        if cumulative_integral >= early_stop_threshold && i <= N
            N_evaluated = i - 1
            for j in i:N
                Λ_vals[j] = 0.0
            end
            if stats !== nothing
                _inc_counter_grid_early_stops(stats)
                _inc_counter_grid_points_skipped(stats, N - N_evaluated)
            end
            break
        end
    end

    if stats !== nothing
        _inc_counter_grid_builds(stats)
        _inc_counter_grid_points_evaluated(stats, start_cell == 1 ?
            (N_evaluated > 1 ? N_evaluated - 1 : N_evaluated) : N_evaluated)
    end
    return N_evaluated
end

function construct_rate_bound_grid!(
    pcb::PiecewiseConstantBound,
    state::AbstractPDMPState,
    flow::Union{
        ZigZag,
        PreconditionedDynamics{<:DiagonalPreconditioner,<:ZigZag},
        PreconditionedDynamics{DensePreconditioner,<:ZigZag},
    },
    provider,
    curvature_bound;
    cached_gradient::Union{AbstractVector,Nothing}=nothing,
    early_stop_threshold::Float64=Inf,
    state_cache::Union{AbstractPDMPState,Nothing}=nothing,
    stats::Union{AbstractStatisticCounter,Nothing}=nothing,
    max_time::Float64=Inf,
    probe_failure_handler::GridBoundaryProbe=NoGridBoundaryProbe(),
    start_cell::Integer=1,
    initial_integral::Float64=0.0,
    rate_value_buf::Union{Vector{Float64},Nothing}=nothing,
    rate_derivative_buf::Union{Vector{Float64},Nothing}=nothing,
)
    t_grid = pcb.t_grid
    Λ_vals = pcb.Λ_vals
    y_vals = pcb.y_vals
    d_vals = pcb.d_vals
    N = length(Λ_vals)
    iszero(t_grid[1]) || error("t_grid[1] must be zero, got $(t_grid[1])")

    n_time_cells = _grid_cell_count(t_grid, N, max_time)
    start_cell = clamp(Int(start_cell), 1, N + 1)
    start_cell > n_time_cells && return start_cell - 1

    n_channels = _rate_channel_count(state, flow)
    chunk_size = max(2, _grid_rate_derivative_chunk_points())
    loaded_start = 0
    loaded_stop = -1
    capacity = min(chunk_size, n_time_cells - start_cell + 2)
    if rate_value_buf === nothing || rate_derivative_buf === nothing
        G = Matrix{Float64}(undef, n_channels, capacity)
        dG = similar(G)
    else
        G, dG = _rate_derivative_scratch!(
            rate_value_buf, rate_derivative_buf, n_channels, capacity)
    end

    cumulative_integral = initial_integral
    N_evaluated = start_cell - 1
    for cell in start_cell:n_time_cells
        if !(loaded_start <= cell && cell + 1 <= loaded_stop)
            start_point = cell
            stop_point = min(n_time_cells + 1, max(cell + 1, cell + chunk_size - 1))
            n_points = stop_point - start_point + 1
            stats !== nothing && (_inc_counter_grid_endpoint_derivative_calls(stats))
            stats !== nothing && (_inc_counter_grid_endpoint_derivative_points_loaded(stats, n_points))
            if probe_failure_handler isa GridBoundaryProbeHandler
                point_state = state_cache === nothing ? copy(state) : state_cache
                zero_time = [0.0]
                for (offset, point) in enumerate(start_point:stop_point)
                    time = Float64(t_grid[point])
                    previous = point == 1 ? time : Float64(t_grid[point - 1])
                    copyto!(point_state, state)
                    move_forward_time!(point_state, time, flow)
                    try
                        _fill_rate_derivatives!(view(G, :, offset:offset),
                            view(dG, :, offset:offset), provider, point_state,
                            flow, zero_time, 1)
                    catch err
                        _rethrow_grid_probe_error(probe_failure_handler,
                            point_state, err, previous, time)
                    end
                end
            elseif state_cache === nothing
                _fill_rate_derivatives!(
                    G, dG, provider, state, flow, @view(t_grid[start_point:stop_point]), n_points)
            else
                _fill_rate_derivatives!(
                    G, dG, provider, state, flow, @view(t_grid[start_point:stop_point]), n_points, state_cache)
            end
            for point in start_point:stop_point
                offset = point - start_point + 1
                rate = slope = 0.0
                @inbounds for j in 1:n_channels
                    value = G[j, offset]
                    rate += pos(value)
                    slope += ispositive(value) ? dG[j, offset] : 0.0
                end
                y_vals[point] = rate
                d_vals[point] = slope
            end
            loaded_start = start_point
            loaded_stop = stop_point
        end
        a = t_grid[cell]
        b = t_grid[cell + 1]
        L_value = _evaluate_curvature_bound(
            curvature_bound, state, flow, a, b, stats)
        M = 0.0
        left = cell - loaded_start + 1
        right = left + 1
        for channel in 1:n_channels
            M += L_value === nothing ? pos(_tangent_intersection_bound(
                Float64(a), Float64(b), G[channel, left], G[channel, right],
                dG[channel, left], dG[channel, right])) :
                _rate_flat_upper(a, b, G[channel, left], G[channel, right],
                    dG[channel, left], dG[channel, right], L_value)
        end
        Λ_vals[cell] = M
        cell_area = M * (b - a)
        cumulative_integral += cell_area
        N_evaluated = cell
        if cumulative_integral >= early_stop_threshold && cell <= N
            for j in (cell + 1):N
                Λ_vals[j] = 0.0
            end
            stats !== nothing && (_inc_counter_grid_early_stops(stats))
            stats !== nothing && (_inc_counter_grid_points_skipped(stats, N - N_evaluated))
            break
        end
    end

    if stats !== nothing
        _inc_counter_grid_builds(stats)
        _inc_counter_grid_points_evaluated(stats, max(N_evaluated - start_cell + 1, 0))
    end
    return N_evaluated
end
