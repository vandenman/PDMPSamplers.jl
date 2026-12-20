function _check_sticky_times!(alg::PoissonTimeStrategy, state::AbstractPDMPState)
    return nothing
end

function _check_sticky_times!(alg::StickyLoopState, state::AbstractPDMPState)
    all(>=(state.t[]), alg.sticky_times) || error("some sticky_times are negative!")
    return nothing
end

function _check_sticky_times!(alg::AggregateStickyLoopState, state::AbstractPDMPState)
    all(>=(state.t[]), alg.sticky_times) || error("some sticky_times are negative!")
    alg.aggregate_unstick_time >= state.t[] || error("aggregate_unstick_time is in the past")
    return nothing
end

function _compute_exact_reflection_gradient!(
    state::AbstractPDMPState,
    gradient_strategy::GlobalGradientStrategy,
    flow::ContinuousDynamics,
    cache,
    alg::PoissonTimeStrategy,
    τ::Real,
    wrap_boundary::Bool,
)
    if !wrap_boundary
        return compute_gradient!(state, gradient_strategy, flow, cache)
    end

    return try
        compute_gradient!(state, gradient_strategy, flow, cache)
    catch err
        ctx = _boundary_context_after_forward_move(state, flow, alg, τ, err)
        ctx === nothing && rethrow()
        throw(_ProbeFailureException(ctx))
    end
end

function _compute_reflection_gradient!(
    state::AbstractPDMPState,
    gradient_strategy::GlobalGradientStrategy,
    flow::ContinuousDynamics,
    cache,
    meta,
    alg::PoissonTimeStrategy,
    τ::Real,
    wrap_boundary::Bool,
)
    if meta isa GradientMeta && length(meta.∇ϕx) == length(state.ξ.x)
        return meta.∇ϕx
    end
    if !wrap_boundary
        return compute_gradient_for_reflection!(state, gradient_strategy, flow, cache)
    end

    return try
        compute_gradient_for_reflection!(state, gradient_strategy, flow, cache)
    catch err
        ctx = _boundary_context_after_forward_move(state, flow, alg, τ, err)
        ctx === nothing && rethrow()
        throw(_ProbeFailureException(ctx))
    end
end

function _apply_sticky_transition_at_current_time!(
    rng::Random.AbstractRNG, model_or_gradient, flow::ContinuousDynamics,
    alg::PoissonTimeStrategy, state::StickyPDMPState,
    stats::AbstractStatisticCounter, i::Int)
    _sticky_t0 = time_ns()
    _inc_counter_sticky_events(stats)
    _inc_counter_sticky_boundary_events(stats)
    was_free = state.free[i]
    transition_accepted = stick_or_unstick!(rng, state, flow, alg, i)
    if transition_accepted
        if was_free
            _inc_counter_sticky_freezes(stats)
        else
            _inc_counter_sticky_unfreezes(stats)
        end
    elseif !was_free
        _inc_counter_sticky_unfreeze_rejections(stats)
    end
    if transition_accepted &&
        alg isa Union{StickyLoopState,AggregateStickyLoopState} &&
        alg.inner_alg_state isa GridAdaptiveState
        _invalidate_cached_gradient!(alg.inner_alg_state)
    end
    transition_accepted && set_active_set!(model_or_gradient, state.free)
    validate_state(state, flow, "after stick_or_unstick!")
    transition_accepted || _set_counter_last_rejected(stats, true)
    _inc_counter_sticky_update_seconds(stats,
        (time_ns() - _sticky_t0) * 1.0e-9)
    return transition_accepted
end

function _handle_sticky_event_no_boundary!(
    rng::Random.AbstractRNG, τ::Real, model_or_gradient,
    flow::ContinuousDynamics, alg::PoissonTimeStrategy,
    state::StickyPDMPState, stats::AbstractStatisticCounter, i::Int)
    move_forward_time!(state, τ, flow)
    validate_state(state, flow, "after moving forward in time")
    _set_counter_last_rejected(stats, false)
    accepted = _apply_sticky_transition_at_current_time!(rng,
        model_or_gradient, flow, alg, state, stats, i)
    _check_sticky_times!(alg, state)
    return accepted
end

function _handle_global_event_impl!(
    rng::Random.AbstractRNG,
    τ::Real,
    model_or_gradient::Union{GlobalGradientStrategy,GlobalGradientModel},
    flow::ContinuousDynamics,
    alg::PoissonTimeStrategy,
    state::AbstractPDMPState,
    cache,
    event_type::Symbol,
    meta,
    stats::AbstractStatisticCounter,
    wrap_boundary::Bool,
    phase::Symbol,
)
    gradient_strategy = model_or_gradient isa PDMPModel ? model_or_gradient.grad : model_or_gradient
    move_forward_time!(state, τ, flow)
    _validation_t0 = time_ns()
    validate_state(state, flow, "after moving forward in time")
    event_type === :reflect && _inc_counter_reflection_state_validation_seconds(
        stats, (time_ns() - _validation_t0) * 1.0e-9)

    needs_saving = false
    saving_args = nothing
    _set_counter_last_rejected(stats, false)

    if event_type == :reflect
        _inc_counter_reflections_events(stats)
        _reflection_t0 = time_ns()

        if alg isa ExactStrategy
            _inc_counter_reflections_accepted(stats)

            if flow isa ZigZag
                i = meta.i
                reflect!(state.ξ, zero(eltype(cache.∇ϕx)), i, flow)
                saving_args = i
            else
                _gradient_t0 = time_ns()
                ∇ϕx = _compute_exact_reflection_gradient!(state, gradient_strategy, flow, cache, alg, τ, wrap_boundary)
                _inc_counter_reflection_gradient_seconds(stats,
                    (time_ns() - _gradient_t0) * 1.0e-9)
                _covariance_t0 = time_ns()
                saving_args = reflect!(rng, state, ∇ϕx, flow, cache)
                _inc_counter_reflection_covariance_seconds(stats,
                    (time_ns() - _covariance_t0) * 1.0e-9)
            end
            needs_saving = true
            if _is_sticky_loop_state(alg) && state isa StickyPDMPState
                _schedule_t0 = time_ns()
                _update_sticky_schedule_after_reflect!(rng, alg, state, flow, meta)
                _inc_counter_reflection_sticky_schedule_seconds(stats,
                    (time_ns() - _schedule_t0) * 1.0e-9)
            end
        else
            _gradient_t0 = time_ns()
            ∇ϕx = _compute_reflection_gradient!(state, gradient_strategy, flow, cache, meta, alg, τ, wrap_boundary)
            _inc_counter_reflection_gradient_seconds(stats,
                (time_ns() - _gradient_t0) * 1.0e-9)

            if accept_reflection_event(rng, alg, state, ∇ϕx, flow, τ, cache, meta)
                _inc_counter_reflections_accepted(stats)
                _covariance_t0 = time_ns()
                saving_args = reflect!(rng, state, ∇ϕx, flow, cache)
                _inc_counter_reflection_covariance_seconds(stats,
                    (time_ns() - _covariance_t0) * 1.0e-9)
                needs_saving = true
                if _is_sticky_loop_state(alg) && state isa StickyPDMPState
                    _schedule_t0 = time_ns()
                    _update_sticky_schedule_after_reflect!(rng, alg, state, flow, saving_args)
                    _inc_counter_reflection_sticky_schedule_seconds(stats,
                        (time_ns() - _schedule_t0) * 1.0e-9)
                end
            else
                _set_counter_last_rejected(stats, true)
            end
        end
        _inc_counter_reflection_update_seconds(stats,
            (time_ns() - _reflection_t0) * 1.0e-9)

    elseif event_type == :refresh
        _refresh_event!(rng, state, flow, cache)
        needs_saving = true
        _inc_counter_refreshment_events(stats)
        (_is_sticky_loop_state(alg) && state isa StickyPDMPState) && _update_sticky_schedule_after_refresh!(rng, alg, state, flow)

    elseif event_type == :sticky
        i = meta.i
        transition_accepted = _apply_sticky_transition_at_current_time!(rng,
            model_or_gradient, flow, alg, state::StickyPDMPState, stats, i)
        needs_saving = transition_accepted
        # Preserve the changed coordinate for typed streaming output. Dense
        # global traces still expand this into a full state in record_event!.
        saving_args = i

    elseif event_type == :anchor_selection_boundary
        # A position-bank boundary is computational only.  The state has
        # already been transported to the exact boundary above; the adapter
        # changes the live control variate after this handler returns.  It is
        # neither a rejected proposal nor a graph/refresh event.
        (_is_sticky_loop_state(alg) && state isa StickyPDMPState) &&
            _update_sticky_schedule_after_horizon_hit!(rng, alg, state, flow)
        needs_saving = true
        isfactorized(flow) && (saving_args = first(eachindex(state.ξ.x)))

    elseif event_type == :horizon_hit
        (_is_sticky_loop_state(alg) && state isa StickyPDMPState) && _update_sticky_schedule_after_horizon_hit!(rng, alg, state, flow)
        # A positive-time computational horizon is not a rejected Poisson
        # proposal.  Counting it as one makes low-rate but healthy samplers
        # trip the consecutive-rejection guard after ordinary grid advances.
        _set_counter_last_rejected(stats, false)
        needs_saving = true
        isfactorized(flow) && (saving_args = first(eachindex(state.ξ.x)))
    end

    _check_sticky_times!(alg, state)
    # Preserve the sticky coordinate for typed output. The legacy dense trace
    # normalizes it to a full snapshot in `record_event!`.
    # Keep the no-coordinate and coordinate returns as separate concrete tuples.
    isnothing(saving_args) && return needs_saving, nothing
    return needs_saving, saving_args
end

function _handle_event_no_boundary!(rng::Random.AbstractRNG, τ::Real, model_or_gradient::Union{GlobalGradientStrategy,GlobalGradientModel},
    flow::ContinuousDynamics, alg::PoissonTimeStrategy, state::AbstractPDMPState, cache, event_type::Symbol, meta,
    stats::AbstractStatisticCounter, phase::Symbol=:unknown)
    return _handle_global_event_impl!(rng, τ, model_or_gradient, flow, alg, state, cache, event_type, meta, stats, false, phase)
end

function handle_event!(rng::Random.AbstractRNG, τ::Real, model_or_gradient::Union{GlobalGradientStrategy,GlobalGradientModel},
    flow::ContinuousDynamics, alg::PoissonTimeStrategy, state::AbstractPDMPState, cache, event_type::Symbol, meta,
    stats::AbstractStatisticCounter, phase::Symbol=:unknown)
    return _handle_global_event_impl!(rng, τ, model_or_gradient, flow, alg, state, cache, event_type, meta, stats, true, phase)
end

_handle_event_no_boundary!(rng::Random.AbstractRNG, τ::Real, model::CoordinateWiseGradientModel,
    args...) = _handle_event_no_boundary!(rng, τ, model.grad, args...)

handle_event!(rng::Random.AbstractRNG, τ::Real, model::CoordinateWiseGradientModel,
    args...) = handle_event!(rng, τ, model.grad, args...)

function _coordinate_boundary_context(
    state::PDMPState,
    flow::ZigZag,
    alg::ThinningStrategy,
    τ::Real,
    original_error,
)
    x0 = copy(state.ξ.x)
    v = copy(state.ξ.θ)
    _rewind_linear_boundary_position!(x0, v, τ, flow)
    return BoundaryContext(
        x0, v, state.t[] - τ, 0.0, max(τ, eps()),
        original_error, typeof(flow), _public_algorithm_type(alg))
end

function _handle_coordinatewise_event_impl!(
    rng::Random.AbstractRNG,
    τ::Real,
    gradient_strategy::CoordinateWiseGradient,
    flow::ZigZag,
    alg::ThinningStrategy,
    state::PDMPState,
    cache,
    meta,
    stats::AbstractStatisticCounter,
    wrap_boundary::Bool,
    event_type::Symbol,
)
    _set_counter_last_rejected(stats, false)
    if event_type === :horizon_hit
        move_forward_time!(state, τ, flow)
        validate_state(state, flow, "after coordinate-wise horizon hit")
        _set_counter_last_rejected(stats, false)
        return true, first(eachindex(state.ξ.x))
    end
    event_type === :reflect || throw(ArgumentError("unsupported coordinate-wise event type: $event_type"))
    pq = cache.pq
    i₀ = meta.i
    ξ = state.ξ
    abc_i₀_old = ab_i(i₀, ξ, alg, flow, cache)
    delete!(pq, i₀)
    move_forward_time!(state, τ, flow)

    ∇ϕ_i₀ = if !wrap_boundary
        compute_gradient!(gradient_strategy, ξ.x, i₀, cache)
    else
        try
            compute_gradient!(gradient_strategy, ξ.x, i₀, cache)
        catch err
            throw(_ProbeFailureException(_coordinate_boundary_context(state, flow, alg, τ, err)))
        end
    end

    l_i₀ = λ_i(i₀, ξ, ∇ϕ_i₀, flow)
    l_bound_i₀ = pos(abc_i₀_old[1] + abc_i₀_old[2] * τ)

    _inc_counter_reflections_events(stats)

    needs_saving = false
    saving_args = nothing

    if rand(rng) * l_bound_i₀ <= l_i₀
        if l_i₀ >= l_bound_i₀
            error("Tuning parameter `c` too small: l_i₀=$l_i₀, l_bound_i₀=$l_bound_i₀")
        end

        saving_args = reflect!(state, ∇ϕ_i₀, i₀, flow)
        needs_saving = true
        _inc_counter_reflections_accepted(stats)

        empty!(pq)
        for i in eachindex(ξ.x)
            abc_i_new = ab_i(i, ξ, alg, flow, nothing)
            t_event = state.t[] + poisson_time(abc_i_new[1], abc_i_new[2], rand(rng))
            push!(pq, i => t_event)
        end
    else
        abc_i₀_new = ab_i(i₀, ξ, alg, flow, nothing)
        t_event = state.t[] + poisson_time(abc_i₀_new[1], abc_i₀_new[2], rand(rng))
        push!(pq, i₀ => t_event)
        _set_counter_last_rejected(stats, true)
    end

    return needs_saving, saving_args
end

function _handle_event_no_boundary!(rng::Random.AbstractRNG, τ::Real, gradient_strategy::CoordinateWiseGradient, flow::ZigZag, alg::ThinningStrategy, state::PDMPState, cache, event_type, meta, stats::AbstractStatisticCounter, phase::Symbol=:unknown)
    return _handle_coordinatewise_event_impl!(rng, τ, gradient_strategy, flow, alg, state, cache, meta, stats, false, event_type)
end

function handle_event!(rng::Random.AbstractRNG, τ::Real, gradient_strategy::CoordinateWiseGradient, flow::ZigZag, alg::ThinningStrategy, state::PDMPState, cache, event_type, meta, stats::AbstractStatisticCounter, phase::Symbol=:unknown)
    return _handle_coordinatewise_event_impl!(rng, τ, gradient_strategy, flow, alg, state, cache, meta, stats, true, event_type)
end
