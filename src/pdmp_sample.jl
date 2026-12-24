const SeedSpec = Union{
    Nothing,
    Integer,
    AbstractVector{<:Integer},
    Random.AbstractRNG,
    AbstractVector{<:Random.AbstractRNG},
}

function pdmp_sample(d::Integer, args...; seed::SeedSpec=nothing, kwargs...)
    n_chains = _infer_n_chains(args, kwargs)
    x₀ = randn(make_initial_rng(seed, n_chains), d)
    return pdmp_sample(x₀, args...; seed, kwargs...)
end

pdmp_sample(x₀::AbstractVector, θ₀::AbstractVector, flow::ContinuousDynamics, args...; kwargs...) = pdmp_sample(SkeletonPoint(x₀, θ₀), flow, args...; kwargs...)
function pdmp_sample(x₀::AbstractVector, flow::ContinuousDynamics, args...; seed::SeedSpec=nothing, kwargs...)
    n_chains = _infer_n_chains(args, kwargs)
    θ₀ = initialize_velocity(make_initial_rng(seed, n_chains), flow, length(x₀))
    return pdmp_sample(SkeletonPoint(x₀, θ₀), flow, args...; seed, kwargs...)
end

"""
    pdmp_sample(model::PDMPModel, flow, alg; x0=nothing, theta0=nothing,
                t0=0.0, T=10_000.0, t_warmup=0.0, seed=nothing, kwargs...)

Sample `model` using `flow` and `alg`. The initial position `x0` defaults to
a standard normal draw of dimension `model.d`, and the default initial
velocity `theta0` is drawn according to `flow`. With several chains, all
chains start from the same position and velocity and use separate RNGs.

The remaining keywords, including `n_chains`, `stop`, `warmup_stop` and
`adapter`, are forwarded to the sampling method accepting a `SkeletonPoint`.
"""
function pdmp_sample(
    model::PDMPModel, flow::ContinuousDynamics, alg::PoissonTimeStrategy;
    x0::Union{Nothing,AbstractVector{<:Real}}=nothing,
    theta0::Union{Nothing,AbstractVector{<:Real}}=nothing,
    t0::Real=0.0, T::Real=10_000.0, t_warmup::Real=0.0,
    n_chains::Int=1, seed::SeedSpec=nothing, kwargs...,
)
    n_chains >= 1 || throw(ArgumentError("n_chains must be >= 1, got $n_chains"))
    isnothing(x0) || length(x0) == model.d || throw(DimensionMismatch("x0 length must match model dimension"))
    isnothing(theta0) || length(theta0) == model.d || throw(DimensionMismatch("theta0 length must match model dimension"))

    if isnothing(theta0)
        start = isnothing(x0) ? model.d : x0
        return pdmp_sample(start, flow, model, alg, t0, T, t_warmup; n_chains, seed, kwargs...)
    end

    x = isnothing(x0) ? randn(make_initial_rng(seed, n_chains), model.d) : x0
    return pdmp_sample(x, theta0, flow, model, alg, t0, T, t_warmup; n_chains, seed, kwargs...)
end

_make_rng(::Nothing) = Random.default_rng()
_make_rng(seed::Integer) = Random.Xoshiro(seed)
_make_rng(seed::Random.AbstractRNG) = Random.Xoshiro(_rng_seed(seed, 1))

function _infer_n_chains(args, kwargs)
    if haskey(kwargs, :n_chains)
        return Int(kwargs[:n_chains])
    elseif !isempty(args) && args[1] isa AbstractVector{<:PDMPModel}
        return length(args[1])
    end
    return 1
end

_validate_seed_spec(::Nothing, n_chains::Int) = nothing
_validate_seed_spec(::Integer, n_chains::Int) = nothing
_validate_seed_spec(::Random.AbstractRNG, n_chains::Int) = nothing

function _validate_seed_spec(seeds::AbstractVector{<:Integer}, n_chains::Int)
    length(seeds) == n_chains || throw(ArgumentError("seed vector length must match n_chains ($n_chains), got $(length(seeds))"))
    return nothing
end

function _validate_seed_spec(rngs::AbstractVector{<:Random.AbstractRNG}, n_chains::Int)
    length(rngs) == n_chains || throw(ArgumentError("seed RNG vector length must match n_chains ($n_chains), got $(length(rngs))"))
    return nothing
end

"""
    make_initial_rng(seed, n_chains::Int) -> AbstractRNG

Return the random number generator `pdmp_sample` uses for the first chain
given the same `seed` and `n_chains`, so callers can initialize a state with
the draws the sampler would make. Part of the extension interface.
"""
function make_initial_rng(seed::SeedSpec, n_chains::Int)
    _validate_seed_spec(seed, n_chains)
    if seed isa Nothing
        return _make_rng(seed)
    end
    return _make_chain_rng(seed, 1)
end

"""
    SamplerObserver(; phase_start=nothing, step=nothing)

Callbacks for one `pdmp_sample` run, passed as `observer`. Both are optional:

- `phase_start(phase, state, model, flow, alg, cache)` is called once at the
  start of the warmup and of the main phase, before the first proposal.
- `step(stage, phase, state, criterion_horizon, adapter_horizon, event_type,
  stats)` is called three times per step, with `stage` `:before_step` (and
  `event_type` `:pending`), `:after_step` and `:after_adapt`.

The callbacks observe; they must not change `state` or the other arguments.
With several chains one observer serves all of them, concurrently when
`threaded=true`. Part of the extension interface.
"""
struct SamplerObserver{P,S}
    phase_start::P
    step::S
end
SamplerObserver(; phase_start=nothing, step=nothing) =
    SamplerObserver(phase_start, step)

@inline _observe_phase_start(::Nothing, args...) = nothing
@inline function _observe_phase_start(observer::SamplerObserver, args...)
    observer.phase_start === nothing || observer.phase_start(args...)
    return nothing
end
@inline _observe_step(::Nothing, args...) = nothing
@inline function _observe_step(observer::SamplerObserver, args...)
    observer.step === nothing || observer.step(args...)
    return nothing
end

function _rng_seed(rng::Random.AbstractRNG, draw_i::Int)
    rng_copy = Random.copy(rng)
    seed = zero(UInt)
    for _ in 1:draw_i
        seed = rand(rng_copy, UInt)
    end
    return seed
end

# Julia and brms share the same retention policy. Only brms needs snapshots.
function _online_subsampling_storage(d, T; online_grid_spacing=NaN)
    d >= 10_000 || return nothing
    return StreamingTraceStorage(mktempdir(); buffer_events=8, write_events=false,
        online_batches=32, online_duration=T, online_grid_spacing)
end

# Explicit trace_storage (including nothing) takes precedence. A custom
# stopping rule may not have a known duration for dividing the run into batches.
function _default_trace_storage(model, d, T, stop)
    model.grad isa SubsampledControlVariate && isnothing(stop) && isfinite(T) && T > 0 ||
        return nothing
    storage = _online_subsampling_storage(d, T)
    if !isnothing(storage)
        @info "Using online summaries without event replay. Pass trace_storage=nothing to keep a full in-memory trace." dimension=d
    end
    return storage
end

"""
    pdmp_sample(ξ₀, flow, model, alg, t₀=0.0, T=10_000, t_warmup=0.0;
                stop=nothing, warmup_stop=nothing, n_chains=1, threaded=false,
                progress=true, adapter=NoAdaptation())

Run PDMP sampling with optional stopping criteria for warmup and main sampling phases.

The process starts at time `t₀`, runs a warmup of `t_warmup` time units, and
then a main run of `T` time units: the main run covers
`[t₀ + t_warmup, t₀ + t_warmup + T]`. Only the main run is used in summaries.

If `warmup_stop === nothing`, warmup uses `FixedTimeCriterion(t_warmup)`.
If `stop === nothing`, sampling uses `FixedTimeCriterion(T)`. All stopping
criteria count from the start of their own phase, so with a data-driven
`warmup_stop` the main run still lasts `T`.
Provided criteria take precedence over time arguments. With a data-driven
warmup stop, `t_warmup` sets the adaptation schedule only. If omitted or zero,
the schedule uses the standard 100-time-unit horizon.

Warmup runs first with adaptation enabled and writes to the warmup trace.
Main sampling runs second with adaptation disabled and writes to the main trace.
`observer` takes a [`SamplerObserver`](@ref) whose callbacks see each phase
start and each step.
Criteria are initialized per phase, so mutable criteria (e.g. `WallTimeCriterion`, ESS counters)
are phase-local. An exception is `TotalWallTimeCriterion`, whose timer starts once globally
and is not re-initialized per phase.
"""
function pdmp_sample(
    ξ₀::SkeletonPoint, flow::ContinuousDynamics, model::PDMPModel,
    alg::PoissonTimeStrategy,
    t₀::Real=0.0, T::Real=10_000, t_warmup::Real=0.0;
    stop::Union{StoppingCriterion,Nothing}=nothing,
    warmup_stop::Union{StoppingCriterion,Nothing}=nothing,
    n_chains::Int=1, threaded::Bool=false,
    progress::Bool=true,
    adapter::AbstractAdapter=NoAdaptation(),
    seed::SeedSpec=nothing,
    support_boundary_options::SupportBoundaryOptions=SupportBoundaryOptions(),
    statistic_counter=StatisticCounter,
    initial_free::Union{Nothing,AbstractVector{Bool}}=nothing,
    initial_stored_velocity::Union{Nothing,AbstractVector{<:Real}}=nothing,
    trace_storage::Union{Nothing,StreamingTraceStorage}=_default_trace_storage(model, length(ξ₀.x), T, stop),
    observer::Union{Nothing,SamplerObserver}=nothing,
)
    n_chains >= 1 || throw(ArgumentError("n_chains must be >= 1, got $n_chains"))
    _validate_seed_spec(seed, n_chains)
    support_boundary_options = _validate_support_boundary_options(support_boundary_options)
    if isone(n_chains)
        rng = make_initial_rng(seed, n_chains)
        trace, stats, installed, retained_initial, endpoint = _pdmp_sample_single(rng, ξ₀, flow, model, alg, t₀, T, t_warmup,
            progress, adapter, stop, warmup_stop, support_boundary_options, model,
            statistic_counter; initial_free, initial_stored_velocity, trace_storage,
            observer)
        return PDMPChains([trace], [stats], [installed], [retained_initial], [endpoint])
    end
    models = [copy(model) for _ in 1:n_chains]
    return pdmp_sample(ξ₀, flow, models, alg, t₀, T, t_warmup;
        stop, warmup_stop, threaded, progress, adapter, seed,
        support_boundary_options, statistic_counter, initial_free,
        initial_stored_velocity, trace_storage, observer)
end

_make_chain_rng(::Nothing, chain_i::Int) = Random.Xoshiro()
_make_chain_rng(seed::Integer, chain_i::Int) = Random.Xoshiro(seed + chain_i - 1)
_make_chain_rng(seeds::AbstractVector{<:Integer}, chain_i::Int) = Random.Xoshiro(seeds[chain_i])
_make_chain_rng(rng::Random.AbstractRNG, chain_i::Int) = Random.Xoshiro(_rng_seed(rng, chain_i))
_make_chain_rng(rngs::AbstractVector{<:Random.AbstractRNG}, chain_i::Int) = Random.Xoshiro(_rng_seed(rngs[chain_i], 1))

function pdmp_sample(
    ξ₀::SkeletonPoint, flow::ContinuousDynamics, models::AbstractVector{<:PDMPModel},
    alg::PoissonTimeStrategy,
    t₀::Real=0.0, T::Real=10_000, t_warmup::Real=0.0;
    stop::Union{StoppingCriterion,Nothing}=nothing,
    warmup_stop::Union{StoppingCriterion,Nothing}=nothing,
    threaded::Bool=false,
    progress::Bool=true,
    adapter::AbstractAdapter=NoAdaptation(),
    seed::SeedSpec=nothing,
    support_boundary_options::SupportBoundaryOptions=SupportBoundaryOptions(),
    statistic_counter=StatisticCounter,
    initial_free::Union{Nothing,AbstractVector{Bool}}=nothing,
    initial_stored_velocity::Union{Nothing,AbstractVector{<:Real}}=nothing,
    trace_storage::Union{Nothing,StreamingTraceStorage}=isempty(models) ? nothing :
        _default_trace_storage(first(models), length(ξ₀.x), T, stop),
    observer::Union{Nothing,SamplerObserver}=nothing,
)
    n_chains = length(models)
    n_chains >= 1 || throw(ArgumentError("models must be non-empty"))
    _validate_seed_spec(seed, n_chains)
    support_boundary_options = _validate_support_boundary_options(support_boundary_options)

    if isone(n_chains)
        rng = make_initial_rng(seed, n_chains)
        trace, stats, installed, retained_initial, endpoint = _pdmp_sample_single(rng, ξ₀, flow, models[1], alg, t₀, T, t_warmup,
            progress, adapter, stop, warmup_stop, support_boundary_options, models[1],
            statistic_counter; initial_free, initial_stored_velocity,
            trace_storage, observer)
        return PDMPChains([trace], [stats], [installed], [retained_initial], [endpoint])
    end

    function sample_chain(i)
        rng_i         = _make_chain_rng(seed, i)
        flow_i        = _copy_flow(flow)
        alg_i         = _copy_algorithm(alg)
        adapter_i     = _copy_adapter(adapter)
        stop_i        = _maybe_copy_criterion(stop)
        warmup_stop_i = _maybe_copy_criterion(warmup_stop)
        return _pdmp_sample_single(rng_i, copy(ξ₀), flow_i, models[i], alg_i, t₀, T, t_warmup,
            false, adapter_i, stop_i, warmup_stop_i, support_boundary_options, models[i],
            statistic_counter; initial_free, initial_stored_velocity,
            trace_storage=_chain_trace_storage(trace_storage, i), observer)
    end
    results = if threaded
        tasks = map(i -> Threads.@spawn(sample_chain(i)), 1:n_chains)
        fetch.(tasks)
    else
        map(sample_chain, 1:n_chains)
    end

    traces    = [r[1] for r in results]
    all_stats = [r[2] for r in results]
    installed = [r[3] for r in results]
    retained_initial = [r[4] for r in results]
    endpoints = [r[5] for r in results]
    return PDMPChains(traces, all_stats, installed, retained_initial, endpoints)
end

_chain_trace_storage(::Nothing, chain::Integer) = nothing
function _chain_trace_storage(storage::StreamingTraceStorage, chain::Integer)
    return StreamingTraceStorage(joinpath(storage.directory,
        "chain_" * lpad(string(chain), 4, '0'));
        buffer_events=storage.buffer_events,
        write_events=storage.write_events,
        online_batches=storage.online_batches,
        online_duration=storage.online_duration,
        online_grid_spacing=storage.online_grid_spacing,
        online_warmup_batches=storage.online_warmup_batches)
end

_maybe_copy_criterion(::Nothing) = nothing
_maybe_copy_criterion(c::StoppingCriterion) = copy(c)

_copy_flow(flow::ContinuousDynamics) = flow
_copy_flow(flow::MutableBoomerang) = copy(flow)
_copy_flow(pd::PreconditionedDynamics) = PreconditionedDynamics(deepcopy(pd.metric), _copy_flow(pd.dynamics))
_copy_algorithm(alg::PoissonTimeStrategy) = deepcopy(alg)
_copy_adapter(adapter::AbstractAdapter) = deepcopy(adapter)

_adaptation_can_stick(::PoissonTimeStrategy) = nothing
_adaptation_can_stick(alg::Union{Sticky,AggregateSticky}) = alg.can_stick

"""
    initialize_flow_state!(state, flow)

Bring flow-specific parts of a freshly built `state` in line with `flow`
(for example the dense preconditioned Zig-Zag velocity). Call it after
constructing a state by hand. Part of the extension interface.
"""
initialize_flow_state!(::AbstractPDMPState, ::ContinuousDynamics) = nothing

function Base.copy(model::PDMPModel)
    grad_new = copy(model.grad)
    hvp_new = _copy_model_hvp(model, grad_new)
    vhv_new = model.vhv === nothing ? nothing : _copy_callable(model.vhv)
    joint_new = model.joint === nothing ? nothing : _copy_callable(model.joint)
    return PDMPModel(model.d, grad_new, hvp_new, vhv_new, false, joint_new)
end

_copy_model_hvp(model::PDMPModel, grad) =
    model.hvp === nothing ? nothing : _copy_callable(model.hvp)
_copy_model_hvp(model::PDMPModel{<:SubsampledControlVariate}, grad) =
    grad.deterministic_hvp! === nothing ? nothing :
        InplaceHVP(grad.deterministic_hvp!, zeros(model.d))

function _update_progress!(progress::Bool, prg, tstop::Base.RefValue{Float64}, T::Float64, progress_stops::Int, state::AbstractPDMPState)
    if progress && state.t[] > tstop[]
        tstop[] += T / progress_stops
        ProgressMeter.next!(prg)
    end
    return nothing
end

function _record_phase_stats!(
    stats::AbstractStatisticCounter,
    phase::Symbol,
    events_start::Int,
    grad_start::Int,
    hess_start::Int,
    full_grad_start::Int,
    prior_grad_start::Int,
    fd_curvature_grad_start::Int,
    potential_start::Int,
    grid_start::NamedTuple,
    pipeline_start::NamedTuple,
    time_start::UInt64,
)
    elapsed = (time_ns() - time_start) / 1e9
    if phase === :warmup
        _inc_counter_warmup_refreshment_events(stats,
            _get_counter_refreshment_events(stats) - grid_start.refreshes)
        _inc_counter_warmup_grid_bound_violations(stats,
            _get_counter_grid_bound_violations(stats) - grid_start.violations)
        _inc_counter_warmup_events(stats, _get_counter_reflections_events(stats) + _get_counter_refreshment_events(stats) + _get_counter_sticky_events(stats) - events_start)
        _inc_counter_warmup_gradient_calls(stats, _get_counter_∇f_calls(stats) - grad_start)
        _inc_counter_warmup_hessian_calls(stats, _get_counter_∇²f_calls(stats) - hess_start)
        _inc_counter_warmup_full_gradient_calls(stats, _get_counter_full_gradient_calls(stats) - full_grad_start)
        _inc_counter_warmup_prior_gradient_calls(stats, _get_counter_prior_gradient_calls(stats) - prior_grad_start)
        _inc_counter_warmup_fd_curvature_gradient_calls(stats, _get_counter_fd_curvature_gradient_calls(stats) - fd_curvature_grad_start)
        _inc_counter_warmup_potential_calls(stats, _get_counter_potential_calls(stats) - potential_start)
        _inc_counter_warmup_exact_curvature_calls(stats, _get_counter_∇²f_calls(stats) - hess_start)
        _inc_counter_warmup_grid_endpoint_evaluations(stats, _get_counter_grid_endpoint_evaluations(stats) - grid_start.endpoint_evaluations)
        _inc_counter_warmup_grid_endpoint_gradient_calls(stats, _get_counter_grid_endpoint_gradient_calls(stats) - grid_start.endpoint_gradient_calls)
        _inc_counter_warmup_grid_endpoint_hessian_calls(stats, _get_counter_grid_endpoint_hessian_calls(stats) - grid_start.endpoint_hessian_calls)
        _inc_counter_warmup_grid_endpoint_derivative_calls(stats, _get_counter_grid_endpoint_derivative_calls(stats) - grid_start.endpoint_derivative_calls)
        _inc_counter_warmup_grid_acceptance_gradient_calls(stats, _get_counter_grid_acceptance_gradient_calls(stats) - grid_start.acceptance_gradient_calls)
        _inc_counter_warmup_grid_acceptance_tests(stats, _get_counter_grid_acceptance_tests(stats) - grid_start.acceptance_tests)
        _inc_counter_warmup_grid_cached_endpoint_reuses(stats, _get_counter_grid_cached_endpoint_reuses(stats) - grid_start.cached_endpoint_reuses)
        _inc_counter_warmup_grid_points_evaluated(stats, _get_counter_grid_points_evaluated(stats) - grid_start.points_evaluated)
        _inc_counter_warmup_grid_endpoint_derivative_points_loaded(stats, _get_counter_grid_endpoint_derivative_points_loaded(stats) - grid_start.endpoint_derivative_points_loaded)
        _inc_counter_warmup_subsampling_cell_roof_proposals(stats,
            _get_counter_subsampling_cell_roof_proposals(stats) - grid_start.subsampling_cell_roof_proposals)
        _inc_counter_warmup_subsampling_aggregate_accepts(stats,
            _get_counter_subsampling_aggregate_accepts(stats) - grid_start.subsampling_aggregate_accepts)
        _inc_counter_warmup_subsampling_subset_evaluations(stats,
            _get_counter_subsampling_subset_evaluations(stats) - grid_start.subsampling_subset_evaluations)
        _inc_counter_warmup_subsampling_final_reflections(stats,
            _get_counter_subsampling_final_reflections(stats) - grid_start.subsampling_final_reflections)
        _inc_counter_warmup_elapsed_time(stats, elapsed)
    elseif phase === :main
        _inc_counter_main_refreshment_events(stats,
            _get_counter_refreshment_events(stats) - grid_start.refreshes)
        _inc_counter_main_grid_bound_violations(stats,
            _get_counter_grid_bound_violations(stats) - grid_start.violations)
        _inc_counter_main_events(stats, _get_counter_reflections_events(stats) + _get_counter_refreshment_events(stats) + _get_counter_sticky_events(stats) - events_start)
        _inc_counter_main_gradient_calls(stats, _get_counter_∇f_calls(stats) - grad_start)
        _inc_counter_main_hessian_calls(stats, _get_counter_∇²f_calls(stats) - hess_start)
        _inc_counter_main_full_gradient_calls(stats, _get_counter_full_gradient_calls(stats) - full_grad_start)
        _inc_counter_main_prior_gradient_calls(stats, _get_counter_prior_gradient_calls(stats) - prior_grad_start)
        _inc_counter_main_fd_curvature_gradient_calls(stats, _get_counter_fd_curvature_gradient_calls(stats) - fd_curvature_grad_start)
        _inc_counter_main_potential_calls(stats, _get_counter_potential_calls(stats) - potential_start)
        _inc_counter_main_exact_curvature_calls(stats, _get_counter_∇²f_calls(stats) - hess_start)
        _inc_counter_main_grid_endpoint_evaluations(stats, _get_counter_grid_endpoint_evaluations(stats) - grid_start.endpoint_evaluations)
        _inc_counter_main_grid_endpoint_gradient_calls(stats, _get_counter_grid_endpoint_gradient_calls(stats) - grid_start.endpoint_gradient_calls)
        _inc_counter_main_grid_endpoint_hessian_calls(stats, _get_counter_grid_endpoint_hessian_calls(stats) - grid_start.endpoint_hessian_calls)
        _inc_counter_main_grid_endpoint_derivative_calls(stats, _get_counter_grid_endpoint_derivative_calls(stats) - grid_start.endpoint_derivative_calls)
        _inc_counter_main_grid_acceptance_gradient_calls(stats, _get_counter_grid_acceptance_gradient_calls(stats) - grid_start.acceptance_gradient_calls)
        _inc_counter_main_grid_acceptance_tests(stats, _get_counter_grid_acceptance_tests(stats) - grid_start.acceptance_tests)
        _inc_counter_main_grid_cached_endpoint_reuses(stats, _get_counter_grid_cached_endpoint_reuses(stats) - grid_start.cached_endpoint_reuses)
        _inc_counter_main_grid_points_evaluated(stats, _get_counter_grid_points_evaluated(stats) - grid_start.points_evaluated)
        _inc_counter_main_grid_endpoint_derivative_points_loaded(stats, _get_counter_grid_endpoint_derivative_points_loaded(stats) - grid_start.endpoint_derivative_points_loaded)
        _inc_counter_main_subsampling_cell_roof_proposals(stats,
            _get_counter_subsampling_cell_roof_proposals(stats) - grid_start.subsampling_cell_roof_proposals)
        _inc_counter_main_subsampling_aggregate_accepts(stats,
            _get_counter_subsampling_aggregate_accepts(stats) - grid_start.subsampling_aggregate_accepts)
        _inc_counter_main_subsampling_subset_evaluations(stats,
            _get_counter_subsampling_subset_evaluations(stats) - grid_start.subsampling_subset_evaluations)
        _inc_counter_main_subsampling_final_reflections(stats,
            _get_counter_subsampling_final_reflections(stats) - grid_start.subsampling_final_reflections)
        _inc_counter_main_elapsed_time(stats, elapsed)
    end
    _record_subsampling_pipeline_phase!(stats, phase, pipeline_start)
    return nothing
end

function _run_phase!(
    rng::Random.AbstractRNG,
    criterion::StoppingCriterion,
    state::AbstractPDMPState,
    model_::PDMPModel,
    flow::FL,
    alg_::PoissonTimeStrategy,
    cache::NamedTuple,
    trace_manager::TraceManager,
    stats::AbstractStatisticCounter,
    health::HealthMonitor,
    phase::Symbol,
    adapter::AbstractAdapter,
    progress::Bool,
    prg,
    tstop::Base.RefValue{Float64},
    T::Float64,
    progress_stops::Int,
    boundary_policy::BoundaryPolicy;
    adaptation_grad=model_.grad,
    observer=nothing,
) where {FL<:ContinuousDynamics}
    initialize!(criterion, state, trace_manager, stats)
    begin_trace_phase!(trace_manager, state, flow, phase)
    phase === :warmup && _start_reference!(adapter,state,flow)
    _observe_phase_start(observer, phase, state, model_, flow, alg_, cache)

    phase_events_start = _get_counter_reflections_events(stats) + _get_counter_refreshment_events(stats) + _get_counter_sticky_events(stats)
    phase_grad_start = _get_counter_∇f_calls(stats)
    phase_hess_start = _get_counter_∇²f_calls(stats)
    phase_full_grad_start = _get_counter_full_gradient_calls(stats)
    phase_prior_grad_start = _get_counter_prior_gradient_calls(stats)
    phase_fd_curvature_grad_start = _get_counter_fd_curvature_gradient_calls(stats)
    phase_potential_start = _get_counter_potential_calls(stats)
    phase_grid_start = (;
        refreshes=_get_counter_refreshment_events(stats),
        violations=_get_counter_grid_bound_violations(stats),
        endpoint_evaluations=_get_counter_grid_endpoint_evaluations(stats),
        endpoint_gradient_calls=_get_counter_grid_endpoint_gradient_calls(stats),
        endpoint_hessian_calls=_get_counter_grid_endpoint_hessian_calls(stats),
        endpoint_derivative_calls=_get_counter_grid_endpoint_derivative_calls(stats),
        acceptance_gradient_calls=_get_counter_grid_acceptance_gradient_calls(stats),
        acceptance_tests=_get_counter_grid_acceptance_tests(stats),
        cached_endpoint_reuses=_get_counter_grid_cached_endpoint_reuses(stats),
        points_evaluated=_get_counter_grid_points_evaluated(stats),
        endpoint_derivative_points_loaded=_get_counter_grid_endpoint_derivative_points_loaded(stats),
        subsampling_cell_roof_proposals=_get_counter_subsampling_cell_roof_proposals(stats),
        subsampling_aggregate_accepts=_get_counter_subsampling_aggregate_accepts(stats),
        subsampling_subset_evaluations=_get_counter_subsampling_subset_evaluations(stats),
        subsampling_final_reflections=_get_counter_subsampling_final_reflections(stats),
    )
    phase_pipeline_start = _subsampling_pipeline_snapshot(stats)
    phase_time_start = time_ns()

    while true
        if is_satisfied(criterion, state, trace_manager, stats)
            _set_counter_stop_reason(stats, stop_reason(criterion, state, trace_manager, stats))
            _record_phase_stats!(
                stats, phase, phase_events_start, phase_grad_start, phase_hess_start,
                phase_full_grad_start, phase_prior_grad_start, phase_fd_curvature_grad_start, phase_potential_start,
                phase_grid_start, phase_pipeline_start, phase_time_start)
            return nothing
        end

        criterion_horizon = _step_horizon(criterion, state)
        adapter_horizon = adaptation_horizon(
            adapter, state, flow, adaptation_grad, phase, stats)
        adapter_owns_horizon = isfinite(adapter_horizon) &&
            adapter_horizon <= criterion_horizon
        _observe_step(observer, :before_step, phase, state,
            criterion_horizon, adapter_horizon, :pending, stats)
        prepare_trace_storage_boundary!(trace_manager, phase)
        event_type = _step!(rng, state, model_, flow, alg_, cache, stats,
            trace_manager, boundary_policy, phase,
            min(criterion_horizon, adapter_horizon),
            adapter_owns_horizon ? :anchor_selection_boundary : :horizon_hit)
        _observe_step(observer, :after_step, phase, state,
            criterion_horizon, adapter_horizon, event_type, stats)
        event_type === :anchor_selection_boundary ||
            update!(criterion, state, trace_manager, stats, event_type)

        adapt!(rng, adapter, state, flow, adaptation_grad, trace_manager;
            phase, stats, event_type)
        _observe_step(observer, :after_adapt, phase, state,
            criterion_horizon, adapter_horizon, event_type, stats)
        _handle_gradient_adaptation!(adapter, alg_)
        _handle_dynamics_adaptation!(rng, adapter, alg_, state, flow, stats,
            trace_manager, phase)

        check_health!(health, stats)
        _update_progress!(progress, prg, tstop, T, progress_stops, state)
    end
end

function _handle_gradient_adaptation!(
    adapter::AbstractAdapter,
    alg_::PoissonTimeStrategy,
)
    did_gradient_adapt(adapter) || return nothing
    _invalidate_cached_gradient!(alg_)
    return nothing
end

function _handle_dynamics_adaptation!(
    rng::Random.AbstractRNG,
    adapter::AbstractAdapter,
    alg_::PoissonTimeStrategy,
    state::AbstractPDMPState,
    flow::ContinuousDynamics,
    stats::AbstractStatisticCounter,
    trace_manager::TraceManager,
    phase::Symbol,
)

    !did_dynamics_adapt(adapter) && return nothing

    prepare_dynamics_adaptation_storage_boundary!(trace_manager, phase,
        state)
    record_dynamics_adaptation!(trace_manager, state, flow, phase)

    _reset_inner_grid!(alg_)
    _inc_counter_grid_resets_from_dynamics_adaptation(stats)

    state isa StickyPDMPState && _invalidate_boundary_velocity_cache!(state)
    alg_ isa Union{StickyLoopState,AggregateStickyLoopState} && rebuild_sticky_schedule!(rng, alg_, state, flow)

    return nothing
end


function _run_phase_for_policy!(
    rng::Random.AbstractRNG,
    criterion::StoppingCriterion,
    state::AbstractPDMPState,
    model_::PDMPModel,
    flow::ContinuousDynamics,
    alg_::PoissonTimeStrategy,
    cache::NamedTuple,
    trace_manager::TraceManager,
    stats::AbstractStatisticCounter,
    health::HealthMonitor,
    phase::Symbol,
    adapter::AbstractAdapter,
    progress::Bool,
    prg,
    tstop::Base.RefValue{Float64},
    T::Float64,
    progress_stops::Int,
    boundary_policy::BoundaryHandling,
    original_model::PDMPModel,
    support_boundary_options::SupportBoundaryOptions;
    adaptation_grad=model_.grad,
    observer=nothing,
)
    try
        return _run_phase!(rng, criterion, state, model_, flow, alg_, cache, trace_manager, stats, health,
            phase, adapter, progress, prg, tstop, T, progress_stops, boundary_policy;
            adaptation_grad, observer)
    catch err
        if err isa _ProbeFailureException
            _handle_boundary!(original_model, err.ctx, support_boundary_options)
        else
            rethrow()
        end
    end
end

function _run_phase_for_policy!(
    rng::Random.AbstractRNG,
    criterion::StoppingCriterion,
    state::AbstractPDMPState,
    model_::PDMPModel,
    flow::ContinuousDynamics,
    alg_::PoissonTimeStrategy,
    cache::NamedTuple,
    trace_manager::TraceManager,
    stats::AbstractStatisticCounter,
    health::HealthMonitor,
    phase::Symbol,
    adapter::AbstractAdapter,
    progress::Bool,
    prg,
    tstop::Base.RefValue{Float64},
    T::Float64,
    progress_stops::Int,
    boundary_policy::NoBoundaryHandling,
    original_model::PDMPModel,
    support_boundary_options::SupportBoundaryOptions;
    adaptation_grad=model_.grad,
    observer=nothing,
)
    return _run_phase!(rng, criterion, state, model_, flow, alg_, cache, trace_manager, stats,
        health, phase, adapter, progress, prg, tstop, T, progress_stops, boundary_policy;
        adaptation_grad, observer)
end


_phase_criterion(::Nothing, T::Real) = _CommonPhaseCriterion(; T)
_phase_criterion(c::FixedTimeCriterion, ::Real) = _CommonPhaseCriterion(; T=c.T)
_phase_criterion(c::EventCountCriterion, ::Real) =
    _CommonPhaseCriterion(; max_events=c.max_events, event_source=c)
_phase_criterion(c::StoppingCriterion, ::Real) = c

_step_horizon(::StoppingCriterion, state) = Inf
_step_horizon(c::FixedTimeCriterion, state) = max(0.0, c.end_time - state.t[])
_step_horizon(c::_CommonPhaseCriterion, state) = c.check_time ? max(0.0, c.end_time - state.t[]) : Inf
_step_horizon(c::AdaptiveWarmupCriterion, state) =
    max(0.0, c.start_time + c.max_time - state.t[])
_step_horizon(c::AnyCriterion, state) = minimum(child -> _step_horizon(child, state), c.criteria)

"""
    PDMPSamplers.StagedSelection([adapter]; fraction=0.5)

Experimental Julia-only warmup schedule for a fresh `Sticky` or
`AggregateSticky` chain. Pass it as the `adapter` keyword to `pdmp_sample`.
Run the inner sampler with all coordinates active for `fraction` of a positive,
fixed warmup duration. Fit the dynamics there using the supplied adapter or
the flow's usual warmup adapter. Then freeze the fit, redraw the joint
velocity and enable selection for the rest of warmup. Only the subsequent
main phase contributes retained samples.

The fraction must be strictly between zero and one. Explicit continuation
masks and stored velocities are incompatible with this all-active start.
This schedule enables continuous-only fits before selection. It has no
established general accuracy advantage over starting selection immediately.
"""
struct StagedSelection{A<:AbstractAdapter} <: AbstractAdapter
    adapter::A
    fraction::Float64
    function StagedSelection(adapter::A=NoAdaptation(); fraction::Real=0.5) where {A<:AbstractAdapter}
        adapter isa StagedSelection && throw(ArgumentError("nested selection schedules"))
        0 < Float64(fraction) < 1 || throw(ArgumentError("fraction must lie strictly between 0 and 1"))
        new{A}(adapter,Float64(fraction))
    end
end

_copy_adapter(a::StagedSelection) = StagedSelection(_copy_adapter(a.adapter); fraction=a.fraction)

function _selection_split(schedule, alg, duration, criterion, initial_free, stored)
    alg isa Union{Sticky,AggregateSticky} || throw(ArgumentError(
        "StagedSelection requires Sticky or AggregateSticky"))
    isnothing(criterion) || criterion isa FixedTimeCriterion || throw(ArgumentError(
        "StagedSelection needs a fixed warmup duration"))
    isnothing(initial_free) && isnothing(stored) || throw(ArgumentError(
        "StagedSelection starts all coordinates active and cannot resume a sticky state"))
    total = isnothing(criterion) ? duration : criterion.T
    split = total * schedule.fraction
    isfinite(total) && 0 < split < total || throw(ArgumentError(
        "StagedSelection needs a positive finite warmup duration"))
    split, total
end

# Providers that learn from exploration can return a fresh phase model here.
_retained_target(model, trace, adapter) = model

# Custom adapters may read the entire warmup path during finalization.
_needs_warmup_events(::AbstractAdapter) = true
_needs_warmup_events(::Union{NoAdaptation,ReferenceAdapter,BoomerangAdapter,RefreshRateAdapter}) = false
_needs_warmup_events(seq::SequenceAdapter) = any(_needs_warmup_events, seq.adapters)


function _pdmp_sample_single(
    rng::Random.AbstractRNG,
    ξ₀::SkeletonPoint, flow::FL, model::PDMPModel,
    alg::PoissonTimeStrategy,
    t₀::Real, T::Real, t_warmup::Real,
    progress::Bool, adapter::AbstractAdapter,
    stop::Union{StoppingCriterion,Nothing}, warmup_stop::Union{StoppingCriterion,Nothing},
    support_boundary_options::SupportBoundaryOptions, original_model::PDMPModel,
    statistic_counter;
    initial_free::Union{Nothing,AbstractVector{Bool}}=nothing,
    initial_stored_velocity::Union{Nothing,AbstractVector{<:Real}}=nothing,
    trace_storage::Union{Nothing,StreamingTraceStorage}=nothing,
    observer::Union{Nothing,SamplerObserver}=nothing,
) where {FL<:ContinuousDynamics}

    # TODO: it's possible to sample to have t_warmup < T...
    # we should always sample T + t_warmup!

    # TODO: this is a better design!
    # stats = StatisticCounter()
    # p = PDMPSampler(flow, with_stats(grad), alg, t₀, ξ₀)
    # (state, grad_, alg_, cache) = iterate(p)

    # this part should be a new function, so that the top part only does setup/ resuming is easy
    # s = with_progress(with_stopping_criterion(p, <conditions>))
    # trace = PDMPTrace()

    # burnin
    # Iterators.advance(trace, 0)

    # aa = 1:2:11
    # it = Iterators.drop(aa, 3)
    # first(it)

    isnothing(stop) && !(T > 0) && throw(ArgumentError("T must be positive, got $T"))
    t_warmup >= 0 || throw(ArgumentError("t_warmup must be >= 0, got $t_warmup"))

    t_start = time_ns()
    initialization_allocated_start = Base.gc_bytes()

    warmup_stop isa FixedTimeCriterion && (t_warmup = warmup_stop.T)
    has_warmup = !isnothing(warmup_stop) || t_warmup > 0
    staged = adapter isa StagedSelection
    if staged
        fit_time, t_warmup = _selection_split(adapter,alg,t_warmup,warmup_stop,
            initial_free,initial_stored_velocity)
        adapter = adapter.adapter
        warmup_stop = nothing
    else
        fit_time = has_warmup && iszero(t_warmup) && !(warmup_stop isa FixedTimeCriterion) ?
            100.0 : t_warmup
    end
    fit_alg = staged ? alg.alg : alg
    warmup_model = has_warmup ? _warmup_target(adapter, flow, model, fit_alg) : model
    state, phase_model, phase_alg, phase_cache, stats = initialize_state(
        rng, flow, warmup_model, alg, t₀, ξ₀;
        statistic_counter, initial_free, initial_stored_velocity, staged)
    installed_initial_state = PDMPTerminalState(state, flow)

    validate_state(state, flow, "at initialization")

    t_warmup_abs = t₀ + t_warmup
    trace_manager = trace_storage === nothing ?
        TraceManager(state, flow, alg, t_warmup_abs) :
        TraceManager(state, flow, alg, t_warmup_abs, trace_storage)
    health = HealthMonitor()
    # Adapt through the statistics-wrapped gradient that actually drives the
    # warmup phase. For a subsampled warmup it is the authoritative live CV
    # whose envelope was copied by `with_stats`. Passing the unwrapped
    # construction-time CV here lets anchor callbacks update shared providers
    # while leaving the live phase envelope stale.
    warmup_grad = phase_model.grad
    if adapter isa CurvatureAdaptation
        adapter = ReferenceAdapter(model.d, adapter)
    end
    # Even during the continuous fit, diagonal adaptation must respect
    # future sticky faces. A short fit away from zero can otherwise produce
    # tiny orbits that almost never reach the selection boundary.
    mask_alg = staged && flow isa MutableBoomerang && flow.Γ isa Diagonal ? alg : fit_alg
    adapter = adapter isa NoAdaptation ? default_warmup_adapter(
        flow, warmup_grad, fit_time, t₀;
        can_stick=_adaptation_can_stick(mask_alg)) : adapter

    # Both durations are phase-local: the main run lasts T after the warmup ends.
    if !isnothing(trace_storage) && !trace_storage.write_events &&
            warmup_stop isa Union{Nothing,FixedTimeCriterion,EventCountCriterion} &&
            !support_boundary_options.detect_boundaries && !_needs_warmup_events(adapter)
        get_warmup_trace(trace_manager).write_events = false
    end
    warmup_criterion = _phase_criterion(warmup_stop, fit_time)
    stop_criterion = _phase_criterion(stop, T)
    boundary_policy = _boundary_policy(support_boundary_options)

    # progressmanager = ProgressManager(progress, T, t₀, t_warmup, progress_stops)
    progress_stops = 300
    # The progress bar spans the warmup and the main run.
    T_float = Float64(t_warmup + T)
    if progress
        prg = ProgressMeter.Progress(progress_stops, dt=1)
        tstop = Ref(t₀ + T_float / progress_stops)
    else
        prg = nothing
        tstop = Ref(Inf)
    end
    _set_counter_initialization_elapsed_time(stats, (time_ns() - t_start) / 1e9)
    _set_counter_initialization_allocated_bytes(
        stats, Float64(Base.gc_bytes() - initialization_allocated_start))

    if has_warmup
        warmup_phase_start = time_ns()
        _run_phase_for_policy!(rng, warmup_criterion, state, phase_model, flow, phase_alg, phase_cache,
            trace_manager, stats, health, :warmup, adapter, progress, prg, tstop, T_float,
            progress_stops, boundary_policy, warmup_model, support_boundary_options;
            adaptation_grad=warmup_grad, observer)
        staged || finish_trace_phase!(trace_manager, state, flow, :warmup)
        _set_counter_warmup_phase_elapsed_time(
            stats, (time_ns() - warmup_phase_start) / 1e9)
    end

    transition_start = time_ns()
    adapter_finish_start = time_ns()
    if has_warmup && state.t[] > t₀
        model = _retained_target(model, get_warmup_trace(trace_manager), adapter)
    end
    did_adapt = _finish_adaptation!(rng,adapter, state, flow, warmup_grad, trace_manager, stats)
    scale_min, scale_max = _metric_scale_extrema(flow)
    free_time_min, free_time_max = _adaptation_free_time_extrema(adapter)
    _set_counter_final_metric_scale_min(stats, scale_min)
    _set_counter_final_metric_scale_max(stats, scale_max)
    _set_counter_adaptation_updates(stats, _adaptation_update_count(adapter))
    _set_counter_preconditioner_updates(
        stats, _preconditioner_update_count(adapter))
    _set_counter_boomerang_updates(stats, _boomerang_update_count(adapter))
    _set_counter_adaptation_free_time_min(stats, free_time_min)
    _set_counter_adaptation_free_time_max(stats, free_time_max)
    _set_counter_warmup_adapter_finish_elapsed_time(
        stats, (time_ns() - adapter_finish_start) / 1e9)
    main_sampler_initialization_start = time_ns()
    main_sampler_initialization_allocated_start = Base.gc_bytes()
    if staged
        # The all-active mask stays attached to the trace, but the outer
        # scheduler, proposal cache and active-set providers start afresh.
        all(state.free) || error("selection changed during all-active warmup")
        state.ξ.θ .= initialize_velocity(rng,flow,model.d)
        _invalidate_boundary_velocity_cache!(state)
        prepare_dynamics_adaptation_storage_boundary!(trace_manager,:warmup,state)
        record_dynamics_adaptation!(trace_manager,state,flow,:warmup)
        # Keep the live anchor and envelope together when the target is unchanged.
        if warmup_model !== model
            phase_model = with_stats(model, stats)
        end
        phase_alg, phase_cache = _phase_strategy(rng, flow, phase_model, alg, state, stats)
        adapter = NoAdaptation()
        _run_phase_for_policy!(rng, _phase_criterion(nothing,t_warmup-fit_time), state,
            phase_model, flow, phase_alg, phase_cache, trace_manager, stats, health, :warmup,
            adapter, progress, prg, tstop, T_float, progress_stops, boundary_policy,
            model, support_boundary_options; observer)
        finish_trace_phase!(trace_manager,state,flow,:warmup)
        _set_counter_warmup_phase_elapsed_time(stats,(time_ns()-warmup_phase_start)/1e9)
        transition_start = main_sampler_initialization_start = time_ns()
        main_sampler_initialization_allocated_start = Base.gc_bytes()
    elseif warmup_model !== model
        phase_model, phase_alg, phase_cache = _initialize_phase(rng, flow, model, alg, state, stats)
    elseif did_adapt
        _reset_inner_grid!(phase_alg)
        state isa StickyPDMPState && rebuild_sticky_schedule!(rng, phase_alg, state, flow)
    end
    _set_counter_main_sampler_initialization_elapsed_time(
        stats, (time_ns() - main_sampler_initialization_start) / 1e9)
    _set_counter_main_sampler_initialization_allocated_bytes(stats,
        Float64(Base.gc_bytes() - main_sampler_initialization_allocated_start))
    algorithm_finish_start = time_ns()
    finish_warmup!(phase_alg, stats, flow)
    _set_counter_algorithm_warmup_finish_elapsed_time(
        stats, (time_ns() - algorithm_finish_start) / 1e9)
    _set_counter_transition_elapsed_time(stats, (time_ns() - transition_start) / 1e9)

    retained_initial_state = PDMPTerminalState(state, flow)
    main_phase_start = time_ns()
    main_phase_allocated_start = Base.gc_bytes()
    _run_phase_for_policy!(rng, stop_criterion, state, phase_model, flow,
        phase_alg, phase_cache, trace_manager, stats, health, :main,
        adapter, progress, prg, tstop, T_float, progress_stops,
        boundary_policy, original_model, support_boundary_options; observer)
    finish_trace_phase!(trace_manager, state, flow, :main)
    _set_counter_main_phase_elapsed_time(stats, (time_ns() - main_phase_start) / 1e9)
    _set_counter_main_phase_allocated_bytes(
        stats, Float64(Base.gc_bytes() - main_phase_allocated_start))

    finalization_start = time_ns()
    _record_final_grid_state!(phase_alg, stats)
    trace = compact(get_main_trace(trace_manager))
    _set_counter_finalization_elapsed_time(stats, (time_ns() - finalization_start) / 1e9)
    _set_counter_elapsed_time(stats, (time_ns() - t_start) / 1e9)

    endpoint = PDMPTerminalState(state, flow)
    return trace, stats, installed_initial_state, retained_initial_state, endpoint

end

function initialize_state(rng::Random.AbstractRNG, flow::ContinuousDynamics, model::PDMPModel, alg::PoissonTimeStrategy, t₀::Real, ξ₀::SkeletonPoint;
        statistic_counter=StatisticCounter, initial_free=nothing,
        initial_stored_velocity=nothing, staged=false)
    if requires_sticky_state(alg) && flow isa PreconditionedDynamics &&
            underlying_flow(flow) isa StructuredBoomerang
        throw(ArgumentError("Structured sticky Boomerang requires an unwrapped reference"))
    end
    ξ = copy(ξ₀)
    t = t₀
    stats = statistic_counter()
    state = if requires_sticky_state(alg)
        free = isnothing(initial_free) ?
            .!(iszero.(ξ.x) .&& iszero.(ξ.θ)) : BitVector(initial_free)
        stored = isnothing(initial_stored_velocity) ? zeros(length(ξ)) :
            Float64.(initial_stored_velocity)
        length(free) == length(ξ) || throw(DimensionMismatch(
            "initial_free length does not match state dimension"))
        length(stored) == length(ξ) || throw(DimensionMismatch(
            "initial_stored_velocity length does not match state dimension"))
        StickyPDMPState(Ref(float(t)), ξ, free, stored)
    else
        (isnothing(initial_free) && isnothing(initial_stored_velocity)) ||
            throw(ArgumentError("sticky continuation state supplied to a non-sticky sampler"))
        PDMPState(t, ξ)
    end
    if staged
        # A conventional sticky start may have supplied zero velocity at
        # zero. Redraw the joint velocity before activating those coordinates.
        all(state.free) || (state.ξ.θ .= initialize_velocity(rng,flow,length(ξ)))
        fill!(state.free,true)
        set_active_set!(model,state.free)
        alg = alg.alg
    end
    initialize_flow_state!(state, flow)
    model_, alg_, cache = _initialize_phase(rng, flow, model, alg, state, stats)
    return state, model_, alg_, cache, stats
end

function _initialize_phase(rng, flow, model, alg, state, stats)
    wrapped = with_stats(model, stats)
    internal, cache = _phase_strategy(rng, flow, wrapped, alg, state, stats, model.grad)
    return wrapped, internal, cache
end

function _phase_strategy(rng, flow, model, alg, state, stats, grad=model.grad)
    ξ = state.ξ
    cache = add_gradient_to_cache(initialize_cache(rng, flow, grad, alg, state.t[], ξ), ξ)
    return _to_internal(alg, rng, flow, model, state, cache, stats), cache
end
