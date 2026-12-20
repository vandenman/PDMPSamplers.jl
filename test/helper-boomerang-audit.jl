using PDMPSamplers, Random, LinearAlgebra, Statistics
const P = PDMPSamplers
function audit(flow)
    n = length(flow.μ)
    rng = Xoshiro(57)
    m = PDMPModel(n,FullGradient((g,x)->copyto!(g,x)),(v,x,y)->copyto!(v,y))
    ξ = SkeletonPoint(randn(rng,n),randn(rng,n))
    strategy = GridThinningStrategy()
    state, model, alg, cache, stats = P.initialize_state(rng,flow,m,strategy,0.,ξ)
    traces = P.TraceManager(state,flow,strategy,0.)
    tm = traces.main_trace
    sizehint!(tm.times,2048)
    sizehint!(tm.positions,n,2048)
    sizehint!(tm.velocities,n,2048)
    tm.recording_capacity[] = 2048
    grad = randn(rng,n)
    ad = P.default_dynamics_adapter(flow,1.,0.,flow.policy===nothing ? 0. : 10.)
    P._start_reference!(ad,state,flow)
    P.adapt!(rng,ad,state,flow,model.grad,traces)
    P.move_forward_time!(state,0.1,flow)
    P.adapt!(rng,ad,state,flow,model.grad,traces)
    measure(f) = begin
        f()
        bytes = @allocated f()
        seconds = @elapsed f()
        (bytes,seconds)
    end
    step() = P._step!(rng,state,model,flow,alg,cache,stats,traces,P.NoBoundaryHandling(),:main,1.)
    function sample()
        for _ in 1:256
            P.prepare_trace_storage_boundary!(traces,:main)
            step()
            P.adapt!(rng,ad,state,flow,model.grad,traces;phase=:main,stats)
        end
    end
    return (move=measure(()->P.move_forward_time!(state,0.01,flow)),
        refresh=measure(()->P.refresh_velocity!(rng,state,flow)),
        reflect=measure(()->P.reflect!(state.ξ,grad,flow,cache)),
        correction=measure(()->P.correct_gradient!(grad,state.ξ.x,state.ξ.θ,flow,cache)),
        moments=measure(()->begin
            P.move_forward_time!(state,0.01,flow)
            P.adapt!(rng,ad,state,flow,model.grad,traces)
        end),
        sample256=measure(sample),
        refit=ad isa P.BoomerangAdapter ? measure(()->P.update_boomerang!(flow,ad.stats,Val(ad.scheme),ad.workspace,
            ad.options,ad.can_stick,ad.variance_floor)) : nothing)
end
function fixture(kind,n,ρ)
    if kind == :block
        Q = Matrix(2.0I,n,n)
        Q[1:end-2,end-1:end] .= 0.05
        Q[end-1:end,1:end-2] .= 0.05
        return P._block_boomerang(Q,zeros(n);ρ,λref=1.)
    end
    AdaptiveBoomerang(n;scheme=kind,ρ,λref=1.)
end
