using PDMPSamplers, Random, LinearAlgebra, SparseArrays, Test
const P = PDMPSamplers
const d = 6
const Q = let A = Matrix(1.6I, d, d)
    A[1:end-1, end] .= 0.13
    A[end, 1:end-1] .= 0.13
    A
end

# Four rows add 0.6I to the deterministic part of the Gaussian precision.
# Each row gradient is w_i*x, with Lipschitz bound w_i. A two-row sample
# varies with the subset and its scaled expectation restores the full gradient.
function target(batch)
    if !batch
        return PDMPModel(d, FullGradient((g,x) -> mul!(g,Q,x)), (g,x,v) -> mul!(g,Q,v))
    end
    weights = [0.06, 0.12, 0.18, 0.24]
    A = Q - sum(weights)*I
    function residual!(g,x,subset,anchor)
        w = sum(i -> weights[i], subset)
        @. g = w*(x-anchor)
    end
    anchor = zeros(d)
    bound = P.TrajectoryResidualEnvelope(reshape(weights,1,:), anchor)
    cv = SubsampledControlVariate((g,x) -> mul!(g,A,x), residual!, bound, anchor, 2;
        deterministic_hvp! = (g,x,v) -> mul!(g,A,v))
    PDMPModel(d, cv)
end

function reference(structure)
    r = laplace_reference(zeros(d); structure, strict=true,
        logdensity_gradient=x -> (-dot(x,Q,x)/2,-Q*x),
        logdensity_hessian=x -> (-dot(x,Q,x)/2,-Q*x,-Q))
    @assert r.structure == structure
    r
end

include("cases.jl")

function dynamics(s,a)
    if a == :fixed
        s == :zigzag && return ZigZag(d)
        s == :bps && return BouncyParticle(d,0.5)
        s == :identity && return Boomerang(d,0.5)
        return Boomerang(s == :dense ? copy(Q) : Diagonal(fill(1.3,d)),zeros(d),0.5)
    elseif a == :empirical || a == :curvature
        return AdaptiveBoomerang(d; scheme=s == :dense ? :fullrank : s, λref=0.5)
    end
    adapt = a == :laplace ? :fixed : a == :relative ? :lowrank :
            a == :fitted_empirical ? :empirical : :mean
    AdaptiveBoomerang(reference(s); adapt, rank=2, λref=0.5)
end

function exercise(flow, model, alg, adapter, warm, seed)
    # Start on a sticky face so release and return must both work.
    x = fill(0.25,d)
    v = P.initialize_velocity(Xoshiro(41),flow,d)
    if P.requires_sticky_state(alg)
        x[1] = v[1] = 0.0
    end
    chain = pdmp_sample(SkeletonPoint(x,v),flow,model,alg,0.,32.,warm;
        seed,progress=false,adapter,statistic_counter=P.DevelStatisticCounter)
    st = only(chain.stats)
    z = only(chain.terminal_states)
    @assert z.t ≈ warm + 32.
    @assert all(isfinite,z.position) && all(isfinite,z.physical_velocity)
    @assert st.grid_bound_violations == 0
    @assert st.reflections_accepted + st.refreshment_events > 0
    if warm > 0
        start = only(chain.retained_initial_states).flow
        @assert all(isfinite,start.μ) && !iszero(start.μ) && start.μ == z.flow.μ
        if adapter isa CurvatureAdaptation ||
                (adapter isa PDMPSamplers.StagedSelection && adapter.adapter isa CurvatureAdaptation)
            precision = start.Γ isa P.BlockPrecision ? start.Γ.Q : start.Γ
            @assert precision ≈ Q
        end
    end
    (st.sticky_freezes,st.sticky_unfreezes,st.main_subsampling_subset_evaluations,
     st.boomerang_updates)
end

function strategy(kind, N)
    alg = GridThinningStrategy(; N, N_min=N, t_max=0.3, bound_violation=:throw)
    kind == :continuous && return alg
    kind == :sticky && return Sticky(alg,[1.; fill(Inf,d-1)])
    # Exercise the aggregate clock separately from the independent sticky
    # scheduler. Unit Gaussian slabs keep the target common across masks.
    slab = P.DenseGaussianSlab(zeros(2),Matrix(1.0I,2,2),1:2)
    odds = P.BernoulliModelPrior(fill(0.5,2))
    clock = P.SummedRateClock(slab,odds)
    P.AggregateSticky(alg,clock,BitVector(i <= 2 for i in 1:d))
end
