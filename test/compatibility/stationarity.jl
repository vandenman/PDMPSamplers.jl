module StickyStationarity
using PDMPSamplers, Random, LinearAlgebra, Test, Statistics
const P = PDMPSamplers

# Independent N(y/2,1/2) slabs. The fifth coordinate is shared by the
# deliberately correlated reference, but not by the target.
const y = [.6,-1.6,1.,.2,-.8]
const Q = [Matrix(2.0I,4,4) fill(.65,4); fill(.65,1,4) 1.5]
const μ = [.4,-.3,0.,.1,.2]
function target(batch)
    if !batch
        return PDMPModel(5,FullGradient((g,x)->(@. g=2*x-y)),(g,x,v)->(@. g=2*v))
    end
    weights = [.06,.12,.18,.24]
    function residual!(g,x,subset,anchor)
        w = sum(i -> weights[i], subset)
        @. g = w*(x-anchor)
    end
    anchor = zeros(5)
    bound = P.TrajectoryResidualEnvelope(reshape(weights,1,:),anchor)
    cv = SubsampledControlVariate((g,x)->(@. g=1.4*x-y), residual!,bound,anchor,2;
        deterministic_hvp! = (g,x,v)->(@. g=1.4*v))
    PDMPModel(5,cv)
end

function check(structure, batch, aggregate, seed)
    ref = laplace_reference(μ;structure,strict=true,
        logdensity_gradient=x->(-dot(x-μ,Q,x-μ)/2,-Q*(x-μ)),
        logdensity_hessian=x->(0.,zeros(5),-Q))
    flow = AdaptiveBoomerang(ref;adapt=:fixed, λref=.8)
    # Isolate stationarity from numerical tangent interpolation. On every
    # face, r'' = -4v'(aI-C⁻¹)(x-μ) - v'(aμ-y), and ‖C⁻¹‖ ≤ ‖Q‖.
    a = batch ? 1.4 : 2.
    scale = 2(a + opnorm(Q))
    offset = norm(a*μ-y)
    function curvature_bound(state,flow,left,right)
        x,v = state.ξ.x,state.ξ.θ
        radius² = sum(i -> abs2(x[i]-μ[i])+abs2(v[i]),eachindex(x))
        scale*radius² + offset*sqrt(radius²)
    end
    grid = GridThinningStrategy(;N=8,N_min=8,t_max=.35,bound_violation=:throw,
        curvature_bound=("--numerical" in ARGS ? nothing : curvature_bound))
    alg = if aggregate
        slab = P.DenseGaussianSlab(zeros(2),Matrix(1.0I,2,2),1:2)
        clock = P.SummedRateClock(slab,P.BernoulliModelPrior(fill(.5,2)))
        P.AggregateSticky(grid,clock,BitVector([true,true,false,false,false]))
    else
        Sticky(grid,[fill(inv(sqrt(2π)),2);fill(Inf,3)])
    end
    start = SkeletonPoint(zeros(5),[0.,0.,.1,.3,-.6])
    chain = pdmp_sample(start,flow,target(batch),alg,0.,12000.,100.;seed,progress=false,
        statistic_counter=P.DevelStatisticCounter)
    st = only(chain.stats)
    @test st.grid_bound_violations == 0
    @test st.sticky_freezes > 500 && st.sticky_unfreezes > 500
    @test (st.subsampling_subset_evaluations > 0) == batch
    odds = exp.(y[1:2].^2 ./ 4) ./ sqrt(2)
    truth = [odds ./ (1 .+ odds);ones(3)]
    p = inclusion_probs(chain)
    tr = only(chain.traces)
    m = mean(tr)
    v = diag(cov(tr))
    conditional = m ./ p
    variance = (v .+ m.^2) ./ p .- conditional.^2
    println((;structure,batch,aggregate,p,conditional,variance))
    flush(stdout)
    @test maximum(abs,p-truth) < .035
    @test maximum(abs,conditional-y/2) < .055
    @test maximum(abs,variance .- .5) < .06
end
@testset "Sticky Boomerang Gaussian oracle" begin
    check(:dense,false,false,560)
    check(:block,true,false,561)
    check(:sparse,false,true,562)
    check(:block,true,true,563)
end
end
