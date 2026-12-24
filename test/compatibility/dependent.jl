module DependentStickyOracle
using PDMPSamplers, Random, LinearAlgebra, Test, Statistics
const P = PDMPSamplers
@testset "Gaussian dependent slab, correlated sparse reference" begin
    # Prior-only target. Conditional on the model, the active coefficients
    # have a marginal of Σ. In particular E[x₁x₂] = p₁p₂Σ₁₂.
    Σ = [1. .65; .65 1.]
    probabilities = [.35,.6]
    slab = P.DenseGaussianSlab(zeros(2),Σ,1:2)
    prior = P.BernoulliModelPrior(probabilities)
    H = inv(Σ)
    target = P.DependentSlabTarget(2,(g,x)->mul!(g,H,x),slab,prior;
        posterior_hvp=(g,x,v)->mul!(g,H,v))
    grid = GridThinningStrategy(;N=12,N_min=12,t_max=.35,α⁺=1.,bound_violation=:throw)
    alg = P.AggregateSticky(grid,P.SummedRateClock(slab,prior),trues(2))
    Q = [1.2 .55; .55 1.]
    ref = laplace_reference(zeros(2);structure=:sparse,strict=true,
        logdensity_gradient=x->(-dot(x,Q,x)/2,-Q*x),
        logdensity_hessian=x->(0.,zeros(2),-Q))
    flow = AdaptiveBoomerang(ref;adapt=:fixed, λref=.8)
    chain = pdmp_sample(SkeletonPoint(zeros(2),zeros(2)),flow,PDMPModel(target;hvp=true),
        alg,0.,20_000.,100.;seed=6501,progress=false,statistic_counter=P.DevelStatisticCounter)
    p = inclusion_probs(chain)
    tr = only(chain.traces)
    m = mean(tr)
    S = cov(tr)+m*m'
    println((;p,m,S))
    @test only(chain.stats).grid_bound_violations == 0
    @test maximum(abs,p-probabilities) < .035
    @test maximum(abs,m) < .04
    @test maximum(abs,diag(S)-probabilities) < .055
    @test abs(S[1,2]-prod(probabilities)*Σ[1,2]) < .035
end
end
