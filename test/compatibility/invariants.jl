module ReferenceInvariants
using PDMPSamplers, LinearAlgebra, Test, Random
const P = PDMPSamplers

# On the face x₁=0 the active coordinate follows dx=v dt, dv=-x dt.
# If its velocity variance is C, stationarity in the interior requires
# λ(x,v)-λ(x,-v) = v*(∂U/∂x - x/C). Boundary flux cannot fix a failure
# of this identity for test functions supported inside that face.
function signed_rates(Q,flow)
    state = StickyPDMPState(Ref(0.),SkeletonPoint([0.,1.],[0.,1.]),BitVector([false,true]))
    grad = FullGradient((g,x) -> mul!(g,Q,x))
    cache = P.add_gradient_to_cache(P.initialize_cache(Xoshiro(1),flow,grad,
        GridThinningStrategy(),0.,state.ξ),state.ξ)
    function rate(v)
        state.ξ.θ[2] = v
        g = P.compute_gradient!(state,grad,flow,cache)
        P.λ(state,g,flow)
    end
    actual = rate(1.) - rate(-1.)
    C = P._gaussian_covariance_entry(flow,2,2)
    return actual,Q[2,2]-inv(C)
end

@testset "Boomerang reference invariants" begin
    @testset "Active face rate balance" begin
        Q = [2. 1.; 1. 2.]
        # Same covariance as inv(Q), without a small residual diagonal.
        lr = AdaptiveBoomerang(2;scheme=:lowrank, rank=1)
        lr.Γ.D .= 1/3
        lr.Γ.V[:,1] .= [1.,-1.] / sqrt(2)
        lr.Γ.Λ[1] = 2/3
        P.lowrank_precompute!(lr.Γ)
        for flow in (Boomerang(2), Boomerang(Diagonal([2.,3.]),zeros(2)),
                     Boomerang(Q,zeros(2)), AdaptiveBoomerang(Q,zeros(2)), lr)
            actual,required = signed_rates(Q,flow)
            println(nameof(typeof(flow)), " ", typeof(flow.Γ),
                " signed rate ",actual," required ",required)
            @test isapprox(actual,required;atol=1e-12)
        end
    end
    include("precision.jl")
end
end
