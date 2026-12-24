module EmpiricalReferenceTests
using Test, LinearAlgebra, Random, PDMPSamplers
const P = PDMPSamplers

include("compatibility/precision.jl")

function allocation_check(A, x, y)
    @allocated begin
        P.lowrank_precompute!(A)
        P.lowrank_mul!(y, A, x, 1., 0.)
        P.lowrank_quadform(A, x)
    end
end

@testset "Low-rank solves with nearly saturated modes" begin
    rng = Xoshiro(718)
    A = P.LowRankPrecision(9, 6)
    A.Λ .= exp.(range(-2,2;length=6))
    A.V .= randn(rng, 9, 6)
    x = randn(rng, 9)
    for residual in (1., 1e-6, 1e-12, 1e-16)
        # Three independent diagonal coordinates leave the full matrix
        # well conditioned even when six residual variances approach zero.
        A.D[1:6] .= residual
        P.lowrank_precompute!(A)
        C = Diagonal(A.D) + A.V * Diagonal(A.Λ) * A.V'
        expected = C \ x
        y = copy(x)
        @test P.lowrank_mul!(y,A,y,2.,-0.5) ≈ 2expected - 0.5x rtol=1e-10
        @test P.lowrank_quadform(A,x) ≈ dot(expected,x) rtol=1e-10
        @test P.lowrank_quadform(A,x) >= 0
        allocation_check(A,x,y)
        @test allocation_check(A,x,y) == 0
    end
end

@testset "Spike time does not determine the empirical slab scale" begin
    for scheme in (:fullrank, :lowrank)
        flow = AdaptiveBoomerang(4; scheme, rank=2)
        stats = P.WelfordBoomerangStats(4; fullrank=true)
        stats.total_time = 20.
        stats.free_time .= [0., 2., 20., 20.]
        stats.sum_x_dt .= [0., 2., 20., 0.]
        stats.sum_x2_dt .= [0., 8., 60., 40.]
        stats.sum_xy_dt .= [0. 0 0 0; 0 8 3 1; 0 3 60 10; 0 1 10 40]
        mask = BitVector([true,true,false,false])
        ws = P.FullrankWorkspace(4)
        scale(i,j) = P._boomerang_covariance_entry(flow,i,j)
        function update(options; floor=zeros(4))
            P.update_boomerang!(flow,stats,Val(scheme),ws,options,mask,floor)
        end
        update(P.BoomerangAdaptationOptions(); floor=[2.,0.,0.,0.])
        @test flow.μ ≈ [0.,0.,1.,0.]
        @test P._reference_variances(flow) ≈ [2.,1.,2.,2.]
        @test scale(3,4) ≈ 0.5 * (1 - 0.5/1.4)
        @test all(iszero(scale(i,j)) for i in 1:2 for j in i+1:4)
        update(P.BoomerangAdaptationOptions(adapt_stickable_scales=true))
        @test P._reference_variances(flow) ≈ [2.,1.,2.,2.]
        update(P.BoomerangAdaptationOptions(adapt_stickable_scales=true,
            sticky_min_free_time=2.,center_nonstickable=false))
        @test iszero(flow.μ)
        @test P._reference_variances(flow) ≈ [2.,4.,3.,2.]
        @test all(iszero(scale(i,j)) for i in 1:2 for j in i+1:4)
    end
end
end
