# A minimal low-rank check independent of the integrator or thinning grid.
# Use the same residual variance floor as the empirical covariance update.
using PDMPSamplers, LinearAlgebra, Test
let P = PDMPSamplers
    lrp = P.LowRankPrecision(2,1)
    lrp.D .= P.BOOM_DIAG_FLOOR^2
    lrp.Λ .= 1
    lrp.V[:,1] .= [0.,1.]
    P.lowrank_precompute!(lrp)
    v = [0.,1.]
    # The first coordinate is frozen. The active covariance is a scalar
    # close to one, so this solve has no conditioning problem on the face.
    expected = v / (1 + lrp.D[2])
    @testset "Empirical low-rank precision on an active coordinate" begin
        @test P.lowrank_mul!(zeros(2),lrp,v,1.,0.) ≈ expected
        @test P.lowrank_quadform(lrp,v) ≈ dot(v,expected)
    end
end
