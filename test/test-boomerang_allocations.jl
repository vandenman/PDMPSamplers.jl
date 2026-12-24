module BoomerangAllocations
using Test
include(joinpath(@__DIR__,"helper-boomerang-audit.jl"))
@testset "Preallocated Boomerang events and reference updates" begin
    for scheme in (:diagonal,:lowrank,:fullrank,:block), ρ in (0.,0.4)
        flow = fixture(scheme,34,ρ)
        copied = copy(flow)
        @test flow.refresh_buffer !== copied.refresh_buffer
        fresh = P.initialize_velocity(Xoshiro(2),flow,34)
        @test fresh ≈ P.initialize_velocity(Xoshiro(2),fixture(scheme,34,0.),34)
        v = ones(34)
        P.refresh_velocity!(Xoshiro(2),v,flow)
        @test v ≈ ρ .+ sqrt(1-ρ^2).*fresh
        report = audit(flow)
        for op in (:move,:refresh,:reflect,:correction,:moments,:sample256)
            @test first(report[op]) == 0
        end
        if scheme != :lowrank
            @test first(report.refit)==0
        end
    end
    f = fixture(:block,8,0.)
    @test isnothing(f.L)
    @test collect(P._metric_scale_extrema(f)) ≈ collect(extrema(1 ./ sqrt.(diag(inv(Matrix(f.Γ.Q))))))
    model = PDMPModel(8,FullGradient((g,x)->copyto!(g,x)))
    alg = Sticky(GridThinningStrategy(),ones(8))
    initial = SkeletonPoint(zeros(8),ones(8))
    state = first(P.initialize_state(Xoshiro(1),f,model,alg,0.,initial))
    @test state isa P.StickyPDMPState
    @test all(state.free)
    @test !P._velocity_preserving_sticky(f)
    @test_throws ArgumentError P.default_dynamics_adapter(f,1.,0.;
        options=P.BoomerangAdaptationOptions(center_nonstickable=false))
    @test_throws ArgumentError P.default_dynamics_adapter(f,1.,0.;variance_floor_mask=trues(8))
end

@testset "Boomerang constructors preserve diagonal factors" begin
    Q = Diagonal([2.0, 0.5])
    for build in (PDMPSamplers.Boomerang, PDMPSamplers.MutableBoomerang)
        flow = build(Q, zeros(2))
        @test flow.Γ === Q
        @test flow.L isa Diagonal
        @test flow.ΣL isa Diagonal
        @test flow.L * flow.L' ≈ Q
        @test flow.ΣL * flow.ΣL' ≈ inv(Q)
    end
end
end
