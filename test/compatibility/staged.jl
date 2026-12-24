# The continuous fit unlocks these combinations for both sticky schedulers.
module StagedCompatibility
include("fixture.jl")
@testset "Staged selection with a continuous reference fit" begin
    for (s,a) in ((:block,:fitted_empirical), (:dense,:curvature), (:block,:curvature)),
            batch in (false,true), kind in (:sticky,:aggregate)
        fit = a == :curvature ? CurvatureAdaptation(x -> -Q;precision_floor=0.25) :
            P.NoAdaptation()
        counts = exercise(dynamics(s,a),target(batch),strategy(kind,8),PDMPSamplers.StagedSelection(fit),8.,408)
        freezes,releases,subsets,updates = counts
        @test (subsets > 0) == batch
        @test updates > 0
        @test freezes > 0 && releases > 0
    end
end
end
