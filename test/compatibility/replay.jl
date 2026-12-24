module Replay
include("fixture.jl")

# Reproduce the original failing seeds without retrying missing transitions.
function diagnose()
    for (s,a,kind) in ((:dense,:empirical,:aggregate), (:dense,:fitted_empirical,:aggregate),
                       (:lowrank,:empirical,:sticky), (:lowrank,:empirical,:aggregate)),
            batch in (false,true), seed in (408,409)
        flow = dynamics(s,a)
        alg = strategy(kind,8)
        x = fill(.25,d)
        v = P.initialize_velocity(Xoshiro(41),flow,d)
        x[1] = v[1] = 0.
        initial = P._reference_variances(flow)
        c = pdmp_sample(SkeletonPoint(x,v),flow,target(batch),alg,0.,32.,8.;
            seed,progress=false,statistic_counter=P.DevelStatisticCounter)
        st = only(c.stats)
        g = only(c.retained_initial_states).flow
        σ² = P._reference_variances(g)
        @test σ²[alg.can_stick] ≈ initial[alg.can_stick]
        @test iszero(g.μ[alg.can_stick])
        @test all(iszero(P._boomerang_covariance_entry(g,i,j))
            for i in findall(alg.can_stick) for j in 1:d if i != j)
        @test st.grid_bound_violations == 0
        println((s,a,kind,batch,seed), " events ", (st.sticky_freezes,st.sticky_unfreezes),
                " first retained SD ", sqrt(σ²[1]))
    end
end
@testset "Empirical sticky replays" begin
    diagnose()
end
end
