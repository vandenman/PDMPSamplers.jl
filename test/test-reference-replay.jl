module ReferenceReplay
include("compatibility/fixture.jl")

function sample(flow; storage=nothing, warmup=0., warmup_stop=nothing)
    x = fill(0.25,d)
    v = P.initialize_velocity(Xoshiro(41),flow,d)
    x[1] = v[1] = 0.0
    pdmp_sample(SkeletonPoint(x,v),flow,target(false),strategy(:sticky,8),
        0.,16.,warmup; seed=408,progress=false,trace_storage=storage,warmup_stop,
        statistic_counter=P.DevelStatisticCounter)
end

@testset "Structured sticky replay restores velocities on all free coordinates" begin
    for (s,a) in ((:dense,:fixed),(:sparse,:laplace),(:block,:laplace),(:block,:relative))
        mktempdir() do dir
            warmup = a === :relative ? 8. : 0.
            dense = sample(dynamics(s,a);warmup)
            storage = StreamingTraceStorage(dir;buffer_events=2)
            stream = sample(dynamics(s,a);storage,warmup)
            st = only(stream.stats)
            @test st.sticky_unfreezes > 0
            @test st.sticky_freezes > 0
            expected = Matrix(P.PDMPDiscretize(only(dense.traces),0.125))
            actual = P.streaming_dense_time_uniform_states(only(stream.traces),1.,129)
            @test expected ≈ transpose(actual) atol=1e-10
        end
    end
end

@testset "Explicit warmup stops enable fitted adaptation" begin
    for a in (:mean,:relative)
        run(;kwargs...) = sample(dynamics(:block,a);kwargs...)
        positional = run(warmup=8.)
        timed = run(warmup_stop=P.FixedTimeCriterion(8.))
        counted = run(warmup_stop=P.EventCountCriterion(8))
        @test only(timed.stats).boomerang_updates == only(positional.stats).boomerang_updates > 0
        @test only(timed.retained_initial_states).flow.μ ≈ only(positional.retained_initial_states).flow.μ
        @test only(counted.stats).boomerang_updates > 0
    end
end
end
