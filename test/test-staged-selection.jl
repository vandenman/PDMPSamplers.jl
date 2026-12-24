using Test, PDMPSamplers, LinearAlgebra, Statistics

@testset "Staged sticky warmup" begin
    y = [0.5,-2.5]
    model = PDMPModel(2, FullGradient((g,x)->(@. g = 2*x-y)), (g,x,v)->(@. g = 2*v))
    grid = GridThinningStrategy()
    alg = Sticky(grid, [0.1,1.] ./ sqrt(2π))
    start = SkeletonPoint(zeros(2),zeros(2))
    schedule = PDMPSamplers.StagedSelection(;fraction=0.25)
    for f in (0.,1.,NaN)
        @test_throws ArgumentError PDMPSamplers.StagedSelection(;fraction=f)
    end
    @test_throws ArgumentError PDMPSamplers.StagedSelection(schedule)
    for (a,w,kw) in ((grid,8.,(;)),(alg,0.,(;)),(alg,8.,(;initial_free=falses(2))),
                     (alg,8.,(;warmup_stop=EventCountCriterion(5))))
        @test_throws ArgumentError pdmp_sample(start,ZigZag(2),model,a,3.,8.,w;
            adapter=schedule,progress=false,kw...)
    end

    seen = NamedTuple[]
    observer = PDMPSamplers.SamplerObserver(phase_start=(phase,s,m,f,a,c)->
        push!(seen,(;phase,t=s.t[],free=copy(s.free),v=copy(s.ξ.θ),μ=copy(f.μ),Γ=copy(f.Γ))))
    flow = AdaptiveBoomerang(2;scheme=:diagonal,λref=.5)
    ch = pdmp_sample(start,flow,model,alg,3.,8.,8.;adapter=schedule,observer,
        progress=false,seed=901)
    @test getproperty.(seen,:phase) == [:warmup,:warmup,:main]
    @test getproperty.(seen,:t) ≈ [3.,5.,11.]
    @test all(seen[1].free) && all(seen[2].free)
    @test all(!iszero,seen[1].v)
    @test iszero(seen[2].μ) && iszero(seen[3].μ)
    @test seen[2].Γ == seen[3].Γ == only(ch.terminal_states).flow.Γ
    @test only(ch.retained_initial_states).t ≈ 11.
    @test only(ch.terminal_states).t ≈ 19.

    mktempdir() do dir
        storage = StreamingTraceStorage(dir;buffer_events=32,write_events=false,
            online_batches=16,online_duration=8.,online_grid_spacing=.5)
        stream = pdmp_sample(start,ZigZag(2),model,alg,0.,8.,8.;adapter=schedule,
            seed=902,progress=false,trace_storage=storage)
        @test sum(online_summaries(only(stream.traces)).batch_time) ≈ 8.
    end

    chains = pdmp_sample(start,ZigZag(2),model,alg,0.,20_000.,100.;
        adapter=schedule,n_chains=2,progress=false,seed=903)
    odds = [0.1,1.] .* exp.(y.^2/4) ./ sqrt(2.)
    @test length(chains.traces) == 2
    @test maximum(abs.(inclusion_probs(chains) - odds ./ (1 .+ odds))) < .025
    for tr in chains.traces
        p = inclusion_probs(tr)
        m = mean(tr)
        @test maximum(abs.(m ./ p - y/2)) < .08
        @test maximum(abs.((diag(cov(tr))+m.^2) ./ p - (m ./ p).^2 .- .5)) < .08
    end
end
