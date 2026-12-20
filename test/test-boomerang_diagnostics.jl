using PDMPSamplers, Random, LinearAlgebra, Statistics, Test
import QuadGK

@testset "Boomerang trajectory diagnostics" begin
    P = PDMPSamplers
    flow = Boomerang(Diagonal([2.,0.5]),[1.,-2.])
    x = [0.2, 0.7]
    v = [0.3,1.1]
    duration = 9.3
    t0 = 0.8
    point(t) = flow.μ + (x-flow.μ)*cos(t) + v*sin(t)
    vel(t) = -(x-flow.μ)*sin(t)+v*cos(t)
    times = [0.,0.01,0.3,1.7,5.1,duration]
    trace = P.PDMPTrace(times .+ t0,hcat(point.(times)...),hcat(vel.(times)...),flow)
    for c in (zeros(2),[0.4,-1.],mean(trace))
        a = boomerang_diagnostics(trace;method=:batch,n_batches=13,center=c)
        integral(k) = first(QuadGK.quadgk(t->(point(t)-c).^k,0.,duration))/duration
        @test a.location.estimate ≈ mean(trace)
        @test a.location.variance ≈ var(trace)
        @test a.second_moment.estimate ≈ integral(2)
        @test a.second_moment.variance ≈ integral(4) - integral(2).^2
        @test a.energy.estimate[1] ≈ (dot(x-flow.μ,flow.Γ,x-flow.μ)+dot(v,flow.Γ,v))/2
        @test isnan(only(a.energy.ess))
        @test a.location.ess ≈ P.ess(trace;n_batches=13)
    end
    s1,s2,s4 = zeros(2),zeros(2),zeros(2)
    P._stream_add_interval_integrals!(s1,s2,s4,x,v,trues(2),duration,flow)
    @test s4 ≈ first(QuadGK.quadgk(t->point(t).^4,0.,duration))
    @test_throws ArgumentError boomerang_diagnostics(trace;n_batches=2)
    @test_throws DimensionMismatch boomerang_diagnostics(trace;center=zeros(3))
    @test_throws ArgumentError boomerang_diagnostics(trace;center=[NaN,0.])
    d = 3
    model = PDMPModel(d,FullGradient((g,x)->copyto!(g,x)),(out,x,v)->copyto!(out,v))
    initial = SkeletonPoint(zeros(d),ones(d))
    for counter in (P.StatisticCounter,P.DevelStatisticCounter)
        f = Boomerang(d,0.3)
        ch = pdmp_sample(initial,f,model,GridThinningStrategy(),0.,500.,80.;
            statistic_counter=counter,seed=217,n_chains=2,progress=false)
        summary = boomerang_diagnostics(ch;n_batches=15)
        @test all(isfinite,summary.spread.second_moment)
        for (i,(tr,stats)) in enumerate(ch)
            @test stats.main_refreshment_events+stats.warmup_refreshment_events == stats.refreshment_events
            @test stats.main_refreshment_events > stats.warmup_refreshment_events > 0
            @test stats.main_grid_bound_violations+stats.warmup_grid_bound_violations == stats.grid_bound_violations == 0
            @test summary.chains[i].refreshments_per_batch == stats.main_refreshment_events/15
            @test summary.chains[i].low_refresh == (stats.main_refreshment_events<150)
            @test summary.chains[i].location.estimate ≈ mean(tr)
            @test summary.chains[i].location.q10 > summary.chains[i].second_moment.q10
            @test isfinite(only(summary.chains[i].energy.ess))
        end
    end
end

@testset "Streaming and in-memory agreement" begin
    mktempdir() do directory
        f = Boomerang(2,1.0)
        model = PDMPModel(2,FullGradient((g,x)->copyto!(g,x)),(out,x,v)->copyto!(out,v))
        initial = SkeletonPoint([0.1,0.2],[0.2,0.3])
        function diagnostic(storage)
            trace, _ = only(pdmp_sample(initial,f,model,GridThinningStrategy(),0.,20.,2.;
                seed=65,progress=false,trace_storage=storage))
            boomerang_diagnostics(trace;n_batches=8)
        end
        a = diagnostic(nothing)
        b = diagnostic(StreamingTraceStorage(directory;buffer_events=4))
        @test a.second_moment.ess ≈ b.second_moment.ess
        @test a.energy.ess ≈ b.energy.ess
    end
end

@testset "Lugsail MCSE and resolution flags" begin
    P = PDMPSamplers
    z = randn(Xoshiro(21),600)
    z[2:end] .+= z[1:end-1]
    direct(w) = w * sum((mean(z[i:i+w-1])-mean(z))^2 for i in 1:601-w) /
        ((600-w)*(601-w))
    a = P._batch_diagnostic(reshape(z,1,:),[mean(abs2,z)],:lugsail,10)
    @test only(a.mcse)^2 ≈ 2direct(60)-direct(20)
    @test only(a.ess) ≈ var(z;corrected=false)/only(a.mcse)^2
    waves = repeat(vcat(ones(30),-ones(30)),10)
    invalid = P._batch_diagnostic(reshape(waves,1,:),[1.],:lugsail,10)
    @test isnan(only(invalid.mcse))
    @test isnan(only(invalid.ess))
    @test only(invalid.unresolved)
    slow = P._batch_diagnostic(reshape(collect(1.:10.),1,:),[38.5],:batch,10)
    @test only(slow.ess) ≈ 9
    @test only(slow.unresolved)
    @test P._weak_energy(17.,10,nothing)
    @test !P._weak_energy(18.,10,nothing)
    @test P._weak_energy(100.,10,3500)
    @test !P._weak_energy(175.,10,3500)
    f = Boomerang(1,0.1)
    traces = [P.PDMPTrace([0.,1.],reshape([x,x*cos(1.)],1,:),reshape([0.,-x*sin(1.)],1,:),f)
        for x in 1.:4.]
    allchains = boomerang_diagnostics(traces;center=zeros(1))
    @test ismissing(first(allchains.chains).low_refresh)
    @test first(allchains.chains).warnings == [:unresolved_energy]
    @test boomerang_diagnostics(first(traces);refreshments=99).warnings ==
        [:low_refresh,:unresolved_energy]
    @test boomerang_diagnostics(first(traces);refreshments=99).low_refresh
    @test !boomerang_diagnostics(first(traces);refreshments=100).low_refresh
    @test_throws ArgumentError boomerang_diagnostics(first(traces);refreshments=-1)
    @test first(allchains.chains).method == :lugsail
    @test all(c -> only(c.energy.unresolved),allchains.chains)
    @test isnothing(boomerang_diagnostics(traces[1:1]).replicate)
    @test_throws ArgumentError boomerang_diagnostics(first(traces);method=:unknown)
    for (r,vals) in ((allchains.replicate.location,collect(1.:4.) .* sin(1.)),
            (allchains.replicate.second_moment,collect(1.:4.).^2 .* (0.5+sin(2.)/4)))
        @test only(r.estimate) ≈ mean(vals)
        @test only(r.mcse) ≈ std(vals)/2
        @test only(r.lower) ≈ mean(vals)-3.182446305*std(vals)/2
        @test only(r.upper) ≈ mean(vals)+3.182446305*std(vals)/2
    end
end
