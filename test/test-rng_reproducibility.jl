@isdefined(PDMPSamplers) || include(joinpath(@__DIR__, "testsetup.jl"))

@testset "RNG reproducibility" begin

    d = 3
    target = ZeroMeanIsoNormalTarget(Distributions.MvNormal(zeros(d), I(d)))
    grad = FullGradient(Base.Fix1(neg_gradient!, target))
    model = PDMPModel(d, grad)
    flow = BouncyParticle(I(d), zeros(d))
    alg = GridThinningStrategy()

    x0 = ones(d)
    θ0 = PDMPSamplers.initialize_velocity(Random.default_rng(), flow, d)
    ξ0 = SkeletonPoint(x0, θ0)
    T_run = 5_000.0

    @testset "Same seed produces identical traces" begin
        result1 = pdmp_sample(ξ0, flow, model, alg, 0.0, T_run; seed=42, progress=false)
        result2 = pdmp_sample(ξ0, flow, model, alg, 0.0, T_run; seed=42, progress=false)

        trace1 = result1.traces[1]
        trace2 = result2.traces[1]

        @test trace1.times == trace2.times
        @test Matrix(trace1.positions) == Matrix(trace2.positions)
        @test Matrix(trace1.velocities) == Matrix(trace2.velocities)
    end

    @testset "Different seeds produce different traces" begin
        result1 = pdmp_sample(ξ0, flow, model, alg, 0.0, T_run; seed=42, progress=false)
        result2 = pdmp_sample(ξ0, flow, model, alg, 0.0, T_run; seed=99, progress=false)

        trace1 = result1.traces[1]
        trace2 = result2.traces[1]

        @test trace1.times != trace2.times
    end

    @testset "Multi-chain produces distinct traces" begin
        n_chains = 4
        result = pdmp_sample(ξ0, flow, model, alg, 0.0, T_run; seed=123, n_chains, progress=false)

        @test length(result.traces) == n_chains

        for i in 1:n_chains, j in (i+1):n_chains
            @test result.traces[i].times != result.traces[j].times
        end
    end

    @testset "Multi-chain with seed is deterministic" begin
        n_chains = 3
        result1 = pdmp_sample(ξ0, flow, model, alg, 0.0, T_run; seed=456, n_chains, progress=false)
        result2 = pdmp_sample(ξ0, flow, model, alg, 0.0, T_run; seed=456, n_chains, progress=false)

        for i in 1:n_chains
            @test result1.traces[i].times == result2.traces[i].times
            @test Matrix(result1.traces[i].positions) == Matrix(result2.traces[i].positions)
            @test Matrix(result1.traces[i].velocities) == Matrix(result2.traces[i].velocities)
        end
    end

    @testset "RNG seed source is reproducible" begin
        rng = Random.Xoshiro(2024)
        result1 = pdmp_sample(ξ0, flow, model, alg, 0.0, T_run; seed=rng, n_chains=2, progress=false)
        result2 = pdmp_sample(ξ0, flow, model, alg, 0.0, T_run; seed=rng, n_chains=2, progress=false)

        @test result1.traces[1].times == result2.traces[1].times
        @test result1.traces[2].times == result2.traces[2].times
    end

    @testset "Vector integer seeds are deterministic" begin
        seeds = [11, 22]
        result1 = pdmp_sample(ξ0, flow, model, alg, 0.0, T_run; seed=seeds, n_chains=2, progress=false)
        result2 = pdmp_sample(ξ0, flow, model, alg, 0.0, T_run; seed=seeds, n_chains=2, progress=false)

        @test result1.traces[1].times == result2.traces[1].times
        @test result1.traces[2].times == result2.traces[2].times
    end

    @testset "Model-first sampling" begin
        t0, T, t_warmup = 1.5, 10.0, 3.0
        options = (; seed=42, progress=false)
        cases = (
            (d, (;)),
            (x0, (; x0)),
            (ξ0, (; x0, theta0=θ0)),
            (SkeletonPoint(randn(PDMPSamplers.make_initial_rng(42, 1), d), θ0), (; theta0=θ0)),
        )
        for (start, initial) in cases
            positional = pdmp_sample(start, flow, model, alg, t0, T, t_warmup; options...)
            model_first = pdmp_sample(model, flow, alg; t0, T, t_warmup, initial..., options...)
            @test positional.traces[1].times == model_first.traces[1].times
            @test positional.traces[1].positions == model_first.traces[1].positions
            @test positional.traces[1].velocities == model_first.traces[1].velocities
        end

        seeds = [11, 22]
        positional = pdmp_sample(d, flow, model, alg, t0, T, t_warmup; seed=seeds, n_chains=2, progress=false)
        model_first = pdmp_sample(model, flow, alg; t0, T, t_warmup, seed=seeds, n_chains=2, progress=false)
        @test length(model_first) == 2
        for i in 1:2
            @test positional.traces[i].times == model_first.traces[i].times
            @test positional.traces[i].positions == model_first.traces[i].positions
            @test positional.traces[i].velocities == model_first.traces[i].velocities
        end

        @test_throws DimensionMismatch pdmp_sample(model, flow, alg; x0=zeros(d+1), T)
        @test_throws DimensionMismatch pdmp_sample(model, flow, alg; theta0=zeros(d+1), T)
        @test_throws ArgumentError pdmp_sample(model, flow, alg; seed=seeds, n_chains=1, T)
    end
end
