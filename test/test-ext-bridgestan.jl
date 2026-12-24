using Test
using PDMPSamplers
using Random
using LinearAlgebra
using Statistics
using SparseArrays
import JSON

const _skip_bridgestan_extension_test = Sys.isapple() && Sys.ARCH == :aarch64 && get(ENV, "CI", "") == "true"

if _skip_bridgestan_extension_test
    @testset "BridgeStan Extension" begin
        @test true
    end
else
    @eval using BridgeStan

    @testset "BridgeStan Extension" begin

        # Set up test problem - multivariate Gaussian
        d = 3
        μ = zeros(d)
        Σ = Matrix(1.0I(d))

        # Create temporary directory for Stan files
        model_dir = mktempdir()

        try
            # Copy or create Stan model
            stan_code = """
            data {
                int<lower=1> N;
                vector[N] mu;
                matrix[N, N] sigma;
            }
            parameters {
                vector[N] x;
            }
            model {
                x ~ multi_normal(mu, sigma);
            }
            """

            stan_file = joinpath(model_dir, "mvnormal.stan")
            data_file = joinpath(model_dir, "mvnormal_data.json")

            write(stan_file, stan_code)

            # Create Stan data
            data_dict = Dict(
                "N" => d,
                "mu" => μ,
                "sigma" => collect(eachrow(Σ))
            )

            JSON.json(data_file, data_dict)

            model = PDMPModel(stan_file, data_file)
            @test model.hvp === nothing

            @testset "Structured Stan data" begin
                file = joinpath(model_dir, "structured_data.stan")
                write(file, """
                data {
                    matrix[2, 3] X;
                    array[2, 3, 4] real A;
                    array[1] int flags;
                }
                parameters { real x; }
                model { x ~ normal(X[2, 1] + A[1, 2, 3] + flags[1], 1); }
                """)
                X = [1.0 2.0 3.0; 4.0 5.0 6.0]
                A = reshape(collect(1.0:24.0), 2, 3, 4)
                data = (X=X, A=A, flags=[true])
                expected = 0.5 - (X[2, 1] + A[1, 2, 3] + 1)
                for input in (data, Dict("X" => X, "A" => A, "flags" => [true]))
                    structured = PDMPModel(file, input; hvp=true, warn=false)
                    @test structured.d == 1
                    out = zeros(1)
                    PDMPSamplers.compute_gradient!(structured.grad, [0.5], out)
                    @test out[1] ≈ expected
                    @test structured.hvp([0.5], [2.0]) ≈ [2.0]
                end
            end

            alg = GridThinningStrategy()

            flow = ZigZag(d)
            x0 = randn(d)
            θ0 = PDMPSamplers.initialize_velocity(Random.default_rng(), flow, d)
            ξ0 = SkeletonPoint(x0, θ0)

            T = 1000.0

            # Run sampler
            trace, stats = only(pdmp_sample(ξ0, flow, model, alg, 0.0, T, progress=false))

            # Basic checks
            @test length(trace) > 10
            @test stats.∇f_calls > 0
            @test stats.reflections_accepted > 0
            @test stats.reflections_accepted / stats.reflections_events > 0.1

            # Check that samples are approximately correct
            sample_mean = mean(trace)
            sample_cov = cov(trace)

            # Very loose checks (just that it's working)
            @test norm(sample_mean - μ) < 0.5  # Within 0.5 of true mean
            @test norm(sample_cov - Σ) < 0.75   # Within 0.75 of true cov

            # the same tests but with HVP disabled (should still work, just less efficiently)
            model = PDMPModel(stan_file, data_file; hvp=false)

            flow = ZigZag(d)
            x0 = randn(d)
            θ0 = PDMPSamplers.initialize_velocity(Random.default_rng(), flow, d)
            ξ0 = SkeletonPoint(x0, θ0)

            T = 500.0

            # Run sampler
            trace, stats = only(pdmp_sample(ξ0, flow, model, alg, 0.0, T, progress=false))

            # Basic checks
            @test length(trace) > 10
            @test stats.∇f_calls > 0
            @test stats.reflections_accepted > 0
            @test stats.reflections_accepted / stats.reflections_events > 0.1

            # Check that samples are approximately correct
            sample_mean = mean(trace)
            sample_cov = cov(trace)

            # Very loose checks (just that it's working)
            @test norm(sample_mean - μ) < 0.5  # Within 0.5 of true mean
            @test norm(sample_cov - Σ) < 0.75   # Within 0.75 of true cov

            # ── Unit tests for FastBridgeStanModel internals ──────────────────────────

            # N(0, I_d): ∇ log p(x) = -x
            x_test = [1.0, -2.0, 0.5]
            v_test = [3.0, -1.0, 2.0]

            @testset "fast_log_density_gradient!" begin
                sm_unit = BridgeStan.StanModel(stan_file, data_file)
                ref = laplace_reference(sm_unit;strict=true)
                @test ref.structure == :diagonal
                @test ref.center ≈ μ
                @test ref.precision ≈ I
                @test AdaptiveBoomerang(sm_unit).Γ ≈ ref.precision
                @testset "BridgeStan structured curvature" begin
                    graph = spdiagm(ones(d))
                    for method in (:bridgestan, :finite_difference)
                        opts = (; hessian_pattern=graph, hvp=method)
                        a = CurvatureAdaptation(sm_unit; opts...)
                        b = PDMPSamplers._copy_adapter(a)
                        @test a.hessian.sm.stanmodel != b.hessian.sm.stanmodel
                        @test isapprox(b.hessian(x_test), -graph; atol=1e-6)
                        fit = laplace_reference(sm_unit; opts..., strict=true)
                        @test fit.structure == :diagonal
                        @test fit.precision ≈ ref.precision
                        @test AdaptiveBoomerang(sm_unit; opts...).Γ ≈ ref.precision
                    end
                    @test_throws ArgumentError CurvatureAdaptation(sm_unit; hvp=:finite_difference)
                    @test_throws ArgumentError CurvatureAdaptation(sm_unit; hessian_pattern=graph, hvp=:unknown)
                    @test_throws DimensionMismatch CurvatureAdaptation(sm_unit; hessian_pattern=spzeros(d+1,d+1))
                end
                model_unit = PDMPModel(sm_unit; hvp=false)
                out = zeros(d)
                PDMPSamplers.compute_gradient!(model_unit.grad, x_test, out)
                @test norm(out - x_test) < 1e-8

                model_copy = copy(model_unit)
                @test model_copy.grad.f.model.stanmodel != model_unit.grad.f.model.stanmodel
                out_copy = zeros(d)
                PDMPSamplers.compute_gradient!(model_copy.grad, x_test, out_copy)
                @test out_copy ≈ out
            end

            @testset "potential-only capability" begin
                sm_potential = BridgeStan.StanModel(stan_file, data_file)
                model_potential = PDMPModel(sm_potential; hvp=false)
                out = zeros(d)
                PDMPSamplers.compute_gradient!(model_potential.grad, x_test, out)
                gradient_potential = PDMPSamplers._last_gradient_potential(model_potential)
                gradient_snapshot = copy(out)

                @test PDMPSamplers._potential_available(model_potential)
                @test PDMPSamplers._potential(model_potential, x_test) ≈ gradient_potential
                @test out == gradient_snapshot

                model_copy = copy(model_potential)
                @test model_copy.grad.f.model.stanmodel != model_potential.grad.f.model.stanmodel
                @test PDMPSamplers._potential(model_copy, x_test) ≈ gradient_potential

                stats = PDMPSamplers.StatisticCounter()
                counted_model = PDMPSamplers.with_stats(model_potential, stats)
                @test PDMPSamplers._last_gradient_potential(counted_model) ≈ gradient_potential
                @test PDMPSamplers._potential(counted_model, x_test) ≈ gradient_potential
                @test stats.potential_calls == 1
                @test stats.∇f_calls == 0
                @test PDMPSamplers._get_counter_grid_endpoint_gradient_calls(stats) == 0
                @test stats.fd_curvature_gradient_calls == 0
                @test PDMPSamplers._get_counter_grid_acceptance_gradient_calls(stats) == 0

                unavailable = PDMPModel(d, FullGradient((out, x) -> copyto!(out, x)))
                @test !PDMPSamplers._potential_available(unavailable)
                @test_throws ArgumentError PDMPSamplers._potential(unavailable, x_test)
                @test_throws PDMPSamplers._SupportBoundaryProbeError PDMPSamplers._potential(model_potential, fill(NaN, d))
                err = try
                    PDMPSamplers._potential(model_potential, fill(NaN, d))
                    nothing
                catch err
                    err
                end
                msg = sprint(showerror, err)
                @test occursin("BridgeStan log_density failed", msg)
                @test occursin("code -1", msg)
            end

            @testset "fast_log_density_hvp!" begin
                sm_unit_hvp = BridgeStan.StanModel(stan_file, data_file)
                model_unit_hvp = PDMPModel(sm_unit_hvp; hvp=true)
                result = model_unit_hvp.hvp(x_test, v_test)
                @test norm(result - v_test) < 1e-8

                model_copy_hvp = copy(model_unit_hvp)
                @test model_copy_hvp.grad.f.model.stanmodel != model_unit_hvp.grad.f.model.stanmodel
                @test model_copy_hvp.hvp.model.stanmodel != model_unit_hvp.hvp.model.stanmodel
                @test model_copy_hvp.hvp(x_test, v_test) ≈ result
            end

            @testset "PDMPModel(sm; hvp=true)" begin
                sm_hvp = BridgeStan.StanModel(stan_file, data_file)
                model_hvp = PDMPModel(sm_hvp; hvp=true)
                flow_hvp = ZigZag(d)
                x0_hvp = randn(d)
                θ0_hvp = PDMPSamplers.initialize_velocity(Random.default_rng(), flow_hvp, d)
                ξ0_hvp = SkeletonPoint(x0_hvp, θ0_hvp)
                trace_hvp, stats_hvp = only(pdmp_sample(ξ0_hvp, flow_hvp, model_hvp, alg, 0.0, 1000.0; progress=false))
                @test length(trace_hvp) > 10
                @test stats_hvp.∇f_calls > 0
                @test stats_hvp.reflections_accepted > 0
                sample_mean_hvp = mean(trace_hvp)
                sample_cov_hvp = cov(trace_hvp)
                @test norm(sample_mean_hvp - μ) < 0.5
                @test norm(sample_cov_hvp - Σ) < 0.75
            end

            @testset "Constrained parameters are sampled unconstrained" begin
                # λ ~ gamma(2, 1), y ~ poisson(λ): λ | y ~ gamma(2 + Σy, 1 + n).
                # On η = log λ: -log p(η) = -(2 + Σy) η + (1 + n) exp(η) + const.
                y_counts = [3, 1, 4, 1, 5, 2]
                a_post = 2 + sum(y_counts)
                b_post = 1 + length(y_counts)
                pg_stan_file = joinpath(model_dir, "poisson_gamma.stan")
                pg_data_file = joinpath(model_dir, "poisson_gamma.json")
                write(pg_stan_file, """
                data {
                    int<lower=0> N;
                    array[N] int<lower=0> y;
                }
                parameters {
                    real<lower=0> lambda;
                }
                model {
                    lambda ~ gamma(2, 1);
                    y ~ poisson(lambda);
                }
                """)
                JSON.json(pg_data_file, Dict("N" => length(y_counts), "y" => y_counts))
                pg_model = PDMPModel(pg_stan_file, pg_data_file)
                @test pg_model.d == 1

                g = zeros(1)
                PDMPSamplers.compute_gradient!(pg_model.grad, [-3.0], g)
                @test g[1] ≈ -a_post + b_post * exp(-3.0)

                chains = pdmp_sample([0.0], ZigZag(1), pg_model, GridThinningStrategy(), 0.0, 20_000.0;
                    seed=1, progress=false)
                λ_draws = exp.(Matrix(PDMPDiscretize(chains, 0.5)))
                @test mean(λ_draws) ≈ a_post / b_post rtol=0.05
                @test std(λ_draws) ≈ sqrt(a_post) / b_post rtol=0.1
            end

            @testset "brms diamonds support-boundary regression" begin
                fixture_dir = joinpath(@__DIR__, "fixtures")
                brms_stan_file = joinpath(fixture_dir, "brms_diamonds_gaussian.stan")
                brms_data_file = joinpath(fixture_dir, "diamonds.json")
                brms_model = PDMPModel(brms_stan_file, brms_data_file; hvp=false)

                @test brms_model.d == 26

                x_start = zeros(brms_model.d)
                gradient_at_start = similar(x_start)
                PDMPSamplers.compute_gradient!(brms_model.grad, x_start, gradient_at_start)
                @test all(isfinite, gradient_at_start)

                velocity = zeros(brms_model.d)
                velocity[end] = -1.0
                ctx = PDMPSamplers.BoundaryContext(
                    x_start, velocity, 0.0, 1000.0,
                    ErrorException("directed sigma underflow"), BouncyParticle, GridThinningStrategy,
                )
                opts = SupportBoundaryOptions(; mode=:line_search, max_bisection_steps=80, time_atol=1e-8)
                loc = PDMPSamplers.localize_support_boundary!(brms_model, ctx, opts)

                @test loc.estimated_boundary_time > 0.0
                @test loc.safe_time < loc.estimated_boundary_time

                gradient_at_safe = similar(x_start)
                PDMPSamplers.compute_gradient!(brms_model.grad, x_start .+ loc.safe_time .* velocity, gradient_at_safe)
                @test all(isfinite, gradient_at_safe)
            end

        finally
            rm(model_dir, recursive=true, force=true)
        end
    end
end
