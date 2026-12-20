module TestLaplaceReference
using Test, LinearAlgebra, SparseArrays, PDMPSamplers
using ADTypes, ForwardDiff, SparseConnectivityTracer, SparseMatrixColorings

@testset "column scaling only affects the optimizer" begin
    Q = Diagonal([1.,100.,1e5])
    μ = [1.,-.1,2.]
    g(x) = (-dot(x-μ,Q,x-μ)/2,-Q*(x-μ))
    ref = laplace_reference(zeros(3);logdensity_gradient=g,
        logdensity_hessian=x->(g(x)...,-Q),mode_preconditioner=Q,strict=true)
    @test ref.center ≈ μ
    @test ref.precision ≈ Q
end

function gaussian(Q;kwargs...)
    grad(x) = (-dot(x,Q,x)/2,-Q*x)
    laplace_reference(zeros(size(Q,1));logdensity_gradient=grad,
        logdensity_hessian=x->(grad(x)...,-Q),kwargs...)
end

@testset "Inspect and reuse the fit" begin
    Q = [3. 1 1;1 4 2;1 2 3]
    @test gaussian(Q).structure == :dense
    r = gaussian(Q;structure=:diagonal)
    @test diag(r.precision) ≈ 1 ./ diag(inv(Q))
    @test diag(r.precision) != diag(Q)
    @test_throws ArgumentError gaussian(Q;structure=:block,strict=true)
    direct = gaussian(sparse(Q);structure=:diagonal,strict=true)
    @test isnothing(direct.fallback_reason)
    @test direct.precision ≈ r.precision
    f = AdaptiveBoomerang(direct)
    f.μ[1] = 9.
    f.Γ.diag[2] = 0.
    @test direct.center == zeros(3)
    @test direct.precision ≈ r.precision
    noisy = [3. 1e-13 1;1e-13 2 1;1 1 4]
    b = gaussian(noisy;strict=true)
    @test b.structure == :block
    @test b.dropped_entries == 2
    @test b.precision[1,2]==0
    @test_throws ArgumentError gaussian(noisy;rtol=0.,structure=:block,strict=true)
    first,second = AdaptiveBoomerang(b),AdaptiveBoomerang(b;prior_time=25)
    first.μ[1] = 2.
    first.Γ.groups[1][1] = 3
    @test b.center == second.μ == zeros(3)
    @test b.groups == second.Γ.groups == [[1],[2]]
    @test second.Γ.prior_time == 25
    @test Matrix(second.ΣL*second.ΣL') ≈ inv(Matrix(b.precision))
    @test_throws ArgumentError gaussian(noisy;structure=:unknown)
    @test_throws ArgumentError gaussian(noisy;rtol=-1.)
    @test_throws ArgumentError gaussian(noisy;tol=0.)
    @test_throws ArgumentError gaussian(noisy;maxiter=0)
end

@testset "Structural zeros and incomplete loading patterns" begin
    # Every person has a pair of correlated traits. The second trait
    # does not load on the second shared coordinate.
    Q = Matrix(4.0I,10,10)
    for i in 1:2:8
        Q[i,i+1] = Q[i+1,i] = .3
        Q[i,9] = Q[9,i] = Q[i+1,9] = Q[9,i+1] = .2
        Q[i,10] = Q[10,i] = .1
    end
    r = gaussian(Q;structure=:block,strict=true)
    @test r.groups == [[1,2],[3,4],[5,6],[7,8]]
    @test r.shared == [9,10]
    f = AdaptiveBoomerang(r)
    @test f.Γ.Q ≈ Q
    @test Matrix(f.ΣL*f.ΣL') ≈ inv(Q)
    ld = LogDensity(x -> -sum(abs2,x)/2-sum((x[i]*x[5])^2 for i in 1:4))
    dense = laplace_reference(ld,zeros(5),AutoForwardDiff())
    @test dense.structure == :diagonal
    backend = AutoSparse(AutoForwardDiff();sparsity_detector=TracerSparsityDetector(),
        coloring_algorithm=GreedyColoringAlgorithm())
    traced = laplace_reference(ld,zeros(5),backend;strict=true)
    @test traced.structure == :block
    @test traced.shared == [5]
    @test traced.precision ≈ dense.precision
    @test AdaptiveBoomerang(traced).Γ.Q ≈ I
end

@testset "Failure diagnostics" begin
    grad(x) = (-dot(x,x)/2,-x)
    start(;kw...) = laplace_reference(zeros(3);logdensity_gradient=grad,kw...)
    @test_throws ArgumentError start(strict=true)
    missing = @test_logs (:warn,r"No usable") start()
    @test missing.fallback_reason == :missing_hessian
    @test missing.structure == :identity
    @test missing.precision == I
    for (reason,H) in ((:not_positive_definite,ones(3,3)-2I),
                       (:asymmetric_hessian,[-1. 0 1;0 -1 0;0 0 -1]),
                       (:nonfinite_derivatives,fill(NaN,3,3)))
        r = @test_logs (:warn,r"No usable") start(logdensity_hessian=x->(grad(x)...,H))
        @test r.fallback_reason==reason
    end
    limited = @test_logs (:warn,r"No usable") laplace_reference([1.,2.,3.];
        logdensity_gradient=x->(-sum((1:3).*x.^2),-2 .* (1:3).*x),
        logdensity_hessian=x->(-sum((1:3).*x.^2),-2 .* (1:3).*x,-Diagonal([2.,4.,6.])),maxiter=1)
    @test limited.fallback_reason == :iteration_limit
    @test limited.iterations == 1
    @test AdaptiveBoomerang(limited).policy.strategy == :lowrank
    @test AdaptiveBoomerang(limited;adapt=:mean).policy.strategy == :mean
    @test AdaptiveBoomerang(limited;adapt=:fixed).policy.strategy == :fixed
    @test limited.precision == Diagonal([2.,4.,6.])
    @test !iszero(limited.center)
    @test norm(limited.center)<norm([1.,2.,3.])
    shifted = @test_logs (:warn,r"No usable") laplace_reference(zeros(3);
        logdensity_gradient=x->(-sum(abs2,x .- 9)/2,9 .- x),
        logdensity_hessian=x->(0.,9 .- x,ones(3,3)))
    @test shifted.structure===:identity
    @test shifted.center ≈ fill(9.,3)
    @test AdaptiveBoomerang(shifted).policy.strategy===:empirical
    @test_throws ArgumentError laplace_reference([1.,2.,3.];
        logdensity_gradient=x->(-sum((1:3).*x.^2),-2 .* (1:3).*x),
        logdensity_hessian=x->error("unexpected Hessian evaluation"),maxiter=1,strict=true)
    @test_throws ErrorException start(logdensity_hessian=x->error("model error"))
end
end
