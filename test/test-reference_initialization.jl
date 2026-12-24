module TestReferenceInitialization
using PDMPSamplers, Random, LinearAlgebra, SparseArrays, Test, ADTypes, ForwardDiff
const P = PDMPSamplers

@testset "Initial position without curvature" begin
    calls = Ref(0)
    x = ones(4)
    Q = Diagonal([1.,2.,4.,8.])
    gradient(z) = (calls[]+=1; (-dot(z,Q,z)/2,-Q*z))
    fit = initial_position(x; logdensity_gradient=gradient,maxiter=1)
    @test fit.reason === :iteration_limit
    @test fit.iterations == 1 && fit.evaluations == calls[]
    @test fit.gradient_norm ≈ norm(Q*fit.position,Inf)
    @test fit.gradient_norm < 8
    @test x == ones(4)
    ad = initial_position(LogDensity(z -> -sum(abs2,z)/2), x, AutoForwardDiff())
    @test iszero(ad.position)
    @test isnothing(ad.reason)
    @test_throws ArgumentError initial_position(x;logdensity_gradient=gradient,maxiter=0)
    @test_throws ArgumentError initial_position(x;logdensity_gradient=z->(-Inf,fill(NaN,4)))
end

@testset "Targeted shared correction with arbitrary coordinate order" begin
    rng = Xoshiro(440)
    D = blockdiag([sparse([2.0 .2; .2 3.]) for _ in 1:8]...)
    B = .1randn(rng,16,3)
    p = randperm(rng,19)
    Q = sparse([D B; B' Diagonal([-.5,.05,2.])])[p,p]
    rows = findall(<=(16),p)
    opts = (;precision_floor=.25,regularization=:schur)
    for M in (Q,Matrix(Q))
        A = P._regularized_precision(M,.25,:schur)
        @test typeof(A) == typeof(M)
        @test A[rows,:] == M[rows,:]
        @test isposdef(Symmetric(Matrix(A)-.25I))
        @test rank(Matrix(A-M)) == count(<(.25),eigvals(Symmetric(Matrix(M)))) == 2
        @test P._regularized_precision(A,.25,:schur) === A
    end
    invalid = copy(Q)
    invalid[first(rows),first(rows)] = .1
    fallback = @test_logs (:warn,r"Shared-only") P._regularized_precision(invalid,.25,:schur)
    @test fallback == P._regularized_precision(invalid,.25)
    @test isposdef(Symmetric(fallback-.25I))
    block = AdaptiveBoomerang(19;scheme=:block)
    policy = CurvatureAdaptation(x -> -invalid;opts...)
    factors = @test_logs (:warn,r"Shared-only") P._curvature_factors(policy,zeros(19),block)
    @test first(factors).Q == fallback
    @test last(factors)*last(factors)' ≈ inv(Matrix(fallback))
    @test_throws ArgumentError CurvatureAdaptation(identity;regularization=:schur)
    @test_throws ArgumentError CurvatureAdaptation(identity;regularization=:other)
    calls = Ref(0)
    hvp!(y,x,v) = (calls[]+=1; mul!(y,Q,v,-1.,0.))
    gradient(x) = (-dot(x,Q,x)/2,-Q*x)
    ref = laplace_reference(zeros(19);logdensity_gradient=gradient, logdensity_hvp! = hvp!,
        hessian_pattern=Q,structure=:block,opts...)
    @test calls[] == 6
    @test ref.precision ≈ P._regularized_precision(Q,.25,:schur)
    @test_throws ArgumentError laplace_reference(zeros(19);logdensity_gradient=gradient,
        logdensity_hvp! = hvp!)
    for scheme in (:block,:fullrank)
        flow = AdaptiveBoomerang(19;scheme)
        policy = CurvatureAdaptation(hvp!; hessian_pattern=Q,opts...)
        @test P._copy_adapter(policy).regularization === :schur
        factors = P._curvature_factors(policy,zeros(19),flow)
        A = scheme === :block ? first(factors).Q : first(factors)
        @test A ≈ ref.precision
        @test Matrix(last(factors)*last(factors)') ≈ inv(Matrix(A))
    end
end
end
