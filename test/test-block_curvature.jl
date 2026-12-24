module TestBlockCurvature
using Test, LinearAlgebra, Random, SparseArrays, PDMPSamplers
const P = PDMPSamplers

function runflow(Q,scheme; floor=0.,seed=61)
    n = size(Q,1)
    model = PDMPModel(n,FullGradient((g,x)->copyto!(g,x)), (g,x,v)->copyto!(g,v))
    f = AdaptiveBoomerang(n;scheme,λref=.3)
    q = SkeletonPoint(zeros(n),randn(Xoshiro(78),n))
    a = CurvatureAdaptation(x -> -Q;precision_floor=floor)
    c = pdmp_sample(q,f,model,GridThinningStrategy(),0.,1.,2.;
                    adapter=a,progress=false,seed)
    @test only(c.stats).boomerang_updates == 1
    only(c.retained_initial_states).flow
end

@testset "Exact block curvature, arbitrary coordinate order" begin
    rng = Xoshiro(47)
    D = blockdiag([sparse([2.0 .2; .2 3.]) for _ in 1:10]...)
    B = .1randn(rng,20,3)
    M = [Matrix(D) B; B' Matrix(2.0I,3,3)]
    p = randperm(rng,23)
    Q = M[p,p]
    for A in (Q,sparse(Q))
        block = runflow(A,:block)
        dense = runflow(A,:fullrank)
        @test block.μ ≈ dense.μ
        @test block.Γ.Q == dense.Γ == Q
        @test length(block.Γ.groups)==10 && length(block.Γ.shared)==3
        @test block.ΣL*block.ΣL' ≈ inv(Q)
        x = randn(rng,23)
        @test P._covariance_mul!(similar(x),block,x,similar(x)) ≈ Q \ x
        @test P._reference_mul!(similar(x),block,x) ≈ Q*x
        @test P._reference_variances(block) ≈ diag(inv(Q))
    end
    @test_throws ArgumentError CurvatureAdaptation(identity;precision_floor=-1)
    @test_throws ArgumentError CurvatureAdaptation(identity;precision_floor=Inf)
end

@testset "Opt-in diagonal loading preserves exact zeros" begin
    for v in (-.5,.01,2.)
        Q = Matrix(2.0I,12,12)
        Q[12,12] = v
        Q[12,1:11] .= Q[1:11,12] .= .02
        b = runflow(sparse(Q),:block;floor=.25)
        f = runflow(Q,:fullrank;floor=.25)
        @test b.Γ.Q == f.Γ
        @test eigmin(Symmetric(Matrix(b.Γ.Q))) >= .25
        @test b.ΣL*b.ΣL' ≈ inv(Matrix(f.Γ))
        delta = f.Γ[1,1]-Q[1,1]
        @test f.Γ ≈ Q + delta*I
        @test (delta>0) == (v<.25)
    end
    @test runflow(Diagonal([2.,3.,5.]),:block).Γ.Q == Diagonal([2.,3.,5.])
    @test_logs (:warn,r"Unusable curvature") runflow(-Matrix(1.0I,4,4),:block)
end
end
