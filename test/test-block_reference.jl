using PDMPSamplers, LinearAlgebra, Random, Test, SparseArrays

@testset "Block Boomerang" begin
    P = PDMPSamplers
    rng = MersenneTwister(27)
    for d in (1,3)
        n = 6d+2
        Q = Matrix(4.0I,n,n)
        for i in 1:6
            g = (i-1)*d+1:i*d
            Q[g,g] .+= 0.1
        end
        Q[end-1:end,1:end-2] .= 0.1randn(rng,2,n-2)
        Q[1:end-2,end-1:end] .= Q[end-1:end,1:end-2]'
        p = randperm(rng,n)
        Q = Q[p,p]
        m = randn(rng,n)
        f = P._block_boomerang(Q,m; prior_time=3.0)
        @test length(f.Γ.groups)==6
        @test f.Γ.Q ≈ Q
        @test f.ΣL*f.ΣL' ≈ inv(Q)
        @test copy(f).Γ.Q !== f.Γ.Q
        @test_throws ArgumentError P.default_dynamics_adapter(f,1.,0.;can_stick=trues(n))
        ad = P.default_dynamics_adapter(f,1.,0.)
        @test isempty(ad.stats.sum_xy_dt)
        @test nnz(ad.workspace.second)==6d^2+2n
        x = randn(rng,n)
        v = randn(rng,n)
        state = P.PDMPState(0.,P.SkeletonPoint(x,v))
        dense = P.WelfordBoomerangStats(n;fullrank=true)
        for t in (0.,0.4,1.3,1.9,5.1)
            P.move_forward_time!(state,t-state.t[],f)
            P.welford_update!(dense,x,v,t,f)
            P.adapt!(rng,ad,state,f,nothing,nothing)
            P.welford_update!(dense,x,v,t,f)
        end
        @test ad.no_updates_done > 0
        T = dense.total_time
        center = (3m+dense.sum_x_dt)/(3+T)
        C = (3(inv(Q)+m*m')+dense.sum_xy_dt)/(3+T)-center*center'
        @test f.μ ≈ center
        Σ = Matrix(f.ΣL*f.ΣL')
        @test Matrix(f.Γ.Q)*Σ ≈ I
        s = f.Γ.shared
        @test Σ[:,s] ≈ C[:,s]
        for g in f.Γ.groups
            @test Σ[g,g] ≈ C[g,g]
            @test iszero(f.Γ.Q[g,setdiff(1:n,g,s)])
        end
        before = copy(f)
        P.move_forward_time!(state,10.,f)
        P.adapt!(rng,ad,state,f,nothing,nothing;phase=:main)
        @test f.Γ.Q==before.Γ.Q && f.μ==before.μ
        g = randn(rng,n)
        expected = v-2dot(v,g)/(g'*Σ*g)*(Σ*g)
        P.reflect!(state.ξ,g,f,(z=zeros(n),tmp=zeros(n)))
        @test v ≈ expected
    end
    Q = [2. 0 1;0 2 1;1 1 4]
    f = P._block_boomerang(Q,zeros(3))
    model = P.PDMPModel(3,P.FullGradient((out,x)->copyto!(out,x)),(out,x,v)->copyto!(out,v))
    initial = P.SkeletonPoint(randn(rng,3),randn(rng,3))
    result = P.pdmp_sample(initial,f,model,P.GridThinningStrategy(),0.,20.,10.;seed=27,progress=false)
    @test length(result)==1
    @test !iszero(f.μ)
end

@testset "Laplace start" begin
    P = PDMPSamplers
    Q = [3. 0 1;0 2 1;1 1 4]
    μ = [0.2,0.3,-1.0]
    grad(x) = (-dot(x-μ,Q,x-μ)/2,-Q*(x-μ))
    hess(x) = (grad(x)...,-Q)
    fit = P.AdaptiveBoomerang(zeros(3);logdensity_gradient=grad,logdensity_hessian=hess,tol=1e-9)
    @test fit.μ ≈ μ
    @test fit.Γ.Q ≈ Q
    fallback = @test_logs (:warn,r"No usable Laplace") P.AdaptiveBoomerang(
        zeros(3);logdensity_gradient=grad,logdensity_hessian=hess,maxiter=1)
    @test fallback.policy.strategy == :lowrank
    @test fallback.policy.contractions == 0
    @test fallback.Γ.base.Γ.Q ≈ Q
    saddle = @test_logs (:warn,r"No usable Laplace") laplace_reference(zeros(3);
        logdensity_gradient=x->(0.,x),logdensity_hessian=x->(0.,x,Q))
    @test saddle.fallback_reason == :not_positive_definite
    diagonal = P.AdaptiveBoomerang(zeros(3);logdensity_gradient=x->(-dot(x,x),-2x),
        logdensity_hessian=x->(-dot(x,x),-2x,-sparse(2.0I,3,3)))
    @test diagonal.Γ == 2I
end

@testset "Laplace input and fallback checks" begin
    grad(x) = (-dot(x,x)/2,-x)
    bad(x) = throw(DomainError(x))
    @test_throws ArgumentError AdaptiveBoomerang(zeros(3);logdensity_gradient=grad,ρ=1.2)
    @test_throws ArgumentError AdaptiveBoomerang(zeros(3);logdensity_gradient=grad,prior_time=0.)
    @test_throws DimensionMismatch AdaptiveBoomerang(zeros(3);logdensity_gradient=grad,
        logdensity_hessian=x->(0.,x,ones(2,2)))
    start = @test_logs (:warn,r"No usable Laplace") AdaptiveBoomerang(
        zeros(3);logdensity_gradient=grad,logdensity_hessian=bad)
    @test start.Γ == I
end
