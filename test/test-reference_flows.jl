module TestReferenceFlows
using Test, SparseArrays
include(joinpath(@__DIR__,"helper-boomerang-audit.jl"))
function fit(Q;structure=:auto)
    grad(x) = (-dot(x,Q,x)/2,-Q*x)
    laplace_reference(zeros(size(Q,1));logdensity_gradient=grad,
        logdensity_hessian=x->(grad(x)...,-Q),structure,strict=true)
end
@testset "Factor selection and policy" begin
    Q = spdiagm(0=>fill(2.,100),-1=>fill(.2,99),1=>fill(.2,99))
    r = fit(Q)
    @test r.structure === :sparse
    noisy = Matrix(Q)
    noisy[1,end] = noisy[end,1] = 1e-14
    filtered = fit(noisy)
    @test filtered.structure === :sparse
    @test filtered.dropped_entries == 2
    @test filtered.precision == Q
    @test fit(noisy;structure=:sparse).precision == noisy
    @test fit(Matrix(2.0I,100,100) .+ .2).structure === :dense
    @test fit(Diagonal(ones(50))).structure === :diagonal
    @test AdaptiveBoomerang(r).policy.strategy === :mean
    @test AdaptiveBoomerang(r).λref == .3
    @test AdaptiveBoomerang(4).λref == .1
    @test AdaptiveBoomerang(r;adapt=false).policy.strategy === :fixed
    @test AdaptiveBoomerang(r;adapt_mean=false).policy.strategy === :fixed
    cfg = ReferenceAdaptation(r;covariance=:lowrank,adapt_mean=false)
    @test AdaptiveBoomerang(r;adapt=cfg).policy === cfg
    @test_throws ArgumentError AdaptiveBoomerang(r;adapt=cfg,adapt_mean=true)
    @test_throws ArgumentError AdaptiveBoomerang(r;adapt=:fixed,adapt_mean=true)
    @test_throws ArgumentError AdaptiveBoomerang(r;adapt=:mean,adapt_mean=false)
    @test_throws ArgumentError AdaptiveBoomerang(r;adapt=false,covariance=:lowrank)
    @test_throws ArgumentError AdaptiveBoomerang(r;adapt=false,adapt_refresh=true)
    @test_throws ArgumentError ReferenceAdaptation(:fixed,true,false,1,0,.8,1.5,0.,1.)
    @test P._sparse_variances_by_solve(AdaptiveBoomerang(r)) ≈ diag(inv(Matrix(Q)))
    @test_throws ArgumentError AdaptiveBoomerang(r;covariance=:bad)
    @test_logs (:warn,r"Empirical covariance") AdaptiveBoomerang(fit(Q;structure=:dense);covariance=:empirical)
    @test P._reference_variances(AdaptiveBoomerang(r)) ≈ diag(inv(Matrix(Q)))
    @test_throws ArgumentError AdaptiveBoomerang(r;adapt=:empirical)
    @test_throws ArgumentError AdaptiveBoomerang(r;adapt=:bad)
    @test_throws ArgumentError AdaptiveBoomerang(r;rank=101)
    @test_throws ArgumentError AdaptiveBoomerang(r;rank=1,contractions=2)
    @test_throws ArgumentError AdaptiveBoomerang(r;variance_bounds=(0.,2.))
    @test_throws ArgumentError AdaptiveBoomerang(r;shrinkage=-.1)
    f = AdaptiveBoomerang(r)
    @test_throws DimensionMismatch P.initialize_velocity(Xoshiro(2),f,99)
    @test f.Γ.p != 1:100
    @test Q[f.Γ.p,f.Γ.p] ≈ f.Γ.L*f.Γ.L'
    @test copy(f).Γ.work !== f.Γ.work
    @test f.Γ.Q !== r.precision
end
@testset "Signed relative covariance against dense oracle" begin
    rng = Xoshiro(2)
    n = 12
    Q = fixture(:block,n,0.).Γ.Q
    for structure in (:dense,:block,:diagonal,:sparse)
        ref = fit(Q;structure)
        base = Matrix(ref.precision)
        L = cholesky(Symmetric(base)).L
        U = Matrix(qr(randn(rng,n,n)).Q)
        values = [0.1;fill(1.,n-2);4.]
        C = L' \ (U*Diagonal(values)*U') / L
        vals = [0.8;fill(1.,n-2);1.5]
        Σ = L' \ (U*Diagonal(vals)*U') / L
        f = AdaptiveBoomerang(ref;adapt=:lowrank,rank=2,contractions=1,variance_bounds=(.8,1.5),ρ=.4)
        P._fit_relative!(f,C,100.)
        @test f.Γ.dc ≈ [-.2,.5]
        @test P._reference_variances(f) ≈ diag(Σ)
        @test collect(P._metric_scale_extrema(f)) ≈ collect(extrema(1 ./ sqrt.(diag(Σ))))
        @test copy(f).Γ.buf !== f.Γ.buf
        @test f.Γ.W'*f.Γ.V ≈ I
        x,g,v = (randn(rng,n) for i in 1:3)
        z,t = zeros(n),zeros(n)
        @test P._covariance_mul!(z,f,g,t) ≈ Σ*g
        @test P._reference_mul!(z,f,g) ≈ Σ\g
        @test dot(x,f.Γ,g) ≈ dot(x,Σ\g)
        @test mul!(copy(x),f.Γ,g,2.,-.3) ≈ 2*(Σ\g)-.3x
        ξ = SkeletonPoint(x,copy(v))
        P.reflect!(ξ,g,f,(z=z,tmp=t))
        @test dot(ξ.θ,g) ≈ -dot(v,g)
        @test dot(ξ.θ,f.Γ,ξ.θ) ≈ dot(v,f.Γ,v)
        draw = P.initialize_velocity(Xoshiro(1),f,n)
        @test P.refresh_velocity!(Xoshiro(1),copy(v),f) ≈ .4v+sqrt(.84)*draw
        samples = [P.initialize_velocity(rng,f,n) for i in 1:30000]
        @test isapprox(cov(reduce(hcat,samples);dims=2),Σ;rtol=.04)
        for flow in (f,AdaptiveBoomerang(ref;ρ=.4))
            report = audit(flow)
            for op in (:move,:refresh,:reflect,:correction,:moments,:sample256)
                @test first(report[op]) == 0
            end
        end
        shrink = AdaptiveBoomerang(ref;adapt=:lowrank,rank=1,shrinkage=.9)
        P._fit_relative!(shrink,C,10.)
        @test shrink.Γ.dc ≈ [.15]
    end
end
@testset "Warmup boundary and independent center" begin
    Q = fixture(:block,6,0.).Γ.Q
    model = PDMPModel(6,FullGradient((g,x)->copyto!(g,x)),(g,x,v)->copyto!(g,v))
    for structure in (:dense,:sparse,:block,:diagonal)
        r = fit(Q;structure)
        for adapt in (:none,:lowrank,:empirical), center in (false,true)
            adapt===:empirical && structure===:sparse && continue
            f = AdaptiveBoomerang(r;covariance=adapt,adapt_mean=center)
            tr,st = only(pdmp_sample(ones(6),f,model,GridThinningStrategy(),0.,20.,30.;seed=17,progress=false))
            @test iszero(f.μ) == !center
            @test tr.flow.μ == f.μ
            @test all(isfinite,mean(tr))
            if adapt===:empirical
                @test st.boomerang_updates>0
            else
                @test st.boomerang_updates == Int(center || adapt===:lowrank)
            end
        end
    end
    # With no events the entire first interval still contributes.
    r = fit(Diagonal(ones(2)))
    f = AdaptiveBoomerang(r;λref=0.,prior_time=1.)
    m = PDMPModel(2,FullGradient((g,x)->copyto!(g,x)),(g,x,v)->copyto!(g,v))
    ξ = SkeletonPoint(ones(2),zeros(2))
    only(pdmp_sample(ξ,f,m,GridThinningStrategy(),0.,1.,.5;seed=1,progress=false))
    @test f.μ ≈ fill(sin(.5)/1.5,2)
end

@testset "First interval, zero warmup and independent copies" begin
    rng = Xoshiro(31)
    r = fit(fixture(:block,8,0.).Γ.Q;structure=:block)
    f = AdaptiveBoomerang(r;adapt=:empirical)
    ad = P.default_dynamics_adapter(f,10.,0.,100.)
    state = P.PDMPState(2.,SkeletonPoint(ones(8),zeros(8)))
    P._start_reference!(ad,state,f)
    P.move_forward_time!(state,.5,f)
    P.adapt!(rng,ad,state,f,nothing,nothing)
    @test ad.stats.total_time == .5
    @test ad.workspace.first ≈ fill(sin(.5),8)
    @test_throws ArgumentError P.default_dynamics_adapter(AdaptiveBoomerang(r),1.,0.,10.;can_stick=trues(8))
    f = AdaptiveBoomerang(r;adapt=:lowrank,rank=3,contractions=1)
    m = PDMPModel(8,FullGradient((g,x)->copyto!(g,x)),(g,x,v)->copyto!(g,v))
    tr,st = only(pdmp_sample(ones(8),f,m,GridThinningStrategy(),0.,1.,0.;seed=5,progress=false))
    @test st.boomerang_updates==0
    @test iszero(tr.flow.Γ.dc)
    @test tr.flow.μ==r.center
    copy_f = copy(f)
    @test copy_f.Γ.base.Γ.Q !== f.Γ.base.Γ.Q
    @test copy_f.Γ.base.refresh_buffer !== f.Γ.base.refresh_buffer
    @test copy_f.Γ.tmp !== f.Γ.tmp
end

@testset "Recovery from a narrow, shifted Gaussian reference" begin
    n = 12
    Q = Matrix(fixture(:block,n,0.).Γ.Q)
    μ = randn(Xoshiro(33),n) ./ 5
    v = diag(inv(Q))
    offset = Q*μ
    model = PDMPModel(n,FullGradient((g,x)->begin
        mul!(g,Q,x)
        g .-= offset
    end),(g,x,u)->mul!(g,Q,u))
    for (structure,covariance) in ((:sparse,:none),(:block,:none),(:sparse,:lowrank))
        ref = fit(1.6Q;structure)
        flow = AdaptiveBoomerang(ref;covariance,adapt_mean=false,rank=4,λref=1.)
        tr,st = only(pdmp_sample(zeros(n),flow,copy(model),GridThinningStrategy(),
            0.,5000.,200.;seed=35,progress=false))
        @test maximum(abs,(mean(tr)-μ)./sqrt.(v)) < .14
        @test maximum(abs,var(tr)./v .- 1) < .22
        @test abs(median(var(tr)./v)-1) < .09
    end
end
end
