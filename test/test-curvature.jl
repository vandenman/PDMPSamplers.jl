module TestCurvature
using Test, LinearAlgebra, Random, PDMPSamplers
using ADTypes, ForwardDiff
const P = PDMPSamplers
const Q = [2.0 0.25; 0.25 1.5]
function model(counter)
    function gradient!(g,x)
        counter[] += 1
        mul!(g,Q,x)
    end
    PDMPModel(2,FullGradient(gradient!),(g,x,v)->mul!(g,Q,v))
end
identity_flow() = AdaptiveBoomerang(2;scheme=:fullrank,λref=.3)
function sample(a; warm=2., flow=identity_flow(), target=model(Ref(0)), kwargs...)
    q = SkeletonPoint([.2,.3],[.6,-.4])
    pdmp_sample(q,flow,target,GridThinningStrategy(),0.,3.,warm;
        adapter=a,progress=false,seed=188,kwargs...)
end

@testset "Curvature at the integrated warmup mean" begin
    calls = Vector{Float64}[]
    h(x) = (push!(calls,copy(x)); -Q)
    warm, main = Ref(0), Ref(0)
    a = CurvatureAdaptation(h; warmup_model=model(warm))
    chain = sample(a;target=model(main))
    @test warm[]>0 && main[]>0
    @test only(chain.stats).boomerang_updates == 1
    @test only(chain.initial_states).flow.Γ == I
    f = only(chain.retained_initial_states).flow
    @test only(calls) == f.μ == only(chain.terminal_states).flow.μ
    @test f.Γ == Q
    ld = LogDensity(x -> -dot(x,Q,x)/2)
    auto = sample(CurvatureAdaptation(ld,AutoForwardDiff()))
    @test only(auto.terminal_states).flow.Γ ≈ Q
    @test f.L*f.L' ≈ Q
    @test f.ΣL*f.ΣL' ≈ inv(Q)
    @test only(chain.terminal_states).flow.Γ == Q
    @test only(chain.retained_initial_states).t ≈ 2.
    @test only(chain.terminal_states).t ≈ 5.
    previous = warm[]
    @test only(sample(a;warm=0.).stats).boomerang_updates == 0
    @test warm[] == previous
    @test length(calls)==1
    @test_throws ArgumentError sample(a;flow=AdaptiveBoomerang(2))
    @test_throws DimensionMismatch sample(CurvatureAdaptation(x->ones(3,3)))
    @test_throws ErrorException sample(CurvatureAdaptation(x->error("unexpected")))
    batch = sample(CurvatureAdaptation(x->-Q);n_chains=2)
    @test all(s->s.boomerang_updates==1,batch.stats)
    @test batch.terminal_states[1].flow.Γ !== batch.terminal_states[2].flow.Γ
end

@testset "Unusable curvature keeps the old precision" begin
    for H in (Q,fill(NaN,2,2),[-1. 0.; 1. -1.])
        c = @test_logs (:warn,r"Unusable curvature") sample(CurvatureAdaptation(x->H))
        f = only(c.terminal_states).flow
        @test f.Γ == I
        @test f.L == I && f.ΣL == I
        @test !iszero(f.μ)
    end
end

@testset "Analytic harmonic warmup and a change of gradient provider" begin
    # The identity target has zero residual rate during identity warmup.
    warm = PDMPModel(2,FullGradient((g,x)->copyto!(g,x)),(g,x,v)->copyto!(g,v))
    f = AdaptiveBoomerang(2;scheme=:fullrank,λref=0.)
    a = CurvatureAdaptation(x->-Q; warmup_model=warm)
    c = sample(a;warm=1.3,flow=f)
    u = only(c.retained_initial_states)
    x,v = [.2,.3],[.6,-.4]
    @test u.flow.μ ≈ (sin(1.3)*x + (1-cos(1.3))*v)/1.3
    @test u.position ≈ cos(1.3)*x + sin(1.3)*v
    @test u.physical_velocity != -sin(1.3)*x + cos(1.3)*v
    @test u.flow.Γ ≈ Q
    @test_throws ArgumentError P._warmup_target(a,f,warm,Sticky(GridThinningStrategy(),ones(2)))
    bad = PDMPModel(3,FullGradient((g,x)->copyto!(g,x)),(g,x,v)->copyto!(g,v))
    @test_throws DimensionMismatch P._warmup_target(a,f,bad,GridThinningStrategy())
end
end
