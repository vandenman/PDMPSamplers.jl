module TestStickyBoomerangFace
using Test, LinearAlgebra, Random, PDMPSamplers
const P = PDMPSamplers
const Q = [Matrix(2.0I,4,4) fill(.65,4); fill(.65,1,4) 1.5]
const μ = [.4,-.3,0.,.1,.2]
function reference(structure)
    laplace_reference(μ;structure,strict=true,
        logdensity_gradient=x->(-dot(x-μ,Q,x-μ)/2,-Q*(x-μ)),
        logdensity_hessian=x->(0.,zeros(5),-Q))
end
function check(flow,Σ)
    rng = Xoshiro(816)
    state = StickyPDMPState(Ref(0.),SkeletonPoint(zeros(5),zeros(5)),falses(5))
    grad = FullGradient((g,x)->(@. g=2*x))
    c = P.initialize_cache(rng,flow,grad,GridThinningStrategy(),0.,state.ξ)
    cache = P.add_gradient_to_cache(c,state.ξ)
    provider = P.GradientProvider(state.ξ.θ,flow,grad,cache,state)
    fd = P.FiniteDiffVHV(provider,zeros(5))
    for ids in ([1,5],[2,5],[1,2,4,5],[1,2,3,4],Int[],collect(1:5))
        free = fill!(state.free,false)
        free[ids] .= true
        x,v = state.ξ.x,state.ξ.θ
        x .= free .* randn(rng,5)
        v .= free .* randn(rng,5)
        C = Σ[ids,ids]
        g = 2x[ids] - C \ (x[ids]-flow.μ[ids])
        G = copy(P.compute_gradient!(state,grad,flow,cache))
        @test G[ids] ≈ g
        dv = dot(v[ids],2v[ids] - C \ v[ids]) - dot(g,x[ids]-flow.μ[ids])
        @test P.∂λ∂t(state,G,2v,flow) ≈ dv atol=1e-11
        rate, slope = P.rate_and_derivative(state,flow,fd)
        @test rate ≈ dot(g,v[ids]) atol=1e-11
        @test slope ≈ dv atol=2e-6
        @test iszero(@allocated P._face_quadform(state,flow,v))
        energy = dot(v[ids],C \ v[ids])
        P.reflect!(rng,state,G,flow,(z=zeros(5),tmp=zeros(5)))
        @test dot(v,G) ≈ -rate atol=1e-10
        @test dot(v[ids],C \ v[ids]) ≈ energy atol=1e-10
        @test iszero(v[.!free])
        P.refresh_velocity!(rng,state,flow)
        @test iszero(v[.!free])
    end
    @test P.unstick_rate_constant(flow,1) ≈ sqrt(2Σ[1,1]/π)
    # Release from the face with only coordinate five active. The new
    # velocity law is |v₁|-tilted, with ordinary conditional Gaussian v₅.
    state.free .= (false,false,false,false,true)
    vv = zeros(2,2)
    for _ in 1:15_000
        P.propose_boundary_velocity!(rng,state,flow,1)
        v = state.ξ.θ
        vv[1,1] += v[1]^2
        vv[1,2] += v[1]*v[5]
        vv[2,2] += v[5]^2
    end
    vv ./= 15_000
    @test vv[1,1] ≈ 2Σ[1,1] rtol=.05
    @test vv[1,2] ≈ 2Σ[1,5] atol=.05
    @test vv[2,2] ≈ Σ[5,5]+Σ[1,5]^2/Σ[1,1] rtol=.05
end

@testset "Marginal Gaussian on changing sticky faces" begin
    for s in (:dense,:block,:sparse)
        ref = reference(s)
        check(AdaptiveBoomerang(ref;adapt=:fixed),inv(Q))
        f = AdaptiveBoomerang(ref;adapt=:lowrank,rank=2)
        P._fit_relative!(f,Matrix(2.0I,5,5),100.)
        A = f.Γ
        check(f,inv(Q)+A.V*Diagonal(A.dc)*A.V')
    end
    lr = AdaptiveBoomerang(5;scheme=:lowrank,rank=1)
    lr.Γ.V[:,1] .= .4
    lr.μ .= μ
    P.lowrank_precompute!(lr.Γ)
    check(lr,Matrix(1.0I,5,5) .+ .16)
end
end

module TestStickyReferenceUpdates
using Test, LinearAlgebra, Random, PDMPSamplers
const P = PDMPSamplers
@testset "Face cache across a reference change and a grid copy" begin
    state = StickyPDMPState(Ref(0.),SkeletonPoint([0.,.4,.1],[0.,1.,-1.]),
                            BitVector([false,true,true]))
    probe = copy(state)
    f = AdaptiveBoomerang(3;scheme=:fullrank)
    v = state.ξ.θ
    @test P._face_quadform(probe,f,v) ≈ 2.
    Q = [2. .5 0.; .5 2. .1; 0. .1 1.]
    copyto!(parent(f.Γ),Q)
    P._invalidate_boundary_velocity_cache!(state)
    copyto!(probe,state)
    @test P._face_quadform(probe,f,v) ≈ dot(v[2:3],inv(Q)[2:3,2:3] \ v[2:3])
end

@testset "Frozen deviations are constant through fitted warmup" begin
    μ = [.7,-.3]
    ref = laplace_reference(μ; logdensity_gradient=x->(-sum(abs2,x-μ)/2,μ-x),
        logdensity_hessian=x->(0.,zeros(2),-Matrix(1.0I,2,2)))
    f = AdaptiveBoomerang(ref;adapt=:lowrank,rank=1,adapt_mean=true)
    ad = P.ReferenceAdapter(2,f.policy)
    state = StickyPDMPState(Ref(0.),SkeletonPoint([0.,.5],[0.,.4]),BitVector([false,true]))
    P._start_reference!(ad,state,f)
    dt = 1.4
    P.move_forward_time!(state,dt,f)
    rng = Xoshiro(712)
    P.adapt!(rng,ad,state,f,nothing,nothing)
    @test ad.first[1] ≈ -dt*μ[1]
    @test ad.second[1,1] ≈ dt*μ[1]^2
    @test ad.second[2,1] ≈ -μ[1]*ad.first[2]
    P._finish_adaptation!(rng,ad,state,f,nothing,nothing,nothing)
    @test state.ξ.θ[1] == 0
    @test !iszero(state.ξ.θ[2])
end
end
