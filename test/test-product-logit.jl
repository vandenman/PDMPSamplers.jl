module ProductLogitChecks
using PDMPSamplers, Random, LinearAlgebra, SparseArrays, Test
import ForwardDiff
const P = PDMPSamplers

function check_rows()
    rng = Xoshiro(801)
    n,d = 9,12
    g = zeros(d)
    prior!(g,x) = copyto!(g,x)
    design = ntuple(_ -> zeros(n,d),3)
    @test_throws ArgumentError P.product_logit_cv(prior!,design,fill(2,n),zeros(d),2)
    @test_throws ArgumentError P.product_logit_cv(prior!,design,zeros(n),fill(NaN,d),2)
    @test_throws DimensionMismatch P.product_logit_cv(prior!,design,zeros(n),zeros(d+1),2)
    @test_throws DimensionMismatch P.product_logit_cv(prior!,design,zeros(n),zeros(d),2;
        offsets=(zeros(n+1),0,0))
    for rep in 1:36
        mats = ntuple(_ -> sprandn(rng,n,d,.42)*rand(rng,(.15,.5,1.)),3)
        A,B,C = mats
        shifts = (.1,.1randn(rng,n),-.2)
        base = .35randn(rng,d)
        y = rand(rng,Bool,n)
        mask = isodd(rep) ? bitrand(rng,d) : trues(d)
        flow = rep%3 == 0 ? ZigZag(d) : rep%3 == 1 ? BouncyParticle(d,1.) :
            Boomerang(Diagonal(exp.(randn(rng,d))),.5randn(rng,d),.3)
        x = base+.35randn(rng,d)
        v = P.initialize_velocity(rng,flow,d)
        x[.!mask] .= 0
        v[.!mask] .= 0
        q = SkeletonPoint(x,v)
        s = isodd(rep) ? P.StickyPDMPState(0.,q,mask) : P.PDMPState(0.,q)
        l = rand(rng)*.2
        h = l+rand(rng,(.001,.1,.4,1.5))
        function likelihood(z)
            η = exp.(A*z .+ shifts[1]) .* (B*z .+ shifts[2]) .+ C*z .+ shifts[3]
            return sum(log1p.(exp.(η)) .- y.*η)
        end
        expected = ForwardDiff.gradient(likelihood,x)+x
        H = ForwardDiff.hessian(likelihood,base)
        for hcv in (false,true)
            cv = P.product_logit_cv(prior!,mats,y,base,4;offsets=shifts,hcv)
            r,e = cv.residual_oracle,cv.envelope
            @test cv.deterministic_gradient!(zeros(d),x) + r(g,x,1:n,base) ≈ expected
            hcv && @test cv.deterministic_gradient!.H ≈ H
            @test copy(cv).deterministic_gradient!.work !== cv.deterministic_gradient!.work
            @test P.instrumented_envelope(e).rows === r
            P.component_cell_scales!(e.scales,e,s,flow,l,h)
            @test sum(e.scales) ≈ last(e.cumulative_masses)
            for t in range(l,h,length=13)
                st = copy(s)
                P.move_forward_time!(st,t,flow)
                z,w = st.ξ.x,st.ξ.θ
                for i in 1:n
                    r(g,z,i:i,base)
                    @test dot(abs.(g),abs.(w)) <= e.scales[i]*(1+1e-10)+1e-10
                end
                rows = randperm(rng,n)[1:4]
                roof = sum(e.scales[rows])
                m = P.grid_mark_bound(e,s,flow,t,rows,1.,0.,roof)
                r(g,z,rows,base)
                actual = flow isa ZigZag ? sum(abs.(w.*g)) : max(0.,dot(w,g))
                @test actual <= m*(1+1e-9)+1e-9
            end
        end
    end
end
@testset "Product logit with overlapping affine predictors" begin
    check_rows()
    # Exercise the live grid with a fixed, nonzero log-discrimination offset,
    # no additive predictor and a selectable coefficient starting on the face.
    X = [1. 0.; 1. -1.; 1. 1.; 1. 0.]
    cv = P.product_logit_cv(copyto!, (zeros(4,2),X,zeros(4,2)),
        [1,0,1,0], zeros(2), 2; offsets=(0.2,0,0), hcv=true)
    grid = GridThinningStrategy(; N=12,N_min=12,t_max=.2,α⁺=1.,
        bound_violation=:throw,curvature_backend=:finite_difference)
    other = copy(cv)
    @test other.envelope.rows === other.residual_oracle === cv.residual_oracle
    @test other.envelope.scales !== cv.envelope.scales
    @test other.envelope.displacement !== cv.envelope.displacement
    @test other.subset !== cv.subset
    @test other.deterministic_gradient!.work !== cv.deterministic_gradient!.work
    chain = pdmp_sample(SkeletonPoint([.1,0.],[1.,0.]), Boomerang(2,.5),
        PDMPModel(2,cv), Sticky(grid,[Inf,1.]),0.,20.,0.;
        seed=173,progress=false,statistic_counter=P.DevelStatisticCounter)
    stats = only(chain.stats)
    @test stats.main_subsampling_subset_evaluations > 0
    @test stats.sticky_unfreezes > 0
    @test stats.grid_bound_violations == 0
    @test 0 < inclusion_probs(chain)[2] < 1
end

@testset "Refresh the product-logit anchor once at the warmup boundary" begin
    A = [.1 0.; .2 0.; 0. .2; 0. .1]
    B = [1. 0.; 1. -1.; 1. 1.; 1. 0.]
    design = (A,B,zeros(4,2))
    y = [1,0,1,0]
    offsets = (.1,.2,0.)
    grid = GridThinningStrategy(; N=8,N_min=8,t_max=.2,α⁺=1.,
        bound_violation=:throw,curvature_backend=:finite_difference)
    x,v = [.1,.2],[.6,-.4]
    function run(w,adapt_anchor,hcv; storage=nothing,fit=false,empirical=false)
        cv = P.product_logit_cv(copyto!,design,y,zeros(2),2; offsets,hcv,adapt_anchor)
        live = Any[]
        observer = P.SamplerObserver(phase_start=(phase,s,m,f,a,c)->push!(live,m.grad))
        f = fit ? AdaptiveBoomerang(2;scheme=:fullrank,λref=.3) : Boomerang(2,.3)
        empirical && (f = AdaptiveBoomerang(2;scheme=:diagonal,λref=.3))
        ad = fit ? CurvatureAdaptation(z->-Matrix(2.0I,2,2)) : P.NoAdaptation()
        chain = pdmp_sample(SkeletonPoint(copy(x),copy(v)),f,PDMPModel(2,cv),grid,
            0.,1.,w; seed=173,progress=false,observer,adapter=ad,trace_storage=storage,
            statistic_counter=P.DevelStatisticCounter)
        @test only(chain.stats).grid_bound_violations == 0
        @test iszero(cv.anchor) && iszero(first(live).anchor)
        main = last(live)
        @test main.anchor == main.envelope.rows.anchor == main.residual_oracle.f.anchor
        @test main.envelope.rows.design === cv.envelope.rows.design
        fresh = P.product_logit_cv(copyto!,design,y,main.anchor,2; offsets,hcv)
        @test main.deterministic_gradient!(zeros(2),x) ≈ fresh.deterministic_gradient!(zeros(2),x)
        @test main.residual_oracle(zeros(2),x,[1,3],main.anchor) ≈
            fresh.residual_oracle(zeros(2),x,[1,3],main.anchor)
        empirical && @test only(chain.stats).boomerang_updates > 0
        fit && @test main.anchor ≈ only(chain.retained_initial_states).flow.μ
        return main.anchor
    end
    @test iszero(run(0.,true,true))
    @test iszero(run(2.,false,true))
    w = .001
    expected = (sin(w)*x + (1-cos(w))*v)/w
    @test run(w,true,false) ≈ expected
    mktempdir() do dir
        storage = StreamingTraceStorage(dir;write_events=false,online_batches=1,online_duration=1.)
        @test run(w,true,true;storage) ≈ expected
    end
    @test !iszero(run(3.,true,true;fit=true))
    mktempdir() do dir
        storage = StreamingTraceStorage(dir;write_events=false,buffer_events=2,
            online_batches=1,online_duration=1.)
        @test run(5.,true,true;empirical=true) ≈ run(5.,true,true;storage,empirical=true)
        @test !any(startswith(f,"chunk_") for (_,_,files) in walkdir(dir) for f in files)
    end

    # In a staged sticky run learn from the all-active phase exactly once.
    cv = P.product_logit_cv(copyto!,design,y,zeros(2),2; offsets,hcv=true)
    seen = Vector{Float64}[]
    obs = P.SamplerObserver(phase_start=(phase,s,m,f,a,c)->push!(seen,copy(m.grad.anchor)))
    chain = pdmp_sample(SkeletonPoint(copy(x),copy(v)),Boomerang(2,.3),PDMPModel(2,cv),
        Sticky(grid,[Inf,1.]),0.,2.,2w;seed=173,progress=false,
        adapter=P.StagedSelection(),observer=obs,statistic_counter=P.DevelStatisticCounter)
    @test length(seen)==3
    @test iszero(seen[1])
    @test seen[2] ≈ expected
    @test seen[2] == seen[3]
    @test only(chain.stats).grid_bound_violations == 0
end
end
