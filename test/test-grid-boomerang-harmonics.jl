module GridHarmonicChecks
using Test, LinearAlgebra, Random, PDMPSamplers
const P = PDMPSamplers

function rate_and_slope(coeff, t)
    a,b,c,d = coeff
    s,q = sincos(t)
    return (a*q + b*s + c*(q*q-s*s) + 2d*s*q,
            -a*s + b*q - 4c*s*q + 2d*(q*q-s*s))
end

@testset "Boomerang signed grid with affine gradients" begin
    # Fixed face from the failing minibatch run, seed 84215. The slopes
    # straddle the secant, but the tangent intersection misses the peak.
    coeff = (.6743567765201761,-1.0525845620197831,-.20854553619198152,.5271480910091437)
    h = .26705735053856716
    y0,d0 = rate_and_slope(coeff,0.)
    y1,d1 = rate_and_slope(coeff,h)
    actual = first(rate_and_slope(coeff,.09994398876900376))
    @test P._tangent_intersection_bound(0.,h,y0,y1,d0,d1) < actual
    @test P._harmonic_cell_upper(h,y0,y1,d0,d1) >= actual

    rng = Xoshiro(9528)
    for h in (1e-8, .01, .35, π/2), _ in 1:100
        abcd = ntuple(_ -> randn(rng),4)
        y0,d0 = rate_and_slope(abcd,0.)
        y1,d1 = rate_and_slope(abcd,h)
        upper = P._harmonic_cell_upper(h,y0,y1,d0,d1)
        @test maximum(t -> first(rate_and_slope(abcd,t)), range(0.,h,length=101)) <= upper + 1e-13
    end

    # Endpoints a period apart alias the interior. Exercise subdivision,
    # including a following short cell and a prefix extension.
    flow = Boomerang(2,.3)
    state = P.PDMPState(0.,SkeletonPoint([0.,0.],[1.,1.]))
    Q = [3.0 .4; .4 2.0]
    provider = P.GradHVPProvider(x -> (Q-I)*x, (x,v) -> Q*v)
    grid = [0.,2π,2π+.1,4π]
    pcb = P.PiecewiseConstantBound(grid,zeros(3))
    scratch = copy(state)
    P.construct_rate_bound_grid!(pcb,state,flow,provider,nothing;state_cache=scratch)
    for j in 1:3
        bound = pcb.Λ_vals[j]
        for t in range(grid[j],grid[j+1],length=101)
            point = copy(state)
            P.move_forward_time!(point,t,flow)
            @test dot(point.ξ.θ,(Q-I)*point.ξ.x) <= bound + 1e-13
        end
    end
    for (width,extra) in ((.02,0), (.125,0), (.35,2), (.75,5), (1.5,11))
        stats = P.DevelStatisticCounter()
        onecell = P.PiecewiseConstantBound([0.,width],[0.])
        P.construct_rate_bound_grid!(onecell,state,flow,provider,nothing;
            state_cache=scratch,stats)
        @test stats.grid_endpoint_evaluations == extra
    end
    partial = P.PiecewiseConstantBound(grid,zeros(3))
    for j in 1:3
        P.construct_rate_bound_grid!(partial,state,flow,provider,nothing;
            state_cache=scratch,start_cell=j,max_time=grid[j+1])
    end
    @test partial.Λ_vals ≈ pcb.Λ_vals
end
end
