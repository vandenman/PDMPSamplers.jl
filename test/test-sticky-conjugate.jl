@isdefined(PDMPSamplers) || include(joinpath(@__DIR__, "testsetup.jl"))

@testset "Gaussian spike and slab from all candidates stuck" begin
    # Unit noise and slab variance, prior inclusion probability 1/2.
    y = [0.5,-2.5]
    model = PDMPModel(2,FullGradient((g,x)->(@. g=2*x-y)),(g,x,v)->(@. g=2*v))
    alg = Sticky(GridThinningStrategy(),fill(inv(sqrt(2π)),2))
    chains = pdmp_sample(SkeletonPoint(zeros(2),zeros(2)),ZigZag(2),model,alg,
        0.,20_000.,100.;seed=843,progress=false,initial_free=falses(2),
        initial_stored_velocity=[1.,-1.])
    odds = @. exp(y^2/4)/sqrt(2.)
    pip = odds ./ (1 .+ odds)
    @test maximum(abs.(inclusion_probs(chains)-pip)) < .025
    @test maximum(abs.(mean(only(chains.traces))-pip.*y/2)) < .035
end

@testset "Rare Gaussian inclusion and exclusion with known Bayes factors" begin
    # Unit noise and slab variance imply BF = exp(y²/4)/sqrt(2).
    # Opposite posterior odds exercise both ends of the probability scale.
    y = sqrt.(4 .* log.(sqrt(2.) .* [200., 1.]))
    prior_odds = [1., 1/200]
    model = PDMPModel(2, FullGradient((g,x)->(@. g = 2*x-y)), (g,x,v)->(@. g = 2*v))
    alg = Sticky(GridThinningStrategy(), prior_odds ./ sqrt(2π))
    ch = pdmp_sample(SkeletonPoint(zeros(2),zeros(2)), ZigZag(2), model, alg,
        0., 100_000., 100.; seed=1209, progress=false, initial_free=falses(2),
        initial_stored_velocity=[1.,-1.])
    p = inclusion_probs(ch)
    @test 0 < p[2] < p[1] < 1
    @test abs(1 - p[1] - 1/201) < .002
    @test abs(p[2] - 1/201) < .002
end
