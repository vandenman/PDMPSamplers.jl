@isdefined(PDMPSamplers) || include(joinpath(@__DIR__, "testsetup.jl"))

@testset "Prepared logit residual with mapped predictors" begin
    X = [1.0 -0.5; 1.0 0.3; 1.0 2.0; 1.0 -1.0]
    indices = [1, 3]
    offsets = [0.2, -0.5, 0.3, 0.1]
    multipliers = [2.0, 0.7, 0.0, 4.0]
    anchor = [0.1, 0.5, 0.2]
    x = [0.6, -0.1, 0.7]
    v = [0.3, 0.1, -0.2]
    logistic = PDMPSamplers.LogExpFunctions.logistic
    pa = logistic.(X * anchor[indices] + offsets)
    px = logistic.(X * x[indices] + offsets)
    expected = zeros(3)
    expected[indices] .= X' * (multipliers .* (px - pa))
    for use_hcv in (false, true)
        r = PDMPSamplers.LogitResidual(X, anchor; indices, offsets, multipliers,
            use_hcv, damping=2.5)
        @test r.anchor_predictors ≈ X * anchor[indices] + offsets
        @test r.anchor_kernel_values ≈ pa
        @test r.envelope.weights[1, :] ≈ multipliers .* vec(sum(abs2, X; dims=2)) / 4
        if use_hcv
            @test r.envelope.weights[2, :] ≈ multipliers .* vec(sum(abs2, X; dims=2)).^1.5 / (12sqrt(3.0))
        end
        residual = zeros(3)
        correction = zeros(3)
        r(residual, x, 1:4, anchor)
        PDMPSamplers.add_logit_control!(correction, r, x)
        @test residual + correction ≈ expected
        r(residual, anchor, 1:4, anchor)
        @test iszero(residual)

        hvp = zeros(3)
        PDMPSamplers.add_logit_control!(hvp, r, x, v)
        ε = 1e-5
        plus = PDMPSamplers.add_logit_control!(zeros(3), r, x + ε * v)
        minus = PDMPSamplers.add_logit_control!(zeros(3), r, x - ε * v)
        @test hvp ≈ (plus - minus) / (2ε) atol=1e-9

        subset = [1, 2]
        r(residual, x, subset, anchor)
        @test @allocated(r(residual, x, subset, anchor)) == 0
        PDMPSamplers.add_logit_control!(correction, r, x, v)
        @test @allocated(PDMPSamplers.add_logit_control!(correction, r, x, v)) == 0
    end
end

@testset "Fixed-anchor logistic subsampling builder" begin
    X = [1.0 -0.5; 1.0 0.3; 1.0 2.0; 1.0 -1.0]
    y = [1, 0, 1, 0]
    anchor = [0.1, 0.2]
    x = [0.6, 0.7]
    precision = 0.01
    logistic = PDMPSamplers.LogExpFunctions.logistic
    expected = precision * x + X' * (logistic.(X * x) - y)
    subsets = ((i, j) for i in 1:3 for j in i+1:4)
    for use_hcv in (false, true)
        cv = logistic_subsampling(X, y, 2; anchor, prior_precision=precision, use_hcv)
        @test cv.m == 2
        @test cv.anchor ≈ anchor
        cv_copy = copy(cv)
        @test cv_copy.envelope !== cv.envelope
        @test cv_copy.anchor !== cv.anchor
        @test cv.residual_oracle.design !== X
        for strategy in (cv, cv_copy)
            estimate = zeros(2)
            deterministic = strategy.deterministic_gradient!(zeros(2), x)
            for subset in subsets
                residual = strategy.residual_oracle(zeros(2), x, subset, strategy.anchor)
                estimate .+= deterministic .+ 2 .* residual
            end
            @test estimate ./ 6 ≈ expected
        end
    end
    @test_throws ArgumentError logistic_subsampling(X, [1, 0, 1, 2], 2; anchor, prior_precision=precision)
    @test_throws ArgumentError logistic_subsampling(X, y, 2; anchor, prior_precision=0)
    @test_throws ArgumentError logistic_subsampling(X, y, 5; anchor, prior_precision=precision)
    @test_throws DimensionMismatch logistic_subsampling(X, y, 2; anchor=[0.0], prior_precision=precision)
end
