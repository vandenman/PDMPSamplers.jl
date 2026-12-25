# Gaussian regression with adaptive dynamics

In this example, we fit a simple Bayesian linear regression with an unknown residual variance.
This illustrates how to use the Adaptive Boomerang when we know relatively little about the shape of the posterior before sampling.
We specify the regression model using Turing.jl in Julia and brms in R.

## Model

Suppose we observe a response ``y_i`` and a predictor ``x_i`` for each of 100 observations.
We assume

```math
\begin{aligned}
y_i\mid \alpha,\beta,\sigma &\sim \mathcal{N}(\alpha+\beta x_i,\sigma^2),\\
\alpha,\beta &\sim \mathcal{N}(0,5^2),\\
\sigma &\sim \operatorname{HalfNormal}(5).
\end{aligned}
```

The intercept and slope have independent normal priors, and the residual standard deviation has a half-normal prior so that it is positive.
We use the same fixed data in both languages, with a linear trend of intercept one and slope 0.8 and a sinusoidal deviation around the trend.

## Sampling

We run two chains with 2,000 time units of warmup and 10,000 time units of sampling each.
During warmup, the Adaptive Boomerang estimates the mean and precision of a Gaussian reference distribution for the posterior.
The model interfaces take care of automatic differentiation, so we can specify the statistical model directly.

:::tabs key:language

== Julia

```julia
using PDMPSamplers, DynamicPPL, Distributions, ADTypes, Statistics
import ForwardDiff

x = collect(range(-2.0, 2.0; length=100))
y = 1 .+ 0.8 .* x .+ 0.5 .* sin.(1:100)

@model function regression(x, y)
    α ~ Normal(0, 5)
    β ~ Normal(0, 5)
    σ ~ truncated(Normal(0, 5), 0, Inf)
    for i in eachindex(y)
        y[i] ~ Normal(α + β * x[i], σ)
    end
end

model = PDMPModel(regression(x, y), ADTypes.AutoForwardDiff(); needs_hvp=true)
d = model.d
chains = pdmp_sample(model, AdaptiveBoomerang(d), GridThinningStrategy();
                     T=10_000.0, t_warmup=2_000.0,
                     n_chains=2, seed=42, progress=false)
transforms = [IdentityTransform(), IdentityTransform(), LowerBoundTransform(0.0)]
mean(chains, transforms)  # α, β, and σ on the original scale
```

== R

```r
library(PDMPSamplersR)
library(brms)

x <- seq(-2, 2, length.out = 100)
data <- data.frame(x0 = 1, x = x, y = 1 + 0.8 * x + 0.5 * sin(seq_along(x)))
priors <- prior(normal(0, 5), class = "b") +
  prior(normal(0, 5), class = "sigma")

fit <- brm_pdmp(
  y ~ 0 + x0 + x, data = data, family = gaussian(),
  prior = priors,
  flow = adaptive_boomerang(), algorithm = grid_thinning_strategy(),
  T = 10000, t_warmup = 2000, n_chains = 2,
  seed = 42, show_progress = FALSE
)
summary(fit)
```

:::

## Interpreting the results

The estimates of the intercept and slope should be close to one and 0.8, respectively.
In Julia, the positive standard deviation is sampled on an unconstrained scale, so `LowerBoundTransform(0.0)` maps it back to its original scale before computing the posterior mean.
In R, the `brmsfit` object already provides the parameters on their original scales, and we can use the familiar brms methods to summarize or plot the posterior.

For an applied analysis, check whether independent chains give similar estimates and whether the effective sample sizes are large enough for the quantities you want to report.
See [Choosing a sampler](../choosing-a-sampler.md) for a discussion of alternative dynamics and [Getting started](../getting-started.md#Reading-the-result) for summaries of continuous-time paths.
