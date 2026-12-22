# Gaussian regression with adaptive dynamics

Both languages fit the same regression with Gaussian coefficient priors and a half-normal prior on the residual standard deviation.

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
