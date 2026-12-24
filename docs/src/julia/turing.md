# Turing.jl models

If you use Turing.jl to specify Bayesian models in Julia, you can pass the model to `PDMPModel` and use PDMPSamplers to generate the posterior trajectories.
The integration uses DynamicPPL to obtain the log posterior and automatic differentiation to compute the gradient.
In the following example, we estimate the mean and standard deviation of a normal distribution with normal and half-normal priors, respectively.
The equivalent brms model is provided for R.

:::tabs key:language

== Julia

```@example turing
using PDMPSamplers, DynamicPPL, Distributions, ADTypes, Statistics
import ForwardDiff

@model function normal_model(y)
    μ ~ Normal(0, 1)
    σ ~ truncated(Normal(0, 1), 0, Inf)
    for i in eachindex(y)
        y[i] ~ Normal(μ, σ)
    end
end

turing_model = normal_model([1.2, 1.5, 1.8, 1.1, 1.4])

# Gradients from ForwardDiff; needs_hvp=true also prepares the
# Hessian-vector products that GridThinningStrategy uses.
model = PDMPModel(turing_model, ADTypes.AutoForwardDiff(); needs_hvp=true)

d = model.d
chains = pdmp_sample(model, ZigZag(d), GridThinningStrategy(); T=10_000.0, progress=false)
nothing # hide
```

== R

```r
library(PDMPSamplersR)
library(brms)

normal_data <- data.frame(y = c(1.2, 1.5, 1.8, 1.1, 1.4), x0 = 1)
priors <- prior(normal(0, 1), class = "b") +
  prior(normal(0, 1), class = "sigma")
fit <- brm_pdmp(
  y ~ 0 + x0, data = normal_data, family = gaussian(), prior = priors,
  flow = zigzag(), algorithm = grid_thinning_strategy(),
  T = 10000, seed = 42, show_progress = FALSE
)
```

:::

As with the Stan interface, the Turing.jl integration samples all parameters on the unconstrained scale.
For this model, the two coordinates are ``\mu`` and ``\log(\sigma)``.
We can compute the mean of ``\sigma`` on its original scale by transforming each discretized draw and then taking the mean.

:::tabs key:language

== Julia

```@example turing
draws = Matrix(PDMPDiscretize(chains, 1.0))
μ_draws = draws[:, 1]
σ_draws = exp.(draws[:, 2])
(mean(μ_draws), mean(σ_draws))
```

== R

```r
draws <- posterior::as_draws_matrix(fit)
# brms already reports parameters on the original scale.
c(mu = mean(draws[, "b_x0"]), sigma = mean(draws[, "sigma"]))
```

:::

## Regression with adaptive dynamics

The same interface works for more complicated models, such as regression models.
The worked example uses the Adaptive Boomerang to learn a reference distribution during warmup and then obtains posterior estimates from two independent chains.

See the [shared regression example](../examples/regression.md) for the Turing.jl and brms code.

See [brms models](../r/brms.md) for the R interface.

### Automatic differentiation backends

The gradient is calculated by an automatic differentiation backend through [DifferentiationInterface.jl](https://github.com/gdalle/DifferentiationInterface.jl).
ForwardDiff is a convenient choice for models with relatively few parameters.
For larger models, a reverse-mode backend such as Mooncake may be more efficient.
If you provide gradients only, the grid thinning strategy obtains curvature information from gradient evaluations.

```julia
import Mooncake
model = PDMPModel(turing_model, ADTypes.AutoMooncake())
```

You can also combine a forward-mode backend for the second derivative with a reverse-mode gradient to supply Hessian-vector products.

```julia
import Mooncake
import DifferentiationInterface as DI
backend = DI.SecondOrder(ADTypes.AutoMooncakeForward(), ADTypes.AutoMooncake())
model = PDMPModel(turing_model, backend; needs_hvp=true)
```
