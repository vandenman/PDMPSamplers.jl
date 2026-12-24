# Stan models from Julia

PDMPSamplers.jl samples Stan targets through BridgeStan. Load both packages to enable the integration. Stan parameters are sampled on the unconstrained scale, so transform positive parameters before interpreting them.

Write the Stan model to a file and pass its path and data to `PDMPModel`.
The data can be a named tuple, a dictionary, or a JSON file path. BridgeStan
compiles the model the first time. The example below constructs a `StanModel`
so its parameter names and transformations are also available.

:::tabs key:language

== Julia

```@example stan
using PDMPSamplers, BridgeStan, Statistics

stan_code = """
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 1);
  sigma ~ normal(0, 1);
  y ~ normal(mu, sigma);
}
"""

dir = mktempdir()
model_file = joinpath(dir, "normal.stan")
write(model_file, stan_code)
stan_data = """{"N": 5, "y": [1.2, 1.5, 1.8, 1.1, 1.4]}"""

stan_model = StanModel(model_file, stan_data)
model = PDMPModel(stan_model)

d = model.d
chains = pdmp_sample(d, BouncyParticle(d), model, GridThinningStrategy(), 0.0, 10_000.0; progress=false)
nothing # hide
```

== R

```r
library(PDMPSamplersR)

stan_code <- "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 1);
  sigma ~ normal(0, 1);
  y ~ normal(mu, sigma);
}
"
model_file <- tempfile(fileext = ".stan")
writeLines(stan_code, model_file)
stan_data <- list(N = 5L, y = c(1.2, 1.5, 1.8, 1.1, 1.4))
model <- pdmp_model(model_file, stan_data)
result <- pdmp_sample(model, bouncy_particle(), grid_thinning_strategy(),
                      T = 10000, seed = 42, show_progress = FALSE)
```

:::

`mean(chains)` is the mean of `mu` and `log(sigma)`. For results on the
original scale, take draws from the path and constrain each with BridgeStan:

:::tabs key:language

== Julia

```@example stan
draws = Matrix(PDMPDiscretize(chains, 1.0))
constrained = reduce(vcat, (param_constrain(stan_model, collect(row))' for row in eachrow(draws)))

param_names(stan_model)          # ["mu", "sigma"]
mean(constrained; dims=1)
```

== R

```r
stan_parameter_mapping(model_file, stan_data)
draws <- discretize(result, dt = 1)
constrained <- cbind(mu = draws[, 1], sigma = exp(draws[, 2]))
colMeans(constrained)
# Or integrate the transformed parameters along the continuous path.
mean(result, transforms = list(identity_transform(), lower_transform(0)))
```

:::

Gradients come from Stan's automatic differentiation. `GridThinningStrategy`
also needs curvature along the path; by default this is computed from two
gradients, which is usually fastest. Pass `PDMPModel(stan_model; hvp=true)` to
use Stan's Hessian-vector product instead.

To run Stan models from R, see [Stan models from R](../r/stan.md).
The [worked examples](../examples/stan-workflows.md) pair R and Julia code for
normal targets, variable selection, logistic regression, and a two-sample test.

