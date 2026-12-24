# Stan models from Julia

PDMPSamplers integrates with Stan through BridgeStan, which allows us to use a Stan model to evaluate the log posterior and its gradient.
Load both packages in Julia to enable the integration.
You can pass the model file and a named tuple, a dictionary or a JSON file path containing the data directly to `PDMPModel`.

In the following example, we estimate the mean and standard deviation of a normal distribution with five observations, and assign independent normal and half-normal priors to the two parameters.
We construct a `StanModel` first, which also allows us to access the parameter names and transformations through BridgeStan.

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
chains = pdmp_sample(model, BouncyParticle(d), GridThinningStrategy(); T=10_000.0, progress=false)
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

The sampler operates on the unconstrained parameter scale, so `mean(chains)` gives us the posterior means of `mu` and `log(sigma)`.
To compute the posterior mean of `sigma` on its original scale, we can discretize the path and apply the transformation to each draw, or integrate the transformed parameter along the path using its specific transformation.
The following code illustrates these approaches.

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

Stan computes the gradient using automatic differentiation.
The grid thinning strategy also uses curvature information along the trajectory, which is computed from gradient evaluations by default.
To use Stan's Hessian-vector product for this purpose, construct the model with `PDMPModel(stan_model; hvp=true)`.

To run Stan models from R, see [Stan models from R](../r/stan.md).
The [worked examples](../examples/stan-workflows.md) pair R and Julia code for normal targets, variable selection, logistic regression, and a two-sample test.

