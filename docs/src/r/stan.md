# Stan models from R

If you already have a Stan model, you can supply its file path and data to `pdmp_model()`.
The data can be an R list or a JSON file, and the package uses BridgeStan to compile the model and obtain gradients of the log posterior.
From there, sampling works in the same way as for a manually specified gradient.

The following example estimates the mean of a normal distribution with known standard deviation one and a normal prior with mean zero and standard deviation two.

:::tabs key:language

== R

```r
library(PDMPSamplersR)

stan_code <- "
data { int<lower=1> N; vector[N] y; }
parameters { real mu; }
model { mu ~ normal(0, 2); y ~ normal(mu, 1); }
"
stan_file <- tempfile(fileext = ".stan")
writeLines(stan_code, stan_file)
stan_data <- list(N = 5L, y = c(1.2, 1.5, 1.8, 1.1, 1.4))

model <- pdmp_model(stan_file, stan_data)
result <- pdmp_sample(model, zigzag(), grid_thinning_strategy(),
                      T = 10000, seed = 42, show_progress = FALSE)
mean(result)
stan_parameter_mapping(stan_file, stan_data)
```

== Julia

```julia
using PDMPSamplers, BridgeStan, Statistics
stan_code = """
data { int<lower=1> N; vector[N] y; }
parameters { real mu; }
model { mu ~ normal(0, 2); y ~ normal(mu, 1); }
"""
dir = mktempdir()
stan_file = joinpath(dir, "normal.stan")
write(stan_file, stan_code)
stan_data = """{"N":5,"y":[1.2,1.5,1.8,1.1,1.4]}"""
stan_model = StanModel(stan_file, stan_data)
model = PDMPModel(stan_model)
result = pdmp_sample(model, ZigZag(model.d), GridThinningStrategy();
                     T=10_000.0, seed=42, progress=false)
mean(result)
param_unc_names(stan_model)
```

:::

Stan models are sampled on their unconstrained parameter scale, just as when using Stan's built-in samplers internally.
For a real parameter such as the mean in this example, the original and unconstrained scales are the same.
For constrained parameters, use `stan_parameter_mapping(stan_file, stan_data)` to inspect the coordinate order and apply the appropriate transformation before computing posterior summaries.
See [Reading R results](results.md) for examples of this workflow.

For spike-and-slab selection, wrap the event-time strategy with `sticky()` and supply the release rates or a model prior.
Correlated slabs use `aggregate_sticky()` with a slab prior such as `dense_gaussian_slab(...)`.
Start with [Variable selection](../variable-selection.md) and [Dependent slab priors](../dependent-slabs.md) for the statistical setup.
For large data sets, see [Subsampling](../subsampling.md).

```@raw html
<p>The R function reference describes <a href="../r-api/reference/pdmp_model.html" target="_self">model specifications</a>
and <a href="../r-api/reference/pdmp_sample.html" target="_self">sampling options</a>, including custom Stan subsampling.</p>
```

The same help is available in R with `?PDMPSamplersR::pdmp_model` and `?PDMPSamplersR::pdmp_sample`.

For paired R and Julia examples, continue with [Stan targets and variable selection](../examples/stan-workflows.md), the [RI-CLPM](../examples/riclpm.md), or [ordinal MRF subsampling](../examples/omrf.md).
