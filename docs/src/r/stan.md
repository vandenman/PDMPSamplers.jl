# Stan models from R

`stan_pdmp_model()` takes Stan source or an already compiled Stan model,
plus data as a list or a JSON file. Pass the model to `pdmp_sample()` with
a flow and algorithm. PDMPSamplersR compiles Stan source through BridgeStan
and runs the chosen PDMP sampler.

The example below fits a normal mean with known observation scale. It avoids
parameter constraints so the first result is easy to interpret:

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

model <- stan_pdmp_model(stan_file, stan_data)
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
data_file = joinpath(dir, "normal.json")
write(stan_file, stan_code)
write(data_file, """{"N":5,"y":[1.2,1.5,1.8,1.1,1.4]}""")
stan_model = StanModel(stan_file, data_file)
model = PDMPModel(stan_model)
result = pdmp_sample(model.d, ZigZag(model.d), model, GridThinningStrategy(),
                     0.0, 10_000.0; seed=42, progress=false)
mean(result)
param_unc_names(stan_model)
```

:::

Stan runs on its unconstrained parameter scale. If a parameter has a
constraint, such as a positive standard deviation, use
`stan_parameter_mapping(stan_file, stan_data)` to check the coordinate order,
then apply the appropriate transform before interpreting its summary. See
[Reading R results](results.md) for transforms and draws.

For spike-and-slab selection, wrap the event-time strategy with `sticky()`
and supply the release rates or a model prior. Correlated slabs use
`aggregate_sticky()` with a slab prior such as `dense_gaussian_slab(...)`.
Start with [Variable selection](../variable-selection.md) and
[Dependent slabs](../dependent-slabs.md) for the statistical setup.
For large data sets, see [Subsampling](../subsampling.md).

```@raw html
<p>The R function reference describes <a href="../r-api/reference/pdmp_model.html" target="_self">model specifications</a>
and <a href="../r-api/reference/pdmp_sample.html" target="_self">sampling options</a>, including custom Stan subsampling.</p>
```

The same help is available in R with
`?PDMPSamplersR::stan_pdmp_model` and `?PDMPSamplersR::pdmp_sample`.

For paired R and Julia examples, continue with [Stan targets and variable
selection](../examples/stan-workflows.md), the [RI-CLPM](../examples/riclpm.md),
or [ordinal MRF subsampling](../examples/omrf.md).
