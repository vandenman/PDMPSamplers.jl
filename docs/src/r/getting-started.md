# Getting started in R

PDMPSamplersR runs the samplers using Julia, so you need a Julia installation even when you intend to use the package exclusively from R.
Install Julia first, then install the R package from GitHub and prepare its Julia environment.

```r
install.packages("remotes")
remotes::install_github("vandenman/PDMPSamplersR")

library(PDMPSamplersR)
pdmpsamplers_setup()  # once per Julia environment; installs and precompiles dependencies
```

The first setup can take several minutes because it installs Julia packages.
Later R sessions can load `PDMPSamplersR` and sample without repeating setup.

## Your first sampler

The model interface `pdmp_model()` takes a function that returns the negative gradient of the log posterior.
For example, for a multivariate normal target with mean `mu` and covariance `Sigma`, this gradient is `solve(Sigma) %*% (x - mu)`.
After constructing the model, we choose the flow and the event-time strategy and pass all three to `pdmp_sample()`.

Run the R manual tab in [Getting Started](../getting-started.md) for the complete example alongside the Julia implementation.

`T` specifies the length of the main run in continuous-time units.
You can also specify a warmup period through `t_warmup`, and only the main run contributes to the posterior summaries.
See [Reading R results](results.md) for the available summaries and the option of obtaining discretized draws.

For most applied models, it is convenient to let [Stan](stan.md) or [brms](brms.md) calculate the gradients using automatic differentiation.
The [sampler guide](../choosing-a-sampler.md) explains how to choose the dynamics and event-time strategy.
