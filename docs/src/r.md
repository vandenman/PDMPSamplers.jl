# Using PDMPSamplers from R

[PDMPSamplersR](https://github.com/vandenman/PDMPSamplersR) makes the PDMP samplers available from R through the Julia backend.
You can use an R function that computes the negative gradient of the log posterior, write your model in Stan, or use familiar brms model formulas.
The guides on this site cover the same samplers in both languages and generally provide R and Julia code side by side.

## Getting started

1. [Install PDMPSamplersR](r/getting-started.md) and set up its Julia environment.
2. [Sample a Stan model](r/stan.md) or [fit a brms model](r/brms.md) using the model interface you prefer, or use a manually specified gradient as in [Getting started](getting-started.md).
3. [Read the result](r/results.md) to learn how to obtain posterior summaries and draws from the continuous-time path.

For an introduction to the sampling methods, see [What are PDMPs?](what-are-pdmps.md) and [Choosing a sampler](choosing-a-sampler.md).
The tutorials on [variable selection](variable-selection.md), [dependent slab priors](dependent-slabs.md), and [subsampling](subsampling.md) explain the statistical motivation for each method and show how to use it from R.

## Worked examples in both languages

- [Gaussian regression with adaptive dynamics](examples/regression.md) fits a regression using brms and demonstrates the Adaptive Boomerang.
- [Stan targets and variable selection](examples/stan-workflows.md) covers normal targets, independent and correlated spike-and-slab priors, logistic regression, and a two-sample Bayes factor.
- [Variable selection in a RI-CLPM](examples/riclpm.md) illustrates dependent slabs for cross-lagged effects using three different dynamics.
- [Ordinal Markov random field subsampling](examples/omrf.md) illustrates person-level subsampling and network edge selection.

## R function reference

The [function reference](r/reference.md) lists the available R functions and their arguments, generated from the package help files.
You can access the same help from R, for example with `?PDMPSamplersR::pdmp_sample` or `?PDMPSamplersR::brm_pdmp`.
