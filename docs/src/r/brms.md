# brms models

If you already use brms for Bayesian regression models, you can fit the same model with a PDMP sampler using `brm_pdmp()`.
Specify your formula, data, family and priors just as you would for a brms model, and choose the PDMP dynamics and event-time strategy.
Install brms and complete the [R setup](getting-started.md) before running it.

The [Gaussian regression example](../examples/regression.md) shows a complete brms model fitted using the Adaptive Boomerang.
During warmup, the sampler learns the parameters of its Gaussian reference distribution, and `T` specifies the length of the subsequent main run.

## Reading a brms fit

The returned `brmsfit` contains draws obtained at regularly spaced times along the retained PDMP trajectory.
You can control the spacing with `discretize_dt`.
Familiar functions such as `fixef()`, `plot()`, and `conditional_effects()` can then be used on the fit.

For a substantive analysis, run multiple chains and examine the posterior summaries, effective sample sizes, and the agreement of the chains.
For PDMP-specific information, the `pdmp_stats` attribute of the fit contains statistics about the sampler, including the number of gradient evaluations and direction changes.

For choosing the sampler options, see [Choosing a sampler](../choosing-a-sampler.md).
For large regression data sets, the [subsampling tutorial](../subsampling.md) illustrates how `brms_subsampling()` can be supplied to `brm_pdmp()`.
See [Reading R results](results.md) if you are working with the lower-level `pdmp_result` objects returned by `pdmp_sample()`.

```@raw html
<p>The <a href="../r-api/reference/brm_pdmp.html" target="_self">R function reference</a>
lists all brms backend options.</p>
```

The same help is available in R with `?PDMPSamplersR::brm_pdmp`.
