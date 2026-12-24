# Reading R results

When using `pdmp_sample()` with an R gradient function or a Stan model, the result is an object of class `pdmp_result`.
Recall that a PDMP sampler produces a continuous-time path, so we can obtain posterior summaries by integrating over that path.
For means, variances, covariances, quantiles and effective sample sizes, the following functions work directly with the output in Julia and R.

:::tabs key:language

== R

```r
mean(result)
var(result)
cov(result)
quantile(result, probs = c(0.025, 0.5, 0.975))
ess(result)
```

== Julia

```julia
mean(chains)
var(chains)
cov(chains)
hcat([quantile(chains, p) for p in (0.025, 0.5, 0.975)]...)
ess(chains)
```

:::

With several chains, these estimators pool their trajectories by run length by default.
Pass `chain = 1` (or another chain number) to inspect a single chain.
For a sticky sampler, `inclusion_probs(result)` reports the posterior inclusion probabilities as the fractions of time the respective coefficients spent active.
See [Variable selection](../variable-selection.md) for its interpretation.

## Draws for plotting and other tools

For plotting or using software that works with MCMC draws, we can discretize the path by reading off the parameter values at regular intervals.
`discretize()` in R and `PDMPDiscretize()` in Julia allow us to obtain one row per time point from a particular chain.

:::tabs key:language

== R

```r
draws <- discretize(result, dt = 1, chain = 1)
head(draws)
```

== Julia

```julia
draws = Matrix(PDMPDiscretize(chains, 1.0; chain=1))
draws[1:min(6, size(draws, 1)), :]
```

:::

In R, if `dt` is omitted, the package selects a spacing based on the continuous-time effective sample size.
For ordinary posterior summaries, we can use the path-based estimators above, which use information along the entire trajectory.

## Constrained parameters

Stan samples on an unconstrained scale, so the entries of the path for positive parameters may represent their logarithms.
To obtain summaries on the original scale, either supply the appropriate transform to the summary functions or transform each discretized draw before computing the summaries.
In particular, exponentiating the mean of a log-scale parameter gives a different quantity from the posterior mean on the original scale.
Use `stan_parameter_mapping(stan_file, standata)` to check the unconstrained coordinate order, and see the [Stan example](../julia/stan.md) for the two approaches.

```@raw html
<p>The <a href="../r-api/reference/index.html" target="_self">result function reference</a>
documents the arguments for <code>mean.pdmp_result</code>, <code>discretize</code>, and the other summaries.</p>
```

`brm_pdmp()` returns a `brmsfit` object that you can summarize using the usual brms methods such as `summary(fit)` and `fixef(fit)`.
