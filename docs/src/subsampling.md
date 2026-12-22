# Subsampling

For models with many observations, repeatedly evaluating the gradient of the log likelihood is often the most expensive part of sampling.
This cost grows with the number of observations because each observation contributes a term to the gradient.
An appealing property of PDMPs is that, with an appropriate event mechanism, they can use an unbiased estimate of the gradient based on a small subset of the data and still target the exact posterior [Bierkens2019,BouchardCote2018](@cite).
We illustrate how this works with a logistic regression.

## Logistic regression

Suppose we have ``N`` binary observations ``y_i`` with predictor vectors ``x_i`` and a vector of regression coefficients ``\beta``.
We write the model as

```math
y_i \mid \beta \sim \operatorname{Bernoulli}(\sigma(x_i^\top\beta)), \qquad \beta \sim \mathcal{N}(0, \tau^{-1}I),
```

where ``\sigma(z) = 1/(1+\exp(-z))`` is the logistic function and ``\tau`` is the prior precision.
As usual, we write ``U(\beta)`` for the negative log posterior density up to an additive constant.
The gradient is

```math
\nabla U(\beta) = \underbrace{\tau\beta}_{\text{Prior}} + \underbrace{\sum_{i=1}^{N} \big(\sigma(x_i^\top\beta)-y_i\big)x_i}_{\text{Likelihood}}.
```

The prior gradient is cheap to evaluate, but the likelihood gradient requires computing ``N`` predicted probabilities, and thus scales linearly in the number of observations.
In the example below, we have ``100,000`` observations, four predictors, and an intercept.
For simplicity we use independent normal priors with a standard deviation of 10 for all five coefficients.
The two examples simulate data from the same model using their respective random number generators.

:::tabs key:language

== Julia

```@example sub
using PDMPSamplers, LinearAlgebra, Random, Statistics

logistic(η) = 1 / (1 + exp(-η))

Random.seed!(1)
N, d = 100_000, 5
X = [ones(N) randn(N, d - 1)]
β_true = [-0.5, 1.0, -0.5, 0.25, 0.0]
y = Float64.(rand(N) .< logistic.(X * β_true))
prior_precision = 0.01
nothing # hide
```

== R

```r
library(PDMPSamplersR)
library(brms)

set.seed(1)
N <- 100000L; d <- 5L
X <- cbind(1, matrix(rnorm(N * (d - 1L)), N, d - 1L))
colnames(X) <- paste0("x", 0:4)
beta_true <- c(-0.5, 1, -0.5, 0.25, 0)
y <- rbinom(N, 1, plogis(drop(X %*% beta_true)))
prior_precision <- 0.01
dat <- data.frame(y = y, X)
```

:::

## Subsampling with control variates

Let ``g_i(\beta) = (\sigma(x_i^\top\beta)-y_i)x_i`` be the contribution of the ``i``th observation to the negative log likelihood gradient.
If we draw a uniformly random subset ``S`` of ``m`` observations without replacement, an unbiased estimator of the full gradient is

```math
\widehat{\nabla U}(\beta;S) = \tau\beta + \frac{N}{m}\sum_{i\in S} g_i(\beta).
```
Here, ``\sum_{i\in S}`` is a sum over the random subset, and ``\frac{N}{m}`` rescales it to give an unbiased estimate of the full likelihood gradient.
However, using this directly has a problem.
Even at the posterior mode, individual observations can make large contributions to the gradient.
In the full sum, these might cancel out, but in the random subsample they need not.
Therefore, a small subset may give a very noisy estimate of the full gradient.
For a fixed minibatch size, the variance of this estimator can grow quadratically with ``N``.[^subsampling-variance]
With an appropriate event mechanism, the process still has the exact posterior as its stationary distribution.
In practice, however, this causes the PDMP to change direction unnecessarily often and reduces the efficiency of the process.

We can reduce this variance by using a *control variate*.
[Control variates](https://en.wikipedia.org/wiki/Control_variates) are essentially a form of linear regression applied to estimating this noisy gradient.
We use an auxiliary random quantity with a known expectation, the control variate, to predict part of the noisy gradient estimator.
If the control variate is correlated with the estimator, subtracting its deviation from its known expectation with a suitable coefficient reduces the variance while preserving the expectation.

Let's make this more concrete.
We choose a reference point ``\hat\beta`` near the posterior mode, called the anchor, and compute the full likelihood gradient at that point once.
We then express the full gradient as

```math
\nabla U(\beta) = \underbrace{\tau\beta + \sum_{i=1}^{N}g_i(\hat\beta)}_{\text{Deterministic part}} + \sum_{i=1}^{N}\underbrace{\big(g_i(\beta)-g_i(\hat\beta)\big)}_{r_i(\beta)}.
```

For logistic regression, the residual ``r_i(\beta)`` is particularly simple because the observed response cancels from the difference.

```math
r_i(\beta) = \big(\sigma(x_i^\top\beta)-\sigma(x_i^\top\hat\beta)\big)x_i.
```

The sum of gradients at the anchor is cached and the prior gradient is still cheap to evaluate, so only the residual sum requires subsampling.
Our new estimator is

```math
\widehat{\nabla U}(\beta;S) = \tau\beta + \sum_{i=1}^{N}g_i(\hat\beta) + \frac{N}{m}\sum_{i\in S}r_i(\beta).
```

It is again unbiased, and when ``\beta=\hat\beta`` every residual is zero, so the estimator equals the full gradient for every subset.
If the posterior is concentrated around the anchor, we can estimate the gradient accurately with very few observations.

For this logistic regression, a few Newton iterations give us a good anchor.
We use the same Newton iterations in both languages for this example.

:::tabs key:language

== Julia

```@example sub
function full_gradient!(out, β)
    mul!(out, X', logistic.(X * β) .- y)
    out .+= prior_precision .* β
end

β̂ = zeros(d)
g = zeros(d)
for _ in 1:10
    full_gradient!(g, β̂)
    p = logistic.(X * β̂)
    H = X' * (p .* (1 .- p) .* X) + prior_precision * I
    β̂ .-= H \ g
end
nothing # hide
```

== R

```r
full_gradient <- function(beta) {
  drop(crossprod(X, plogis(drop(X %*% beta)) - y)) + prior_precision * beta
}

beta_hat <- rep(0, d)
for (i in seq_len(10)) {
  g <- full_gradient(beta_hat)
  p <- plogis(drop(X %*% beta_hat))
  H <- crossprod(X, (p * (1 - p)) * X) + diag(prior_precision, d)
  beta_hat <- beta_hat - drop(solve(H, g))
}
```

:::

## Simulating events with subsampled gradients

For the Bouncy Particle sampler with velocity ``v``, the event rate for a chosen subset ``S`` is

```math
\lambda_S(\beta,v) = \max\big(0, v^\top\widehat{\nabla U}(\beta;S)\big).
```

The event rate is a nonlinear function of the gradient estimate, so its expectation can differ from the full-gradient event rate.
At an event associated with ``S``, the velocity is reflected using the same gradient estimate that determined the event rate.
Write ``R_Sv`` for the reflected velocity, which reverses the component of ``v`` in the direction of the gradient estimate.
Hence the difference between the outgoing and incoming reflection rates is

```math
\lambda_S(\beta,v)-\lambda_S(\beta,R_Sv)=v^\top\widehat{\nabla U}(\beta;S).
```

Its expectation over uniformly drawn subsets is ``v^\top\nabla U(\beta)``, which is the quantity needed to balance the deterministic motion in the stationary distribution.

To simulate these events efficiently using [Poisson thinning](choosing-a-sampler.md#Poisson-time-strategy), we need an upper bound on the rates along the deterministic trajectory for every possible subset.
A useful way to construct such a bound is to bound the contribution of each individual residual.
The logistic function has a derivative of at most ``1/4``, which gives

```math
\left|v^\top r_i(\beta)\right| \leq \frac{1}{4}\|x_i\|^2\|v\|\|\beta-\hat\beta\|.
```

Since the Bouncy Particle moves along ``\beta_t=\beta+vt`` between events, we have a bound at every ``t\geq0``.

```math
b_i(t) = \underbrace{\frac{1}{4}\|x_i\|^2}_{\text{Observation weight}}\underbrace{\|v\|\|\beta+vt-\hat\beta\|}_{\text{Common time-dependent factor}}.
```

The observation weights are independent of the current position and velocity and can be precomputed.
The remaining factor is the same for every observation, so evaluating the aggregate residual bound along the trajectory is cheap.
The distance to the anchor is convex in time along this trajectory, so its maximum over a closed grid cell is attained at one of the endpoints.
PDMPSamplers combines this residual bound with a bound on the deterministic part of the event rate and uses it to propose event times.

::: details How the sampler selects a minibatch

Write ``D(t)`` for an upper bound on the event rate from the deterministic gradient and ``b_i(t)`` for the bound on observation ``i`` above.
Then the rate associated with subset ``S`` is bounded by

```math
M_S(t)=D(t)+\frac{N}{m}\sum_{i\in S}b_i(t).
```

Let ``p_0(S)`` be the probability of subset ``S`` under the uniform, without-replacement subsampling design.
The aggregate proposal rate is bounded by the expectation of the subset bound under this design,

```math
\overline M(t)=\sum_S p_0(S)M_S(t)=D(t)+\sum_{i=1}^{N}b_i(t).
```

At a proposal, a subset is selected with probability proportional to ``p_0(S)M_S(t)``.
This can be done without enumerating all subsets because the residual bound is additive over observations.
In particular, when a proposal is generated from the residual part of the bound, one observation is selected in proportion to its bound and the remaining ``m-1`` are sampled uniformly from the other observations.
The proposal is accepted with probability ``\lambda_S(\beta_t,v)/M_S(t)`` (possibly via intermediate thinning steps), so the rate of accepted events associated with subset ``S`` is exactly ``p_0(S)\lambda_S(\beta_t,v)``.
The ``N/m`` scaling of the gradient estimate therefore corresponds to the uniform *base* design, even though the subsets evaluated during thinning are preferentially drawn from those with larger rate bounds.

:::

## Sampling

For logistic regression, `logistic_subsampling()` in Julia and `brms_subsampling()` in R construct the control variate and its residual envelope for us.
The sampler scales the residual sum by ``N/m`` internally.
We use minibatches of ten observations and run the Bouncy Particle sampler for 50 time units after 10 time units of warmup, keeping the anchor fixed at the approximate posterior mode.

:::tabs key:language

== Julia

```@example sub
cv = logistic_subsampling(X, y, 10; anchor=β̂, prior_precision)
model = PDMPModel(d, cv)
flow = BouncyParticle(d, 1.0)
alg = GridThinningStrategy()
chains = pdmp_sample(model, flow, alg; x0=β̂, T=50.0, t_warmup=10.0,
                     seed=42, progress=false)
round.(ess(chains))
```

== R

The brms interface derives the residuals and envelope from the regression model and uses the mean supplied to the flow as the initial anchor.

```r
fit <- brm_pdmp(
  y ~ 0 + x0 + x1 + x2 + x3 + x4,
  data = dat, family = brms::bernoulli(),
  prior = prior(normal(0, 10), class = "b"),
  flow = bouncy_particle(mean = beta_hat), algorithm = grid_thinning_strategy(),
  subsampling = brms_subsampling(10L),
  T = 50, t_warmup = 10,
  seed = 42, show_progress = FALSE
)
stopifnot(isTRUE(attr(fit, "subsampling")))
round(drop(attr(fit, "pdmp_stats")$ct_ess))
```

:::

The example has a concentrated posterior with standard deviations on the order of 0.008, so 50 time units allow many traversals of the posterior.
We can inspect the number of residual batches evaluated during the retained run and the number of full gradient evaluations during sampling, including warmup.

:::tabs key:language

== Julia

```@example sub
trace, stats = chains[1]
(full_gradients = stats.full_gradient_calls,
 observations_per_batch = 10,
 residual_batches = stats.main_residual_oracle_evaluations)
```

== R

```r
stats <- attr(fit, "pdmp_stats")
c(full_gradients = stats$full_gradient_calls,
  observations_per_batch = 10,
  residual_batches = stats$main_residual_oracle_evaluations)
```

:::

The cost of constructing or updating the anchor is incurred during preprocessing or warmup.
During the retained run, the sampler can use the control variate without evaluating the full data gradient.

### Hessian control variates and adaptive anchors

A Hessian control variate can further reduce variance by including a damped first-order Taylor expansion of the likelihood gradient around the anchor in the deterministic part of the estimator.
If ``H_i=\nabla g_i(\hat\beta)`` and ``\alpha(\beta)=d/(d+\|\beta-\hat\beta\|^2)``, the residual becomes

```math
r_i^{(H)}(\beta)=g_i(\beta)-g_i(\hat\beta)-\alpha(\beta)H_i(\beta-\hat\beta).
```

The deterministic gradient includes the corresponding sum ``\alpha(\beta)\sum_i H_i(\beta-\hat\beta)``, which can be evaluated using a cached Hessian.
This preserves unbiasedness while reducing the residuals near the anchor, and both logistic subsampling interfaces support this option with `use_hcv=true` in Julia or `use_hcv = TRUE` in R.
When an appropriate anchor is unknown, the brms interface can also update it during warmup using `n_anchor_updates` and retain several prepared anchors using `use_anchor_bank = TRUE`.

## Checking the posterior estimates

For this large data set, the posterior is close to Gaussian and we can obtain a good approximation to it by expanding the log posterior to second order around its mode.
This gives the Laplace approximation, a normal distribution with mean ``\hat\beta`` and covariance ``\big(\nabla^2 U(\hat\beta)\big)^{-1}``.
Here we can use it to check the posterior means and standard deviations estimated by the subsampled sampler.

:::tabs key:language

== Julia

```@example sub
p = logistic.(X * β̂)
laplace_sd = sqrt.(diag(inv(X' * (p .* (1 .- p) .* X) + prior_precision * I)))
round.([β̂ mean(chains) laplace_sd sqrt.(var(chains))]; digits=4)
```

== R

```r
p <- plogis(drop(X %*% beta_hat))
laplace_sd <- sqrt(diag(solve(
  crossprod(X, (p * (1 - p)) * X) + diag(prior_precision, d)
)))
summary <- fixef(fit)[colnames(X), c("Estimate", "Est.Error")]
round(cbind(beta_hat, summary[, "Estimate"], laplace_sd,
            summary[, "Est.Error"]), digits = 4)
```

:::

The first two columns compare the posterior mode and the sampled posterior mean, while the last two compare the approximate and sampled posterior standard deviations.

## When is subsampling useful?

As the number of independent observations increases, the cost of a full gradient increases and, for regular models with a fixed number of parameters, the posterior typically becomes increasingly concentrated.
Both effects make control-variate subsampling attractive because we can cache the gradient at the anchor and the residuals tend to be small wherever the particle spends most of its time.
If the data set is small or the posterior is diffuse, the cost of preprocessing and the additional rejected event proposals may outweigh the savings from subsampling.

For an illustration of the performance difference, we previously fitted the logistic regression above in three ways on a 14-core Linux desktop.
The table reports the smallest effective sample size over the five regression coefficients per second of sampling.

| Sampler | Gradient | Minimum ESS / second |
| --- | --- | ---: |
| Stan NUTS (CmdStan 2.39, `bernoulli_logit_glm`) | Full | 14 |
| Bouncy Particle | Full | 26 |
| Bouncy Particle | Batches of 10 | 516 |

All three methods gave comparable posterior means and standard deviations.
These are timings from single runs and depend on the hardware and model.
Stan's figure excludes warmup, and both PDMP samplers started at the precomputed posterior mode, which took well under a second to find.
Stan and PDMPSamplers also estimate effective sample sizes differently.

::: details Stan model used for the comparison

```stan
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  vector[K] beta;
}
model {
  beta ~ normal(0, 10);
  y ~ bernoulli_logit_glm(X, 0, beta);
}
```

Stan was run with 1000 warmup and 1000 sampling iterations using its default settings.

:::

## Other models

The construction is useful beyond logistic regression whenever the gradient of the log likelihood decomposes into contributions that can be bounded and evaluated separately.
For example, conditional on the person and item parameters in a binary item response model, the likelihood factors over individual responses and has a related logistic structure.
The R interface constructs control variates and envelopes for supported brms regression models, including Bernoulli and binomial regressions with a logit link, Poisson regressions with a log link, Gaussian and categorical models.
The [ordinal Markov random field worked example](examples/omrf.md) illustrates subsampling at the person level in a more involved model, including a custom Stan implementation in R.
For custom models in Julia, the [extension interface](extension-interface.md) describes the functions needed to implement other residual envelopes.

[^subsampling-variance]: Conditional on the data and ``\beta``, the covariance matrix of the gradient estimator is ``\frac{N^2}{m}(1-\frac{m}{N})\Sigma_g(\beta)``, where ``\Sigma_g(\beta)`` is the empirical covariance of the individual likelihood gradient contributions with denominator ``N-1``.
    For fixed ``m``, this grows quadratically with ``N`` if the covariance of the individual contributions remains of constant order.
    [Agrawal2024](@cite) provides a detailed large-sample scaling analysis of the Zig-Zag process with and without control variates.
