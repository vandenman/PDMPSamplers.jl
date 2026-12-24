# Subsampling an ordinal Markov random field

Suppose a questionnaire consists of several items with ordinal response categories and we want to model the associations between the items.
An ordinal Markov random field (OMRF) represents these associations with a network, where an edge between two items indicates a conditional association given the other items.
This example illustrates two features of PDMPs that are particularly relevant to network models: subsampling when many participants complete the questionnaire, and variable selection when we are interested in whether the edges are present.

## Model

For illustration, we use three items with response categories 0, 1, and 2, measured in 12 participants.
Let ``x_{ij}`` denote the value of item ``j`` for person ``i``.
Given that person's responses to the other items, the conditional probability of observing response category ``k`` is proportional to

```math
\Pr(x_{ij}=k\mid x_{i,-j})\propto\exp\left(\alpha_{jk}+k\sum_{r\ne j}\beta_{jr}x_{ir}\right),
```

where ``\alpha_{j0}=0``, ``\alpha_{j1}`` and ``\alpha_{j2}`` are the category parameters for item ``j``, and ``\beta_{jr}=\beta_{rj}`` is the interaction between items ``j`` and ``r``.
There are six category parameters and three distinct interaction parameters in this example.
The model uses a pseudolikelihood formed by multiplying the conditional probabilities of all items for each participant.
Together with the priors, this pseudolikelihood defines the distribution that we sample from in this example.
As participants are independent, their log pseudolikelihoods add, and a single observation for subsampling is one participant's complete set of item responses.

The [logistic regression tutorial](../subsampling.md) uses subsampling with a built-in control variate specification.
Here we illustrate a more general approach for a model whose per-observation gradient and residual bound are supplied explicitly.
The R example uses the packaged Stan pseudolikelihood and combines subsampling with sticky selection of the interactions.
The Julia example builds a control variate for the same all-active model and shows full-gradient variable selection separately.

## Data

The following fixed data matrix has one row per participant and one column per item.

:::tabs key:language

== R

```r
X <- matrix(c(
  0,1,2,  2,0,1,  1,2,0,  0,2,1,
  1,0,2,  2,1,0,  0,1,1,  1,2,2,
  2,0,0,  0,2,2,  1,1,0,  2,2,1
), nrow = 12, byrow = TRUE)
N <- nrow(X); P <- ncol(X); K <- 3L
```

== Julia

```julia
X = permutedims(reshape([
    0,1,2,  2,0,1,  1,2,0,  0,2,1,
    1,0,2,  2,1,0,  0,1,1,  1,2,2,
    2,0,0,  0,2,2,  1,1,0,  2,2,1
], 3, 12))
N, P = size(X)
K = 3
```

:::

## Sampling workflows

::::tabs key:language

== R

### The custom Stan path

The R package includes a Stan model for the OMRF that supports observation subsampling.
The model can evaluate the full pseudolikelihood, the prior alone, or the pseudolikelihood contributions for a selected subset of participants through the functions `pdmp_get_subsample_size()` and `pdmp_get_subsample_index()`.
We compile it using `compile_pdmp_stan_model()` and use `omrf_residual_envelope()` to construct the bounds needed for thinning.
The `stan_subsampling()` specification brings together the batch size, prior-only data, envelope and anchor.

```r
library(PDMPSamplersR)
stan_file <- system.file("stan", "omrf", "omrf.stan",
                         package = "PDMPSamplersR")
stan_data <- list(
  N = N, P = P, K = K, X = X, seen = rep(K, P), prior_only = 0L,
  prior_interaction_sd = 0.5,
  prior_threshold_alpha = 2, prior_threshold_beta = 2
)
prior_data <- stan_data
prior_data$prior_only <- 1L

envelope <- omrf_residual_envelope(
  X = X, seen = stan_data$seen,
  thresholds = "thresholds_0", interactions = "interactions_0"
)
anchor <- rep(0, 9)
subsampling <- stan_subsampling(
  n_observations = N, subsample_size = 1L,
  prior_standata = prior_data,
  residual_envelope = envelope, anchor = anchor
)
compiled <- compile_pdmp_stan_model(stan_file)
stan_parameter_mapping(compiled, stan_data)

check <- stan_subsampling_diagnostics(
  compiled, stan_data, subsampling,
  position = seq(-0.2, 0.25, length.out = 9), subset = 5L,
  velocity = seq(0.4, 1.2, length.out = 9), flow = "ZigZag"
)
stopifnot(check$selected_scale == N,
          check$residual_rate <= check$envelope_rate * (1 + 1e-10) + 1e-10)
```

We can use `stan_subsampling_diagnostics()` to inspect the residual gradient and its bound for a particular position, velocity and participant.
The envelope construction provides a bound over the entire grid cell, and the sampler uses the selected gradient for the corresponding reflection.

::: details Check the selected likelihood gradient

The R implementation below evaluates the person pseudolikelihood directly, then compares a finite-difference gradient for person 5 with the Stan subset hook.
It also checks the decomposition and verifies that the estimate equals the full gradient at the anchor.

```r
edges <- rbind(c(1L, 2L), c(1L, 3L), c(2L, 3L))
person_loglik <- function(q, x) {
  thresholds <- matrix(q[1:6], nrow = 2L)
  interactions <- matrix(0, 3, 3)
  for (e in seq_len(nrow(edges))) {
    j <- edges[e, 1L]; k <- edges[e, 2L]
    interactions[j, k] <- q[6L + e]
    interactions[k, j] <- q[6L + e]
  }
  total <- 0
  for (j in 1:3) {
    if (x[j] > 0L) total <- total + thresholds[x[j], j]
    field <- sum(x * interactions[j, ])
    eta <- c(0, thresholds[, j] + (1:2) * field)
    m <- max(eta)
    total <- total - m - log(sum(exp(eta - m)))
  }
  total + sum(vapply(seq_len(nrow(edges)), function(e) {
    2 * q[6L + e] * x[edges[e, 1L]] * x[edges[e, 2L]]
  }, numeric(1)))
}

q <- seq(-0.2, 0.25, length.out = 9)
step <- 1e-6
selected <- vapply(seq_along(q), function(j) {
  plus <- minus <- q
  plus[j] <- plus[j] + step
  minus[j] <- minus[j] - step
  -(person_loglik(plus, X[5L, ]) - person_loglik(minus, X[5L, ])) /
    (2 * step)
}, numeric(1))
stopifnot(isTRUE(all.equal(check$selected_likelihood_gradient,
                           selected, tolerance = 2e-7)))
stopifnot(isTRUE(all.equal(
  check$subsampled_gradient,
  check$deterministic_gradient +
    check$selected_scale * check$residual_gradient,
  tolerance = 1e-12
)))
anchor_check <- stan_subsampling_diagnostics(
  compiled, stan_data, subsampling,
  position = anchor, subset = 5L,
  velocity = rep(1, 9), flow = "BouncyParticle"
)
stopifnot(isTRUE(all.equal(anchor_check$subsampled_gradient,
                           anchor_check$full_gradient, tolerance = 1e-10)))
```

:::

We fit the model twice, once using full gradients and once using our subsampling specification.
We use a spike-and-slab prior for the three interactions, with a Gaussian slab with standard deviation 0.5 and a beta-binomial model prior with hyperparameters 1 and 4.
All six category parameters remain active.
We run three independent chains for each method and compare the posterior means from the two sets of chains.

```r
slab <- dense_gaussian_slab(
  rep(0, 3), diag(rep(0.5^2, 3)), coef = "interactions_0"
)
model <- pdmp_model(compiled, stan_data)
subsampled_model <- pdmp_model(compiled, stan_data, subsampling = subsampling)
flow <- zigzag()
alg <- aggregate_sticky(grid_thinning_strategy(N = 15L, t_max = 0.5),
                        betabernoulli(1, 4), slab, can_stick = "interactions_0")

sample_fit <- function(model, seed) {
  pdmp_sample(model, flow, alg, T = 300, seed = seed,
              show_progress = FALSE, materialize = FALSE)
}
seeds <- 901:903
full <- lapply(seeds, function(seed) sample_fit(model, seed))
subsampled <- lapply(seeds, function(seed) sample_fit(subsampled_model, seed))

full_means <- do.call(cbind, lapply(full, mean))
subsampled_means <- do.call(cbind, lapply(subsampled, mean))
cbind(full = rowMeans(full_means), subsampled = rowMeans(subsampled_means))
```

::: details Compare replicated fits and inspect cost counters

These checks use the three fits in each list.
The mean difference is scaled by the estimated Monte Carlo uncertainty, taking both within-chain and between-chain variation into account.

```r
replicated_summary <- function(fits) {
  run_means <- do.call(cbind, lapply(fits, mean))
  run_variances <- do.call(cbind, lapply(fits, function(fit) diag(var(fit))))
  run_ess <- do.call(cbind, lapply(fits, ess))
  runs <- length(fits)
  within_mcse2 <- rowSums(run_variances / run_ess) / runs^2
  between_mcse2 <- apply(run_means, 1L, stats::var) / runs
  list(mean = rowMeans(run_means),
       mcse = sqrt(pmax(within_mcse2, between_mcse2)),
       minimum_ess = min(run_ess))
}
full_summary <- replicated_summary(full)
subsampled_summary <- replicated_summary(subsampled)
standardized_difference <- abs(full_summary$mean - subsampled_summary$mean) /
  sqrt(full_summary$mcse^2 + subsampled_summary$mcse^2)
stopifnot(full_summary$minimum_ess > 20,
          subsampled_summary$minimum_ess > 20,
          all(is.finite(standardized_difference)),
          max(standardized_difference) < 4.5)

for (fit in subsampled) {
  counters <- attr(fit, "subsampling_context_counters")[[1L]]
  if (is.environment(counters)) counters <- as.list(counters)
  stopifnot(
    counters$persons_evaluated ==
      subsampling$subsample_size * counters$analytic_residual_calls,
    counters$sampling_full_gradient_calls == 0L,
    counters$sampling_model_constructions == 0L,
    counters$sampling_data_constructions == 0L
  )
}
```

The full-data gradient calls recorded during initialization prepare the anchor.
In the retained run, the sampler only evaluates the residual gradients of selected participants, one participant per batch in this example.

:::

== Julia

### A control variate in Julia

We first define the log pseudolikelihood of a single participant and the log prior density.
The first six elements of `q` are the category parameters, and the last three are the interactions for the item pairs `(1,2)`, `(1,3)`, and `(2,3)`.
The prior matches the Stan model, with logit-transformed beta priors for the category parameters and independent normal priors with standard deviation 0.5 for the interactions.

```julia
using PDMPSamplers, LinearAlgebra, ForwardDiff, Statistics

edges = ((1, 2), (1, 3), (2, 3))
function person_loglik(q, x)
    interactions = zeros(eltype(q), 3, 3)
    for (e, (j, k)) in enumerate(edges)
        interactions[j, k] = interactions[k, j] = q[6 + e]
    end
    total = zero(eltype(q))
    for j in 1:3
        field = sum(x[k] * interactions[j, k] for k in 1:3)
        η = [zero(eltype(q)), q[2j - 1] + field, q[2j] + 2field]
        m = maximum(η)
        total += x[j] == 0 ? zero(eltype(q)) : q[2j - 2 + x[j]]
        total -= m + log(sum(exp.(η .- m)))
    end
    total += sum(2q[6 + e] * x[j] * x[k]
                 for (e, (j, k)) in enumerate(edges))
    total
end

function prior_logdensity(q)
    thresholds = q[1:6]
    interactions = q[7:9]
    sum(2t - 4log1p(exp(t)) for t in thresholds) -
        sum(abs2, interactions) / (2 * 0.5^2)
end
```

As in the logistic regression example, we compute the full pseudolikelihood gradient at the anchor once and thereafter only compute the difference between the gradient at the current position and the anchor for the selected participants.
The prior gradient is evaluated exactly.

We also need a bound on these differences for each participant.
For the response categories in this example, each item's conditional log probability has a Hessian with operator norm bounded by 33, so the three terms together have norm bounded by 99.
The remaining linear terms contribute zero curvature.
A weight of 100 therefore gives a conservative upper bound on the magnitude of the change in each person's gradient per unit distance from the anchor.
`TrajectoryResidualEnvelope` combines these weights with the distance to the anchor and the velocity along the trajectory to produce the event-rate bounds.

```julia
anchor = zeros(9)
person_grad(q, i) = ForwardDiff.gradient(z -> person_loglik(z, view(X, i, :)), q)
anchor_likelihood_grad = sum(person_grad(anchor, i) for i in 1:N)

function deterministic!(out, q)
    out .= .-anchor_likelihood_grad .-
           ForwardDiff.gradient(prior_logdensity, q)
end
function residuals!(out, q, subset, anchor)
    fill!(out, 0.0)
    for i in subset
        out .-= person_grad(q, i) .- person_grad(anchor, i)
    end
    out
end

weights = fill(100.0, 1, N)
envelope = TrajectoryResidualEnvelope(weights, anchor)
cv = SubsampledControlVariate(
    deterministic!, residuals!, envelope, anchor, 1;
    deterministic_hvp! = (out, q, v) ->
        mul!(out, -ForwardDiff.hessian(prior_logdensity, q), v)
)
model = PDMPModel(9, cv)
flow = ZigZag(9)
fit = pdmp_sample(model, flow, GridThinningStrategy();
                  x0=anchor, T=300.0, seed=901, progress=false)
(mean = mean(fit), ess = ess(fit))
```

The first-order control variate above samples the posterior conditional on all interactions being included.
The R OMRF envelope also uses a Hessian control variate to reduce the variance further.
We can use the same pseudolikelihood to perform sticky variable selection in Julia using full gradients.

```julia
using ADTypes
function full_logdensity(q)
    prior_logdensity(q) + sum(person_loglik(q, view(X, i, :)) for i in 1:N)
end
posterior = PDMPModel(9, LogDensity(full_logdensity),
                      ADTypes.AutoForwardDiff(), true)
beta = [7, 8, 9]
slab = DenseGaussianSlab(zeros(3), 0.25 * Matrix{Float64}(I, 3, 3), beta)
prior = BetaBernoulliModelPrior(3, 1.0, 4.0)
target = DependentSlabTarget(9, posterior.grad, slab, prior)
sticky_model = PDMPModel(target)
flow = ZigZag(9)
clock = default_aggregate_unstick_clock(slab, prior, flow)
can_stick = BitVector([falses(6); trues(3)])
alg = AggregateSticky(GridThinningStrategy(), clock, can_stick)
sticky_fit = pdmp_sample(sticky_model, flow, alg; T=300.0,
                         seed=901, progress=false)
inclusion_probs(sticky_fit)[beta]
```

::::

## Interpreting the results

For the sticky fits, the posterior inclusion probabilities of the interactions tell us how much posterior probability is assigned to each network edge being present.
The combined subsampling and dependent slab selection workflow is available through the R Stan interface.
For a real questionnaire data set, the usefulness of subsampling depends on the number of participants, the concentration of the posterior around the anchor, and the cost of the per-participant gradients.
The small data set here is intended to illustrate the workflow, and the full-gradient fits provide a reference for checking the subsampled estimates.
