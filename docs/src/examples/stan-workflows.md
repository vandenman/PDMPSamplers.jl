# Stan targets and variable selection

If you have previously used Stan with Hamiltonian Monte Carlo, you can often reuse the same Stan model with PDMPSamplers.
Stan provides the log posterior and its gradients, while PDMPSamplers uses these gradients to simulate the PDMP trajectory.
The following examples show how to use different event-time algorithms and add spike-and-slab variable selection to Stan models in R and Julia.
We start with distributions for which we know what the answer should be, then move on to a logistic regression and a Bayesian two-sample test.

## A multivariate normal: Zig-Zag and two event clocks

Let's start with a bivariate normal target with known mean and covariance.
We use the Zig-Zag sampler twice, with two different algorithms for simulating event times.
The first uses grid thinning, which constructs the bounds on the event rates automatically.
The second uses a user-supplied bound on the curvature of the log density.
The negative log density of a multivariate normal is quadratic, so its gradient and curvature are particularly simple.
Both algorithms target the same distribution.

:::tabs key:language

== R

```r
library(PDMPSamplersR)
model_file <- system.file("stan", "models", "mvnormal.stan",
                          package = "PDMPSamplersR")
mu <- c(1, -1)
Sigma <- matrix(c(1, 0.5, 0.5, 2), 2, 2)
data <- list(N = 2L, mu = mu, sigma = Sigma)

model <- pdmp_model(model_file, data)
flow <- zigzag()
grid <- pdmp_sample(model, flow, grid_thinning_strategy(),
                    T = 10000, seed = 42, show_progress = FALSE)
mean(grid)
cov(grid)
ess(grid)

# An alternative clock with a user-supplied curvature bound.
bounded <- pdmp_sample(model, flow, thinning_strategy(5),
                       T = 10000, seed = 43, show_progress = FALSE)
mean(bounded)
ess(bounded)
```

== Julia

```julia
using PDMPSamplers, BridgeStan, Statistics

stan_code = """
data { int<lower=1> N; vector[N] mu; matrix[N,N] sigma; }
parameters { vector[N] x; }
model { x ~ multi_normal(mu, sigma); }
"""
dir = mktempdir()
model_file = joinpath(dir, "mvnormal.stan")
write(model_file, stan_code)
data = (N=2, mu=[1.0, -1.0], sigma=[1.0 0.5; 0.5 2.0])

model = PDMPModel(model_file, data)
d = model.d
grid = pdmp_sample(model, ZigZag(d), GridThinningStrategy();
                   T=10_000.0, seed=42, progress=false)
mean(grid)
cov(grid)
ess(grid)

bounded = pdmp_sample(model, ZigZag(d),
                      ThinningStrategy(GlobalBounds(5.0, d));
                      T=10_000.0, seed=43, progress=false)
mean(bounded)
ess(bounded)
```

:::

The estimates of the mean and covariance should be close to the values used to construct the target.
In both languages, `ess()` computes the effective sample size from the continuous-time trajectory.
We can use the effective sample sizes from a pilot run to determine the desired simulation time, increasing `T` until the estimates of the parameters of interest are sufficiently precise.
For a larger normal target, replace `mu` and `Sigma` with a vector and a covariance matrix of the desired dimension, and choose a suitable bound if you use the second event-time strategy.

## Independent spike-and-slab prior

Suppose we want to sample from a distribution with three coefficients, each with a spike-and-slab prior, without any data.
The coefficients have independent normal slabs with standard deviation one and means 0.7, 0, and -0.4.
We give the three coefficients respective prior inclusion probabilities of 0.7, 0.3, and 0.5.
As discussed in the [variable selection tutorial](../variable-selection.md), the release rate for the standard Zig-Zag is ``\kappa_i=p_i s_i(0)/(1-p_i)``, where ``s_i(0)`` is the slab density at zero and ``p_i`` the prior inclusion probability.
The Stan model specifies the joint density of the coefficients when they are all included, and the sticky sampler takes care of the spikes at zero.

```@raw html
<p>For Julia, download <a href="../stan/mvnormal.stan" download>the Stan model</a>
to your working directory. The R package already includes this model.</p>
```

:::tabs key:language

== R

```r
library(PDMPSamplersR)
model_file <- system.file("stan", "models", "mvnormal.stan",
                          package = "PDMPSamplersR")
mu <- c(0.7, 0, -0.4)
slab_sd <- c(1, 1, 1)
data <- list(N = 3L, mu = mu, sigma = diag(slab_sd^2))
p <- c(0.7, 0.3, 0.5)

model <- pdmp_model(model_file, data)
kappa <- p / (1 - p) * dnorm(0, mean = mu, sd = slab_sd)
alg <- sticky(grid_thinning_strategy(), kappa)
fit <- pdmp_sample(model, zigzag(), alg,
                   T = 20000, seed = 42, show_progress = FALSE)
inclusion_probs(fit)
mean(fit)
```

== Julia

```julia
using PDMPSamplers, BridgeStan, Distributions, LinearAlgebra, Statistics
μ = [0.7, 0.0, -0.4]
model_file = "mvnormal.stan"
data = (N=3, mu=μ, sigma=Matrix{Float64}(I, 3, 3))
model = PDMPModel(model_file, data)
p = [0.7, 0.3, 0.5]
κ = p ./ (1 .- p) .* [pdf(Normal(μ[i], 1), 0) for i in 1:3]
fit = pdmp_sample(model, ZigZag(3),
                  Sticky(GridThinningStrategy(), κ);
                  T=20_000.0, seed=42, progress=false)
inclusion_probs(fit)
mean(fit)
```

:::

The estimated inclusion probabilities should be close to the specified prior probabilities, since we are sampling from the prior in this example.
The posterior mean of a coefficient in the presence of the spike includes the periods when that coefficient is zero.

### Beta-binomial inclusion with independent slabs

In the previous example, the probability of including a given coefficient was fixed.
An alternative is to let all three coefficients share an unknown inclusion probability ``p\sim\operatorname{Beta}(1,1)``, with independent Bernoulli inclusion indicators given ``p``.
After integrating out ``p``, the number of included predictors has a beta-binomial distribution, and the sampler accounts for the dependence of the release rates on the current model size.
For our prior-only example, the four possible model sizes (zero through three) each have prior probability one quarter.

:::tabs key:language

== R

```r
library(PDMPSamplersR)
model_file <- system.file("stan", "models", "mvnormal.stan",
                          package = "PDMPSamplersR")
mu <- c(0.7, 0, -0.4)
data <- list(N = 3L, mu = mu, sigma = diag(3))
model <- pdmp_model(model_file, data)
alg <- sticky(grid_thinning_strategy(),
              model_prior = betabernoulli(1, 1),
              slab_density_at_zero = dnorm(0, mu, 1))
fit <- pdmp_sample(model, zigzag(), alg,
                   T = 20000, seed = 43, show_progress = FALSE)
inclusion_probs(fit)
draws <- discretize(fit, dt = 1)
table(rowSums(draws != 0)) / nrow(draws)
```

== Julia

```julia
using PDMPSamplers, BridgeStan, Distributions, LinearAlgebra
μ = [0.7, 0.0, -0.4]
model_file = "mvnormal.stan"
data = (N=3, mu=μ, sigma=Matrix{Float64}(I, 3, 3))
model = PDMPModel(model_file, data)
mpdfs = [pdf(Normal(μ[i], 1), 0) for i in 1:3]
κ = BetaBernoulliKappa(1.0, 1.0, mpdfs, trues(3))
fit = pdmp_sample(model, ZigZag(3),
                  Sticky(GridThinningStrategy(), κ, trues(3));
                  T=20_000.0, seed=43, progress=false)
inclusion_probs(fit)
draws = Matrix(PDMPDiscretize(fit, 1.0))
[count(==(k), vec(sum(draws .!= 0; dims=2))) / size(draws, 1) for k in 0:3]
```

:::

## Correlated slab and beta-binomial model prior

We can also let the coefficients have a correlated Gaussian slab, in addition to dependence between the inclusion indicators.
For this example, we use two coefficients with prior inclusion probability ``p\sim\operatorname{Beta}(1,2)`` and a joint Gaussian slab with covariance 0.35 between the coefficients.
The [dependent slab guide](../dependent-slabs.md) explains why the release rates and prior gradient need to change with the set of included coefficients in this setting.
In R, we can specify the coefficients in the slab by their Stan parameter names, while the Julia example demonstrates the same target using a manually specified gradient.

:::tabs key:language

== R

```r
library(PDMPSamplersR)
model_file <- system.file("stan", "models", "mvnormal.stan",
                          package = "PDMPSamplersR")
mu <- c(0.4, -0.2)
Sigma <- matrix(c(1, 0.35, 0.35, 1.4), 2, 2)
data <- list(N = 2L, mu = mu, sigma = Sigma)
slab <- dense_gaussian_slab(mu, Sigma, coef = c("x.1", "x.2"))

model <- pdmp_model(model_file, data)
alg <- aggregate_sticky(grid_thinning_strategy(), betabernoulli(1, 2),
                        slab, can_stick = c(TRUE, TRUE))
fit <- pdmp_sample(model, zigzag(), alg,
                   T = 20000, seed = 42, show_progress = FALSE)
inclusion_probs(fit)
draws <- discretize(fit, dt = 1)
table(rowSums(draws != 0)) / nrow(draws)  # posterior model-size probabilities
```

== Julia

```julia
using PDMPSamplers, LinearAlgebra, Statistics

μ = [0.4, -0.2]
Σ = [1.0 0.35; 0.35 1.4]
Q = inv(Σ)
slab = DenseGaussianSlab(μ, Σ, [1, 2])
prior = BetaBernoulliModelPrior(2, 1.0, 2.0)
function neggrad!(out, x)
    mul!(out, Q, x - μ)
end
target = DependentSlabTarget(2, neggrad!, slab, prior)
model = PDMPModel(target)
flow = ZigZag(2)
clock = default_aggregate_unstick_clock(slab, prior, flow)
alg = AggregateSticky(GridThinningStrategy(), clock, trues(2))
fit = pdmp_sample(model, flow, alg; T=20_000.0,
                  seed=42, progress=false)
inclusion_probs(fit)
draws = Matrix(PDMPDiscretize(fit, 1.0))
[count(==(k), vec(sum(draws .!= 0; dims=2))) / size(draws, 1) for k in 0:2]
```

:::

The estimates of the model-size probabilities illustrate how the beta-binomial prior distributes probability across models of different sizes.
The same approach applies when we add a likelihood to the model.

## Logistic regression with variable selection

Let's now turn to a statistical model for observed data.
We use a logistic regression with 60 binary observations and four predictors, where the probability of observing a one is

```math
\Pr(y_i=1\mid\alpha,\beta)=\frac{1}{1+\exp[-(\alpha+x_i^\top\beta)]}.
```

We assign the four regression coefficients independent spike-and-slab priors with prior inclusion probabilities 0.5 and normal slabs with mean zero and standard deviation 10.
The intercept ``\alpha`` has the same normal prior and is always included, which we specify by setting its ``\kappa`` to infinity.
Both languages use the same simulated data and Stan model.

```@raw html
<p>Download <a href="../stan/logistic_regression.stan" download>the Stan model</a>
and <a href="../stan/logistic_regression_data.json" download>the data</a> to your
working directory.</p>
```

:::tabs key:language

== R

```r
library(PDMPSamplersR)
model_file <- "logistic_regression.stan"
data_file <- "logistic_regression_data.json"

model <- pdmp_model(model_file, data_file)
kappa <- c(Inf, rep(dnorm(0, 0, 10), 4))
alg <- sticky(grid_thinning_strategy(), kappa)
fit <- pdmp_sample(model, zigzag(), alg,
                   T = 20000, seed = 42, show_progress = FALSE)
cbind(mean = mean(fit), inclusion = inclusion_probs(fit))
```

== Julia

```julia
using PDMPSamplers, BridgeStan, Distributions, Statistics
model_file = "logistic_regression.stan"
data_file = "logistic_regression_data.json"
model = PDMPModel(model_file, data_file)
@assert model.d == 5
κ = [Inf; fill(pdf(Normal(0, 10), 0), 4)]
alg = Sticky(GridThinningStrategy(), κ, BitVector([false; trues(4)]))
fit = pdmp_sample(model, ZigZag(5), alg; T=20_000.0,
                  seed=42, progress=false)
hcat(mean(fit), inclusion_probs(fit))
```

:::

The posterior inclusion probabilities quantify the evidence for including each predictor given the data and the specified priors.

## A Bayesian two-sample test

As another application of sticky samplers, suppose we have observations from two groups and we want to test the hypothesis that their means differ.
We assume normal distributions with a common standard deviation ``\sigma`` and means ``\mu_1=\mu-\delta\sigma/2`` and ``\mu_2=\mu+\delta\sigma/2``, where ``\delta`` is the standardized difference between the means.
We use a Cauchy slab with location zero and scale one for ``\delta``, together with a spike at zero for the null hypothesis.
The grand mean and residual standard deviation remain active.

A sticky sampler allows us to estimate the posterior probability of the null and alternative models from the fraction of time ``\delta`` is equal to zero or away from zero.
If ``p_0`` is the prior probability of the alternative hypothesis and ``p_1`` its posterior probability, then the Bayes factor in favor of the alternative is

```math
\operatorname{BF}_{10}=\frac{p_1/(1-p_1)}{p_0/(1-p_0)}.
```

In the example below, we assume equal prior probabilities for the null and alternative hypotheses, so the Bayes factor is simply the posterior inclusion odds of ``\delta``.

```@raw html
<p>Download <a href="../stan/ttest.stan" download>the Stan model</a>
and <a href="../stan/ttest_data.json" download>the data</a> to your
working directory.</p>
```

:::tabs key:language

== R

```r
library(PDMPSamplersR)
model_file <- "ttest.stan"
data_file <- "ttest_data.json"

model <- pdmp_model(model_file, data_file)
kappa <- c(Inf, dcauchy(0, 0, 1), Inf)
alg <- sticky(grid_thinning_strategy(), kappa)
fit <- pdmp_sample(model, zigzag(), alg,
                   T = 100000, seed = 42, show_progress = FALSE)
p_delta <- inclusion_probs(fit)[2]
bayes_factor <- p_delta / (1 - p_delta)
bayes_factor
```

== Julia

```julia
using PDMPSamplers, BridgeStan, Distributions
model_file = "ttest.stan"
data_file = "ttest_data.json"
model = PDMPModel(model_file, data_file)
@assert model.d == 3  # mu, delta, log(sigma) on the unconstrained scale
κ = [Inf, pdf(Cauchy(0, 1), 0), Inf]
alg = Sticky(GridThinningStrategy(), κ, BitVector([false, true, false]))
fit = pdmp_sample(model, ZigZag(3), alg; T=100_000.0,
                  seed=42, progress=false)
p_delta = inclusion_probs(fit)[2]
bayes_factor = p_delta / (1 - p_delta)
```

:::

We can compare the estimate with the Bayes factor from the R package BayesFactor, using the same scale of the effect size prior.

```r
data <- jsonlite::fromJSON(data_file)
analytic <- BayesFactor::ttestBF(x = data$x, y = data$y, rscale = 1)
c(PDMP = bayes_factor,
  analytic = BayesFactor::extractBF(analytic, onlybf = TRUE))
```

## Saving the result

The output contains the continuous-time trajectory of the sampler, which we can save to a file and use later to compute posterior summaries.
R stores the event data in the result by default, so we can use `saveRDS()` and `readRDS()`.
If you used `materialize = FALSE`, the result refers to a live Julia object, and you need to call `materialize()` before saving it to disk.
In Julia, we can serialize a `PDMPChains` object and load it in a compatible Julia environment.

:::tabs key:language

== R

```r
saveRDS(fit, "fit.rds")
restored <- readRDS("fit.rds")
mean(restored)

# If the result was sampled with materialize = FALSE:
# fit <- materialize(fit)
# saveRDS(fit, "fit.rds")
```

== Julia

```julia
using Serialization, Statistics
serialize("fit.jls", fit)
restored = deserialize("fit.jls")
mean(restored)
```

:::
