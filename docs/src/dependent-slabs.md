# Dependent slab priors

In the [variable selection](variable-selection.md) tutorial, we assumed that the regression coefficients have independent spike-and-slab priors.
Sometimes it makes sense to specify a joint prior on the coefficients, for example when we expect the effects of two related predictors to be similar.
PDMPSamplers supports this through dependent Gaussian slab priors, which can be combined with independent or dependent priors on the inclusion indicators.

## Specifying the prior

Suppose we have two regression coefficients, with a bivariate normal slab.
When both predictors are included, the prior on the regression coefficients is

```math
\begin{pmatrix}\beta_1\\\beta_2\end{pmatrix}\mid \gamma_1=\gamma_2=1
\sim \mathcal{N}\left(\begin{pmatrix}0\\0\end{pmatrix},
\begin{pmatrix}1&\rho\\\rho&1\end{pmatrix}\right).
```

If ``\rho>0``, there is a priori dependence between the signs and magnitudes of the two effects.
When only the first predictor is included, the sampler uses the marginal prior ``\beta_1\sim\mathcal{N}(0,1)`` and holds ``\beta_2`` at zero.
More generally, let ``A`` denote the set of included predictors and let ``\mu`` and ``\Sigma`` be the mean and covariance of the Gaussian slab for the full model.
The prior for the coefficients in the current model is

```math
\beta_A\mid A \sim \mathcal{N}(\mu_A,\Sigma_{AA}),\qquad \beta_j=0\quad (j\notin A).
```

Here ``\mu_A`` and ``\Sigma_{AA}`` select the elements of the mean and covariance corresponding to the included predictors.
The likelihood is evaluated using the full vector of coefficients, with excluded coefficients set to zero as usual.

Dependence between the regression coefficients and dependence between the inclusion indicators are separate choices.
For example, we could assign each predictor an independent probability of inclusion of 0.3, even though its coefficient is drawn from a correlated slab when included.
Alternatively, we can assign a common inclusion probability ``p\sim\operatorname{Beta}(a,b)`` and let the inclusion indicators be independent Bernoulli random variables conditional on ``p``.
After integrating out ``p``, the number of included predictors has a beta-binomial prior distribution.
This allows the probability of including a predictor to depend on how many other predictors are included.

## How the sticky sampler works

The mechanics of sticking and unsticking are similar to those for independent slabs.
Whenever a selectable coefficient reaches zero, it sticks there and is excluded from the model.
The sampler needs to take into account two things when it moves between models with dependent slabs.

First, the gradient of the log posterior for the remaining coefficients changes because the marginal slab changes with the set of included predictors.
For example, when both coefficients are active, the slab gradient involves the inverse of the full covariance matrix, whereas when only one coefficient is active its slab gradient involves just its marginal variance.
The software takes care of this by adjusting the gradient of the full model whenever a coefficient sticks or unsticks.

Second, the rate at which an excluded coefficient is released depends on the current values of the included coefficients.
For independent slabs, it sufficed to use the slab density of that coefficient at zero together with its prior inclusion odds.
For dependent slabs, the corresponding quantity for releasing coefficient ``j`` is

```math
\kappa_j(A,\beta_A)=\underbrace{\frac{\Pr(A\cup\{j\})}{\Pr(A)}}_{\text{Prior model odds}}\times\underbrace{p(\beta_j=0\mid\beta_A)}_{\text{Conditional slab density}}.
```

The conditional density is obtained from the full Gaussian slab.
In our bivariate example, if the first coefficient is already active, the conditional slab for the second coefficient is ``\mathcal{N}(\rho\beta_1,1-\rho^2)``, and we evaluate this density at zero.
As the first coefficient moves, this density changes, and thus so does the release rate.
For the standard Zig-Zag, the release rate is ``\kappa_j(A,\beta_A)`` because the stored speed is one.
For other dynamics the rate also accounts for the velocity law.

Since the release rates can change continuously as other coefficients move, the sampler needs a strategy that simulates these time-varying rates.
`AggregateSticky` in Julia and `aggregate_sticky()` in R provide this functionality.
They compute the total release rate and select which coefficient to release when a release event occurs.

## Example

Let's consider a linear regression with two selectable coefficients ``\beta_1`` and ``\beta_2`` and one coefficient ``\alpha`` that is always included.
The three columns of the design matrix correspond to the coefficients in this order, and we assume a known residual standard deviation of one.
We specify a bivariate Gaussian slab for the two selectable coefficients, with prior inclusion probabilities of 0.3 each, and a standard normal prior for ``\alpha``.

The example specifies the negative gradient of the full posterior, including the joint Gaussian slab as if both coefficients were included.
In Julia, `DependentSlabTarget` combines that gradient with the slab and model prior and `default_aggregate_unstick_clock` selects the release clock for the chosen flow.
In R, the same information is supplied through `pdmp_model()` and `aggregate_sticky()`.
The Boolean mask `can_stick` refers to all three coefficients, while the prior on the inclusion indicators refers only to the two selectable coefficients.

:::tabs key:language

== Julia

```@example dependent-slabs
using PDMPSamplers, LinearAlgebra
d = 3
beta = [1, 2]
X = [1.0 0.2 0.5; -0.3 1.1 0.4; 0.7 -0.6 1.0]
y = [0.4, -0.2, 0.8]

slab_cov = [1.0 0.35; 0.35 1.4]
slab_precision = inv(slab_cov)
slab = DenseGaussianSlab(zeros(2), slab_cov, beta)
model_prior = BernoulliModelPrior([0.3, 0.3])

# Negative gradient of the full, all-active posterior.
function posterior_neggrad!(out, x)
    mul!(out, X', X * x - y)                 # likelihood
    out[3] += x[3]                           # nuisance N(0, 1) prior
    out[beta] .+= slab_precision * x[beta]   # coherent all-active slab
    return out
end

target = DependentSlabTarget(d, posterior_neggrad!, slab, model_prior)
model = PDMPModel(target)
flow = ZigZag(d)

# This is a full-state mask. Coordinate 3 is nuisance and cannot freeze.
can_stick = BitVector([true, true, false])
clock = default_aggregate_unstick_clock(slab, model_prior, flow)
alg = AggregateSticky(GridThinningStrategy(), clock, can_stick)

chains = pdmp_sample(model, flow, alg;
                     x0=[0.1, -0.1, 0.0], theta0=[1.0, -1.0, 1.0],
                     T=100.0, seed=42, progress=false)

# Posterior inclusion probabilities of the beta coefficients
inclusion_probs(chains)[beta]
```

== R

```r
library(PDMPSamplersR)
d <- 3L
beta <- c(1L, 2L)
X <- rbind(c(1, 0.2, 0.5), c(-0.3, 1.1, 0.4), c(0.7, -0.6, 1))
y <- c(0.4, -0.2, 0.8)

slab_cov <- matrix(c(1, 0.35, 0.35, 1.4), 2, 2)
slab_precision <- solve(slab_cov)
slab <- dense_gaussian_slab(c(0, 0), slab_cov, coef = beta)

# Negative gradient of the full, all-active posterior.
posterior_neggrad <- function(x) {
  out <- drop(crossprod(X, X %*% x - y))
  out[3] <- out[3] + x[3]
  out[beta] <- out[beta] + drop(slab_precision %*% x[beta])
  out
}
H <- crossprod(X)
H[3, 3] <- H[3, 3] + 1
H[beta, beta] <- H[beta, beta] + slab_precision

model <- pdmp_model(d, posterior_neggrad, function(x) H)
flow <- zigzag(d)
model_prior <- bernoulli(c(0.3, 0.3))

# This is a full-state mask. Coordinate 3 is nuisance and cannot freeze.
can_stick <- c(TRUE, TRUE, FALSE)
alg <- aggregate_sticky(grid_thinning_strategy(), model_prior, slab, can_stick)

result <- pdmp_sample(model, flow, alg,
                      x0 = c(0.1, -0.1, 0), theta0 = c(1, -1, 1),
                      T = 100, seed = 42, show_progress = FALSE)
inclusion_probs(result)[beta]
```

:::

The first two posterior inclusion probabilities tell us how much of the main run each selectable coefficient spent away from zero.
We can also inspect the sequence of models visited by discretizing the path at regular times.

:::tabs key:language

== Julia

```@example dependent-slabs
draws = Matrix(PDMPDiscretize(chains, 1.0))
active = draws[:, beta] .!= 0     # active[n, j]: beta coefficient j is in the model at draw n
active[1:5, :]
```

== R

```r
draws <- discretize(result, dt = 1)
active <- draws[, beta, drop = FALSE] != 0
active[1:5, ]
```

:::

As in the independent-slab example, the rows of `active` identify the predictors included at each discretized time point.
The important difference is that the sampler automatically adjusts the release rates and prior gradient as the set of included coefficients changes.
The full posterior gradient must include the same joint slab distribution that was specified to the sampler, so that the software can replace that contribution with the marginal slab for the currently included coefficients.

For an application with a more realistic statistical model, see the [random-intercept cross-lagged panel model](examples/riclpm.md).

## Selecting coefficients

The slab mean, covariance and inclusion probabilities refer to the coefficients listed in the slab specification, in the same order.
The `can_stick` mask has one entry for every parameter in the full model, including nuisance parameters, and can select any subset of the slab coefficients.
For a Stan model in R, the slab coordinates and `can_stick` can also be supplied by parameter name.
Use `stan_parameter_mapping()` to inspect the names and indices of the unconstrained parameters, or `param_unc_names()` from BridgeStan in Julia.

## Supported dynamics and prior distributions

The dynamics listed below differ in how a frozen coefficient is released.
The stored-velocity rule applies to dynamics with independent velocity components, while the boundary proposal rule accommodates correlated velocity components.

| Dynamics | Aggregate sticky support | Release velocity |
| --- | --- | --- |
| `ZigZag` | supported | stored velocity |
| `BouncyParticle` | supported | stored velocity |
| `Boomerang`, `MutableBoomerang`, and `AdaptiveBoomerang` with a diagonal covariance | supported | stored velocity |
| `Boomerang`-family dynamics with a dense or low-rank covariance | supported | boundary proposal |
| Identity- or diagonal-preconditioned `ZigZag` and `BouncyParticle` | supported | stored velocity |
| Identity- or diagonal-preconditioned Boomerang-family dynamics | supported | as the underlying Boomerang |
| Dense-preconditioned `ZigZag` and `BouncyParticle` | supported | boundary proposal |

The two release mechanisms work as follows.

- **Stored velocity.** When a coefficient freezes, its velocity is stored.
  The coefficient is released using the currently stored velocity, and the release rate is proportional to its absolute magnitude.
- **Boundary proposal.** For dynamics with correlated velocities, a frozen coefficient is released with a velocity drawn from the boundary law of the flow.
  The release rate uses the corresponding expected speed.

The sampler automatically chooses an appropriate release clock from the slab and dynamics.
For readers interested in the implementation, the available clocks are listed below.

::: details Release clocks

| Clock | Supported dynamics | Notes |
| --- | --- | --- |
| `SummedRateClock` | all supported dynamics/providers | Uses numerical integration for time-varying rates. |
| `LinearGaussianAggregateClock` | linear dynamics with fixed-covariance Gaussian slabs | Accelerated clock with the general clock as fallback. |
| `ExponentialSumAggregateClock` | linear dynamics with log-linear independent Gaussian scales | Accelerated clock with the general clock as fallback. |
| `HarmonicLogLinearAggregateClock` | Boomerang-family flows (also diagonally preconditioned) with log-linear Gaussian scale slabs | Certified piecewise-constant thinning bound on finite horizons, with the general clock used on infinite horizons. |

Every accelerated clock falls back to `SummedRateClock` for dynamics for which it has no specialized method.

:::

The package supports dense Gaussian slabs, exchangeable Gaussian slabs with a common mean and covariance of the form ``uI+v\mathbf{1}\mathbf{1}^\top``, and Gaussian slabs with standard deviations that depend on other parameters through a log-linear model.
Their Julia constructors are `DenseGaussianSlab`, `ExchangeableGaussianSlab`, and `LogLinearGaussianScaleSlab`, respectively.
The corresponding R constructors are `dense_gaussian_slab()`, `exchangeable_gaussian_slab()`, and `loglinear_gaussian_scale_slab()`.
