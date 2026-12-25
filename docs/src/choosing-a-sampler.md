# Choosing a sampler

If you have used MCMC before, you may be familiar with choosing a sampler and perhaps tuning its step size, proposal distribution, or mass matrix.
With PDMPs, we choose the dynamics, which determine how the particle moves through parameter space, and the event-time algorithm used to simulate the random events that interrupt its motion.
We can also choose how the gradient of the log posterior is evaluated, for example by using a subsample of the data.

For most models, `GridThinningStrategy()` in Julia or `grid_thinning_strategy()` in R is a good default for the event-time algorithm.
In our experience, the Adaptive Boomerang tends to perform best when it learns a good reference distribution for the posterior during warmup.
We therefore recommend starting with the Adaptive Boomerang for most models and allowing sufficient time for adaptation.
The Zig-Zag can be particularly attractive when individual partial derivatives are much cheaper to compute than the full gradient.

## Dynamics

Recall from [What are PDMPs?](what-are-pdmps.md) that the Zig-Zag and Bouncy Particle samplers move in straight lines between events, whereas the Boomerang sampler follows elliptical trajectories.
The three dynamics use the gradients of the same target posterior, but they can differ considerably in how often the particle needs to change direction and how efficiently it explores the parameter space.

| Dynamics | Motion between events | Useful property |
| --- | --- | --- |
| Zig-Zag | Straight lines, with individual velocity components flipping at events | Can exploit cheap partial derivatives |
| Bouncy Particle | Straight lines, with reflection of the velocity at events | Rotation-invariant dynamics |
| Boomerang | Elliptical trajectories around a Gaussian reference | Few reflections when the reference matches the posterior well |
| Adaptive Boomerang | As Boomerang, with a reference learned during warmup | Learns posterior location, scale and potentially correlations during warmup |

### Boomerang

Suppose we want to sample from a posterior that is approximately Gaussian.
The Boomerang sampler uses a Gaussian reference distribution, written as ``\mathcal{N}(\mu,\Gamma^{-1})``, where ``\mu`` is the mean and ``\Gamma`` is the precision matrix.
If the target posterior equals the reference distribution exactly, the elliptical dynamics preserve that distribution, and there are no reflection events (velocity refreshments can still occur).
In general, the closer the reference distribution is to the target, the less frequently the sampler needs to reflect and evaluate gradients [Bierkens2020](@cite).

There is a slight problem, of course, because when we start sampling we typically don't know the mean or covariance of the posterior.
`AdaptiveBoomerang` in Julia and `adaptive_boomerang()` in R estimate the reference distribution during warmup, much like learning a mass matrix during the warmup of Hamiltonian Monte Carlo.
The reference is then fixed for the main run.

To illustrate this, let's sample from a 10-dimensional normal distribution with mean two in each dimension and covariance ``\Sigma_{ij}=0.9^{|i-j|}``.
The correlations between neighboring parameters are quite strong, so using a reference that can account for these correlations may be advantageous.

:::tabs key:language

== Julia

```@example choose
using PDMPSamplers, Distributions, LinearAlgebra, ADTypes
import ForwardDiff

# A strongly correlated 10-dimensional normal with mean 2
d = 10
Σ = [0.9^abs(i - j) for i in 1:d, j in 1:d]
target = MvNormal(fill(2.0, d), Σ)
model = PDMPModel(d, LogDensity(x -> logpdf(target, x)), ADTypes.AutoForwardDiff(), true)

flow = AdaptiveBoomerang(d; scheme=:fullrank)       # dense precision, O(d³) per update
# flow = AdaptiveBoomerang(d)                       # diagonal precision
# flow = AdaptiveBoomerang(d; scheme=:lowrank, rank=5)

# Specify the warmup time with t_warmup.
chains = pdmp_sample(model, flow, GridThinningStrategy(); T=10_000.0, t_warmup=1_000.0, progress=false)
round.(mean(chains); digits=2)
```

== R

```r
library(PDMPSamplersR)

# A strongly correlated 10-dimensional normal with mean 2
d <- 10L
Sigma <- outer(seq_len(d), seq_len(d), function(i, j) 0.9^abs(i - j))
precision <- solve(Sigma)
mu <- rep(2, d)
neg_gradient <- function(x) drop(precision %*% (x - mu))

model <- pdmp_model(d, neg_gradient, function(x) precision)
flow <- adaptive_boomerang(d, scheme = "fullrank")
# flow <- adaptive_boomerang(d)  # diagonal precision
alg <- grid_thinning_strategy()

result <- pdmp_sample(model, flow, alg, T = 10000, t_warmup = 1000,
                      seed = 42, show_progress = FALSE)
round(mean(result), digits = 2)
```

:::

The estimates should be close to two for all ten parameters.
The example uses a full-rank reference covariance, which allows the reference to account for correlations between the parameters.
You can also try diagonal adaptation in both languages and low-rank adaptation in Julia.
A diagonal reference is relatively cheap to estimate and update, while the full-rank scheme can represent arbitrary correlations but is more expensive, especially as the number of parameters increases.
The low-rank scheme can be a useful compromise when a small number of directions account for much of the dependence between parameters.

To compare the schemes in practice, run them on the same model and compare the effective sample size for the parameters of interest relative to the runtime, including warmup if it is substantial.
A sampler that travels quickly through continuous PDMP time can still be computationally expensive if each event requires many gradient evaluations.

### Zig-Zag

At each reflection event in the Zig-Zag sampler, a single element of the velocity changes sign.
In the standard Zig-Zag, all velocity components have absolute magnitude one, which can be inconvenient when some parameters have much larger posterior standard deviations than others.
For example, the sampler can traverse a narrow posterior region very frequently while taking a long time to traverse a wide one.
We can rescale the velocities using `PreconditionedZigZag(d; scale=σ)` in Julia or `preconditioned_zigzag()` with an appropriate diagonal covariance in R, where the scale vector in Julia can be set using rough estimates of the posterior standard deviations.

A particular advantage of the Zig-Zag is that its reflection rate for one coordinate depends on the partial derivative for that coordinate.
If the model has many parameters but each parameter depends on only a few others, computing a single partial derivative can be much cheaper than computing the full gradient.
In Julia, `CoordinateWiseGradient` with `ThinningStrategy` allows us to exploit this when suitable bounds are available.
The usual full-gradient interface can also be used with the Zig-Zag.

### Bouncy Particle

The Bouncy Particle sampler changes the entire velocity vector at a reflection event.
Unlike the standard Zig-Zag, there is no preferred coordinate direction, so a rotation of the parameter space leaves the form of the dynamics unchanged.
The sampler also refreshes the velocity at random times to help explore the full parameter space.
The refreshment rate is set using `BouncyParticle(d, λref)` in Julia or the `refresh_rate` argument of `bouncy_particle()` in R.
Just like the Zig-Zag, the Bouncy Particle can be preconditioned to account for different scales of the parameters.

## Poisson-time strategy

For each reflection event, we need to sample a waiting time from the rate function along the deterministic trajectory of the particle.
We can do this using *Poisson thinning*, in which we sample candidate event times from an upper bound on the rate function and accept each candidate with a probability given by the actual rate divided by the bound.
The closer the bound is to the true rate, the fewer candidates are rejected.

`GridThinningStrategy()` constructs bounds using gradient and curvature evaluations on a grid along the trajectory.
With a model that provides a Hessian-vector product, the strategy can use that to evaluate directional curvature.
Otherwise, it estimates curvature from gradient evaluations.
It works with the usual model interfaces, including Stan, Turing.jl and brms.
The grid size and maximum time horizon are configurable, but the default settings are a reasonable starting point.
As with other thinning algorithms, the required upper bounds must dominate the actual rates for the method to simulate the intended process.

For models where we can derive a good bound analytically, `ThinningStrategy(GlobalBounds(c, d))` or `ThinningStrategy(LocalBounds(c))` in Julia lets us supply the bound information ourselves.
R exposes a curvature bound through `thinning_strategy(c0)`.
The [worked Stan examples](examples/stan-workflows.md) show how we can use both approaches with the same model.

For variable selection we wrap the event-time strategy with `Sticky` or `AggregateSticky` in Julia, or `sticky()` and `aggregate_sticky()` in R.
This adds the stick and unstick events required for spike-and-slab priors, alongside the reflection and refreshment events of the chosen dynamics.
See [Variable selection](variable-selection.md) for independent slabs and [Dependent slab priors](dependent-slabs.md) for joint Gaussian slabs.

## When to use subsampling

If the number of observations is large, evaluating the full likelihood gradient at each candidate event can become expensive.
For suitable models, control-variate subsampling replaces this gradient with an unbiased estimate based on a small batch of observations, using a reference point (the anchor) to reduce its variance.
The event mechanism must use valid bounds for the possible subsamples in order to target the same posterior as the full-gradient sampler.

Subsampling is especially attractive when the gradient is a sum of many inexpensive contributions and the posterior is concentrated around the anchor.
For smaller data sets or diffuse posteriors, the extra preprocessing and rejected event proposals may outweigh the savings from subsampling.
The [subsampling tutorial](subsampling.md) illustrates the method with logistic regression in Julia and R.
