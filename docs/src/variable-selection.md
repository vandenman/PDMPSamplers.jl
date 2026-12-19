# Variable selection with sticky samplers

This page explains variable selection within PDMPs.
Throughout, we use linear regression as an example.

In Bayesian inference, variable selection is often carried out using spike-and-slab priors:
```math
\beta \mid \gamma \sim (1 - \gamma)\underbrace{\delta_0}_{\text{Spike}} + \gamma\underbrace{\Pi_{\mathrm{slab}}}_{\text{Slab}}
```
The prior on ``\beta`` is a mixture of two distributions.
Either it is exactly zero, the spike ``\delta_0``, or it is nonzero and drawn from the slab distribution ``\Pi_{\mathrm{slab}}``.
The slab can, in principle, be any distribution.
The inclusion indicator, ``\gamma``, indicates if a variable is included (1) or excluded (0).
The prior on ``\gamma`` represents the a priori probability that a predictor is included or excluded.
The sampler explores the joint posterior over ``\beta`` and ``\gamma``, i.e., both which coefficients are nonzero and what their values are.

## How sticky samplers work

A sticky PDMP moves like an ordinary PDMP but introduces two additional events.
*stick* events and *unstick* events.
At a stick event, a parameter moves to zero exactly and remains there.
The usual PDMP trajectory no longer updates this parameter.
At an unstick event, a parameter that was previously stuck at zero starts to move again according to the PDMP dynamics.
Both are associated with a time until they occur.
For the stick events, we compute for each parameter that is allowed to stick to zero, the time it takes to move exactly to zero.
For example, for the ZigZag and Bouncy Particle, this is for each coordinate
```math
\tau_{\text{stick}} = \begin{cases}
    & Inf \quad \text{if} θ * x \geq 0 \\
    &-x / θ \quad \text{otherwise}
    \end{cases}
```
That coefficient then *sticks* at zero, and while it is stuck the model excludes it.
For the Zig-Zag and Bouncy Particle samplers, the incoming velocity is stored and the actual velocity is set to zero. When the coefficient is released it continues with its stored velocity.
The exponential release clock has rate ``\kappa_i |\theta_i^{\mathrm{stored}}|``, where ``\theta_i^{\mathrm{stored}}`` is the velocity stored for the frozen coordinate [Bierkens2023](@cite).
For independent priors,
```math
\kappa_i = \frac{p_i}{1 - p_i}\, \pi_i(0),
```
where ``p_i`` is the prior inclusion probability of coefficient ``i`` and
``\pi_i(0)`` is the slab density at zero.
For the standard Zig-Zag, the stored speed is always 1, so the release rate simplifies to ``\kappa_i``.
For the Bouncy Particle sampler, a refreshment while the coefficient is stuck can change the magnitude of the stored velocity while preserving its sign. The release clock is then rescheduled using the new stored speed.

Note that unlike in, say, reversible-jump MCMC, there are no specific between-model proposal distributions.
Rather, the sampler moves between models using the same dynamics used to explore the within-model posterior, and freezes and releases coefficients along the way.

## Data

Suppose there are six predictors, three of which have an effect.

```@example vs
using PDMPSamplers, Distributions, LinearAlgebra, Random

Random.seed!(2025)
n, d = 200, 6
X = randn(n, d)
β_true = [1.0, -0.8, 0.0, 0.0, 0.4, 0.0]
y = X * β_true + randn(n)
nothing # hide
```

## Model

The residual variance is fixed at 1 for simplicity.
Each coefficient has slab ``\mathcal{N}(0, \tau^2)`` with ``\tau = 1`` and prior
inclusion probability ``0.5``.

The sampler needs the negative gradient of the log posterior *with every
coefficient included*: the likelihood times the slab densities. It handles
the spike itself. `GridThinningStrategy` also uses a Hessian-vector product.

```@example vs
τ = 1.0
p = fill(0.5, d)

XtX, Xty = X' * X, X' * y
H = XtX + I / τ^2                  # negative Hessian of the log posterior

# while these are handwritten, in practice using Stan or brms is advised
neg_gradient!(out, β) = (out .= H * β .- Xty; out)
neg_hvp!(out, β, v)   = mul!(out, H, v)

model = PDMPModel(d, FullGradient(neg_gradient!), neg_hvp!)
nothing # hide
```

## Sampler

Wrap any Poisson-time strategy in `Sticky` and pass the sticky rate parameters:

```@example vs
κ = p ./ (1 .- p) .* pdf(Normal(0, τ), 0.0)
alg = Sticky(GridThinningStrategy(), κ)
flow = ZigZag(d)

chains = pdmp_sample(zeros(d), flow, model, alg, 0.0, 20_000.0; progress=false)
nothing # hide
```

`Sticky(alg, κ)` lets every coordinate with finite ``\kappa_i`` stick.
To keep a coefficient always in the model (e.g., the intercept), set its ``\kappa_i`` to `Inf`, or pass a mask as the third argument: `Sticky(alg, κ, can_stick)`. There is no benefit to passing the mask versus setting elements of ``\kappa`` to `Inf`, but sometimes one is more practical than the other.

## Posterior inclusion probabilities

The posterior inclusion probability of a coefficient is estimated by the fraction of time it spent away from zero.
The function `inclusion_probs` computes this:

```@example vs
round.(inclusion_probs(chains); digits=3)
```

Coefficients 1, 2 and 5 are almost always included.
The others are included only part of the time.
The posterior mean averages over the models, so the zeros pull it toward zero.
We can divide by the inclusion probability to get the mean of the coefficient when it is in the model:

```@example vs
model_averaged = mean(chains)
conditional    = model_averaged ./ inclusion_probs(chains)
round.([model_averaged conditional]; digits=3)
```

## Reading the path

The result is a continuous path.
To get draws at regular times, for plotting or for code that expects samples, we can discretize it:

```@example vs
samples = Matrix(PDMPDiscretize(chains, 1.0))   # one row per time unit
size(samples)
```

A coefficient that is exactly zero in a row is excluded from the model at that time.
By tabulating the rows we can estimate the posterior probabilities of each visited model:

```@example vs
models = [Tuple(Int.(row .!= 0)) for row in eachrow(samples)]
counts = Dict{eltype(models),Int}()
for m in models
    counts[m] = get(counts, m, 0) + 1
end
top = sort(collect(counts); by=last, rev=true)[1:4]
[(model=m, prob=round(c / length(models); digits=3)) for (m, c) in top]
```

The returned statistics count how often coordinates froze and were released:

```@example vs
trace, stats = chains[1]
(stats.sticky_freezes, stats.sticky_unfreezes)
```

## Checking the answer

With a known residual variance and normal slabs, the marginal likelihood of every model has a closed form [Bishop2006; Section 3.5.1, Eq. (3.86)](@cite), and six predictors give only ``2^6 = 64`` models.
Enumerating them gives the exact inclusion probabilities:

```@example vs
using LogExpFunctions: logsumexp

# Log marginal likelihood relative to the model with no predictors.
function log_marginal(γ)
    idx = findall(γ)
    isempty(idx) && return 0.0
    Hγ = Symmetric(XtX[idx, idx] + I / τ^2)
    F = cholesky(Hγ)
    b = Xty[idx]
    return 0.5 * dot(b, F \ b) - 0.5 * logdet(F) - length(idx) * log(τ)
end

all_models = [BitVector(digits(m; base=2, pad=d)) for m in 0:2^d-1]
logw = [log_marginal(γ) + sum(log.(ifelse.(γ, p, 1 .- p))) for γ in all_models]
w = exp.(logw .- logsumexp(logw))
exact = sum(w .* all_models)

round.([exact inclusion_probs(chains)]; digits=3)
```

The two columns agree to within Monte Carlo error.

## Next steps

- Correlated slab priors and beta-binomial model priors are covered in
  [Dependent Slabs](dependent-slabs.md).
- Other dynamics work the same way; replace `ZigZag(d)` with, for example,
  `AdaptiveBoomerang(d)`. See [Choosing a sampler](choosing-a-sampler.md).
