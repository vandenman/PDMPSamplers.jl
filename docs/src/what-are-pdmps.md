# What are PDMPs?

Most MCMC samplers produce a sequence of draws: propose a new point, then accept or reject it.
A piecewise deterministic Markov process (PDMP) works differently.
It is a particle that moves continuously through parameter space and changes direction at random times. Its path, run long enough, is distributed according to the posterior.

This page explains the key ideas with figures and a small example.
It's not required to use the package, but can help to understand the options encountered on other pages.

## A particle with a velocity

A PDMP augments the parameters, ``x``, with a velocity vector ``v``.
The parameters move continuously through time according to deterministic dynamics.
These deterministic dynamics are interrupted by random events whose rates and effects depend on the current state, making the augmented process ``(x, v)`` Markov.
This explains the name, piecewise deterministic Markov processes.
The deterministic paths are straight lines for the Zig-Zag and Bouncy Particle samplers, and ellipses for the Boomerang sampler.
For example, for the Bouncy Particle sampler the deterministic dynamics are given by the differential equations
```math
\frac{dx}{dt}=v,   \quad \frac{dv}{dt}=0.
```
Before the next event, the solution is ``(x(t+\tau), v(t+\tau)) = (x(t) + v(t)\tau, v(t))``.

```@raw html
<!-- Generated from a centred bivariate normal with covariance [1 0.7; 0.7 1], BouncyParticle(2, 0.0), GridThinningStrategy(),
     x0=[-1.6, -0.5], theta0=[1.0, 0.6], seed=1, and stop=EventCountCriterion(5).
     Only actual reflection events are marked; the last segment extends into the zero-rate region after event 5.
     Refreshments are omitted here and discussed below. -->
<figure style="max-width: 400px; margin: 1.2em auto;">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 390 362" style="display:block;width:100%;height:auto" role="img" aria-labelledby="bps-five-title bps-five-desc">
<title id="bps-five-title">Bouncy Particle trajectory with five reflection events</title>
<desc id="bps-five-desc">A particle follows six straight line segments through two-dimensional parameter space, changing direction at each of five numbered reflections. Arrows show the direction of travel. Ellipses show the contours of a correlated normal target.</desc>
<g fill="none" stroke="var(--vp-c-divider)" stroke-width="1">
<rect x="34" y="14" width="322" height="322" />
<path d="M 34 175.0 H 356 M 195.0 14 V 336" stroke-dasharray="3 4" />
</g>
<g fill="none" stroke="var(--vp-c-text-3)" stroke-opacity="0.7" stroke-width="1">
<ellipse cx="195.0" cy="175.0" rx="87.47" ry="36.74" transform="rotate(-45 195.0 175.0)" />
<ellipse cx="195.0" cy="175.0" rx="174.93" ry="73.49" transform="rotate(-45 195.0 175.0)" />
</g>
<polyline points="87.67,208.54 335.87,59.62 123.21,60.43 104.51,280.52 255.16,88.89 307.89,155.24 265.21,147.52" fill="none" stroke="var(--vp-c-brand-1)" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round" />
<g fill="var(--vp-c-brand-1)" stroke="none">
<polygon points="228.47,124.06 221.69,132.21 218.09,126.21" />
<polygon points="213.91,60.08 223.90,56.54 223.92,63.54" />
<polygon points="112.50,186.46 109.86,176.20 116.84,176.79" />
<polygon points="190.46,171.19 187.03,181.22 181.53,176.89" />
<polygon points="287.28,129.29 278.31,123.64 283.79,119.29" />
<polygon points="279.50,150.10 289.96,148.44 288.72,155.32" />
</g>
<circle cx="87.67" cy="208.54" r="4" fill="var(--vp-c-text-1)" />
<g fill="var(--vp-c-bg)" stroke="var(--vp-c-brand-1)" stroke-width="2">
<circle cx="335.87" cy="59.62" r="4.2" />
<circle cx="123.21" cy="60.43" r="4.2" />
<circle cx="104.51" cy="280.52" r="4.2" />
<circle cx="255.16" cy="88.89" r="4.2" />
<circle cx="307.89" cy="155.24" r="4.2" />
</g>
<g fill="var(--vp-c-text-1)" font-family="inherit" font-size="13" font-weight="500">
<text x="77.67" y="224.54" text-anchor="end">Start</text>
<text x="346.87" y="52.62" text-anchor="start">1</text>
<text x="115.21" y="51.43" text-anchor="end">2</text>
<text x="94.51" y="295.52" text-anchor="end">3</text>
<text x="251.16" y="75.89" text-anchor="end">4</text>
<text x="318.89" y="160.24" text-anchor="start">5</text>
</g>
<g fill="var(--vp-c-text-2)" font-size="13" font-family="inherit">
<text x="195.0" y="356" text-anchor="middle">x₁</text>
<text x="17" y="175.0" text-anchor="middle" transform="rotate(-90 17 175.0)">x₂</text>
</g>
</svg>
</figure>
```

Example of a Bouncy Particle trajectory targeting a bivariate normal distribution with five events where the process changes direction.
The grey ellipses are contours of the posterior density, and the filled dot is the starting position.
The numbered points are _reflection events_ where the process changes direction.

The deterministic dynamics above would imply a particle would move in the same direction forever, if it weren't interrupted by events.
These events occur according to a rate function.
When an event occurs, typically the direction of the process changes instantly by adjusting the velocity.
For this we need some more notation.
As is common in the PDMP literature, the posterior is written as
``\pi(x) \propto \exp(-U(x))``, so ``U`` is the _negative_ log posterior.
The Bouncy Particle Sampler [BouchardCote2018](@cite) has the reflection rate function
```math
\lambda(x, v) = \max\{0,\ \langle v, \nabla U(x) \rangle\},
```
and these events interrupt the deterministic flow.
Specifically, the waiting time ``\tau`` until the next reflection can be obtained as
```math
\begin{aligned}
E &\sim \operatorname{Exponential}(1), \\
\tau &= \inf\left\{t \geq 0 \;:\; \int_0^t \lambda(x_s, v_s)\,\mathrm{d}s \geq E\right\},
\end{aligned}
```
where ``(x_s, v_s)`` follows the deterministic dynamics from the current state.
If another event, such as a velocity refreshment, occurs first, the reflection time is rescheduled from the new state.
In practice, we use more clever techniques than simulating an exponential random variable and solving the integral numerically. These techniques simulate the same waiting-time distribution when the event rates are evaluated and bounded correctly.
What exactly happens at each event depends on the dynamics and sampler.
For example, for the Zig-Zag, the velocity is -1 or 1 for each element, and the value at one index is flipped.
For the Boomerang sampler, the entire velocity vector changes.
These are called reflection events.
For sticky samplers, there are additional types of events that free parameters stuck at 0 and constrain parameters to 0.

Note that while the Bouncy Particle sampler moves towards higher posterior density, the directional derivative of the negative log posterior along its velocity is negative.[^directional-derivative]
Thus, the reflection rate is zero and reflections cannot occur while the particle moves towards more likely posterior regions.
As the particle moves towards lower posterior density, the reflection rate is positive and is larger wherever the posterior log density decreases more rapidly along the trajectory.

Let's visualize the PDMPs.
Suppose the target posterior is a bivariate normal distribution with correlation 0.7, zero mean, and unit variances.
Each sampler runs for 15 time units from the same starting point and then we plot the trajectory.

:::tabs key:language

== Julia

```@example pdmp
using PDMPSamplers, Distributions, LinearAlgebra, ADTypes
import ForwardDiff

Σ = [1.0 0.7; 0.7 1.0]
target = MvNormal(zeros(2), Σ)
model = PDMPModel(2, LogDensity(x -> logpdf(target, x)), ADTypes.AutoForwardDiff(), true)
alg = GridThinningStrategy()
x0 = [-1.5, 1.5]

function sample_path(flow, model, alg, x0, T; seed=1)
    chains = pdmp_sample(model, flow, alg; x0=x0, T=T, seed=seed, progress=false)
    return Matrix(PDMPDiscretize(chains, 0.01))   # one row per 0.01 time units
end

paths = [sample_path(ZigZag(2), model, alg, x0, 15.0),
         sample_path(BouncyParticle(2, 0.5), model, alg, x0, 15.0),
         sample_path(Boomerang(2), model, alg, x0, 15.0)]
nothing # hide
```

== R

```r
library(PDMPSamplersR)

Sigma <- matrix(c(1, 0.7, 0.7, 1), 2, 2)
precision <- solve(Sigma)
neg_gradient <- function(x) drop(precision %*% x)
model <- pdmp_model(2, neg_gradient, function(x) precision)
alg <- grid_thinning_strategy()
x0 <- c(-1.5, 1.5)

sample_path <- function(flow, model, alg, x0, T, seed = 1) {
  result <- pdmp_sample(model, flow, alg, x0 = x0, T = T,
                        seed = seed, show_progress = FALSE)
  discretize(result, dt = 0.01)
}

flows <- list(ZigZag = zigzag(2),
              BouncyParticle = bouncy_particle(2, refresh_rate = 0.5),
              Boomerang = boomerang(2))
paths <- lapply(flows, function(flow) sample_path(flow, model, alg, x0, 15))

# Plot the paths using base R.
old_par <- par(mfrow = c(1, 3))
for (name in names(paths)) {
  path <- paths[[name]]
  plot(path[, 1], path[, 2], type = "l", asp = 1,
       xlab = "x1", ylab = "x2", main = name)
  points(path[1, 1], path[1, 2], pch = 19)
}
par(old_par)
```

:::

Plot each path as a line, for example with Plots.jl:
`plot(paths[1][:, 1], paths[1][:, 2])`. This page draws them with a small
helper that writes SVG, so the documentation needs no plotting package.

::: details The plotting helper

```@example pdmp
# Draw trajectories as inline SVG; colours follow the site theme.
function trajectory_svg(paths, titles; lim=3.0, px=230, ellipse=nothing, show_axes=false)
    pad = 24
    sc(v) = pad + (v + lim) / (2lim) * (px - 2pad)
    sy(v) = px - sc(v)
    io = IOBuffer()
    columns = length(paths)
    max_width = columns * px + (columns - 1) * 12
    print(io, """<div style="display:grid;grid-template-columns:repeat($columns,minmax(0,1fr));gap:12px;max-width:$(max_width)px;margin:1em auto">""")
    for (P, title) in zip(paths, titles)
        print(io, """<svg viewBox="0 0 $px $(px + 18)" width="$px" style="display:block;width:100%;height:auto;min-width:0" role="img" aria-label="$title trajectory">""")
        print(io, """<rect x="$pad" y="$pad" width="$(px - 2pad)" height="$(px - 2pad)" fill="none" stroke="var(--vp-c-divider)"/>""")
        if show_axes
            print(io, """<line x1="$(sc(0))" y1="$pad" x2="$(sc(0))" y2="$(px - pad)" stroke="var(--vp-c-text-3)" stroke-dasharray="3 3"/>""")
            print(io, """<line x1="$pad" y1="$(sy(0))" x2="$(px - pad)" y2="$(sy(0))" stroke="var(--vp-c-text-3)" stroke-dasharray="3 3"/>""")
        end
        if ellipse !== nothing
            L = cholesky(ellipse).L
            for r in (1.0, 2.0)
                pts = [r * L * [cos(a), sin(a)] for a in range(0, 2π; length=100)]
                print(io, """<polygon fill="none" stroke="var(--vp-c-text-3)" stroke-width="0.8" points=\"""",
                    join(("$(sc(p[1])),$(sy(p[2]))" for p in pts), " "), "\"/>")
            end
        end
        print(io, """<polyline fill="none" stroke="var(--vp-c-brand-1)" stroke-width="1.4" stroke-linejoin="round" points=\"""",
            join(("$(round(sc(P[i, 1]); digits=1)),$(round(sy(P[i, 2]); digits=1))" for i in axes(P, 1)), " "), "\"/>")
        print(io, """<circle cx="$(sc(P[1, 1]))" cy="$(sy(P[1, 2]))" r="3.5" fill="var(--vp-c-text-1)"/>""")
        print(io, """<text x="$(px / 2)" y="$(px + 10)" text-anchor="middle" font-size="13" fill="var(--vp-c-text-1)">$title</text>""")
        print(io, "</svg>")
    end
    print(io, "</div>")
    return HTML(String(take!(io)))
end
nothing # hide
```

:::

```@example pdmp
trajectory_svg(paths, ["Zig-Zag", "Bouncy Particle", "Boomerang"]; ellipse=Σ)
```

The black dot is the start, and the grey ellipses contain 39% and 86% of the posterior mass.

Note that the Zig-Zag only moves diagonally, at unit speed in every coordinate.
The Bouncy Particle sampler moves in any direction, and every so often draws a
fresh velocity (a *refreshment*).
The Boomerang moves on ellipses of a Gaussian reference distribution, here the standard normal.
For the Boomerang, events correct for the difference between the reference distribution and the posterior.

## The output is a continuous-time path

A PDMP is a continuous trajectory.
For efficiency, only the positions and velocities at the events are stored, along with the times at which the events occurred.
That is because the trajectory is piecewise deterministic.
If no event occurred after 2 units of simulation time since the last event, the position and velocity after 2 units of simulation time are deterministic functions of the position and velocity at the last event.

PDMPs are algorithms to learn the posterior distribution, and of course we are often interested in functions of posterior parameters, for example, the posterior mean.
The way PDMPs approximate the posterior distribution and construct estimators is somewhat more involved than in discrete-time MCMC.
Specifically, PDMPs are continuous paths, and expectations are obtained as integrals along each deterministic path.
We have

```math
\mathbb{E}_\pi[f(x)] \approx \frac{1}{T} \int_0^T f(x_t)\, \mathrm{d}t,
```

For means, (co)variances and inclusion probabilities PDMPSamplers computes these integrals exactly, segment by segment.

:::tabs key:language

== Julia

```@example pdmp
chains = pdmp_sample(model, ZigZag(2), alg; T=10_000.0, progress=false)
(mean = mean(chains), cov = cov(chains))
```

== R

```r
result <- pdmp_sample(model, zigzag(2), alg, T = 10000,
                      seed = 42, show_progress = FALSE)
list(mean = mean(result), cov = cov(result))
```

:::

For plots or code that expect regular MCMC draws, we can discretize a PDMP trace by sampling the positions at regular times with `PDMPDiscretize(chains, dt)`. This was done in the figures above to show the three dynamics.
However, this also allows for more complicated estimators of the posterior, say something that involves a nonlinear function of multiple parameters.

## From MCMC to PDMPs

Many concepts from MCMC carry over to PDMPs, as shown below.

| MCMC | PDMP |
| --- | --- |
| number of iterations | run time `T` |
| draws | the path; `PDMPDiscretize` gives draws at regular times |
| proposal and accept/reject step | none; the particle only changes direction at events |
| step size, number of leapfrog steps | none |
| warmup / burn-in | warmup time (`t_warmup` in both languages) |
| effective sample size | `ess(chains)`, computed from the path |

## Simulating the event times

The hard part of a PDMP is simulating the next event time: the rate changes along the path, and depends on the gradient. PDMPSamplers uses *thinning*.
It proposes times from a simpler process whose rate is an upper bound on ``\lambda``, evaluates the gradient at the proposed time, and accepts with probability ``\lambda / \text{bound}``. `GridThinningStrategy` builds this bound automatically from gradient and curvature evaluations along the path, so you only provide the gradient (or let automatic differentiation do it).

## Why PDMPs?

- **Persistent motion.** These PDMP samplers are nonreversible, and the particle follows a deterministic trajectory between events, which can help it explore the posterior efficiently. For the one-dimensional Zig-Zag, theoretical comparisons show that time-average estimators can have lower asymptotic variance than those from a Langevin diffusion for certain targets and functions [BierkensDuncan2017](@cite).
- **Continuous-time output**, as described above.
- **Efficient exploration of approximately Gaussian posteriors.** The Boomerang sampler follows the dynamics of a Gaussian reference distribution. Reflection events become less frequent when that distribution approximates the posterior well [Bierkens2020](@cite).
- **Variable selection** (below).
- **Subsampling** (below). For suitably regular statistical models, the Zig-Zag sampler with control variates can achieve a computational cost per effective sample that grows sublinearly with the number of observations after an initial preprocessing step [Bierkens2019](@cite).

### Variable selection

Since the particle moves continuously, each coordinate of `x` passes through zero exactly.
Strictly speaking though, `x[i]` spends zero time at zero exactly.
A *sticky* PDMP can hold coefficients fixed at zero for a random time [Bierkens2023](@cite).
During that time the coefficient is excluded from the model.
In order to set a coefficient to zero, the sampler introduces two new events.
There are release events or free events, in which coefficients stuck at zero start moving again.
Likewise, there are freeze events or exclude events, where coefficients become stuck at zero.
Each event (reflection, release, or freeze) is associated with a particular waiting time that is computed by the sampler.
The event that occurs first is the one that actually occurs.

So the sampler moves between models of different sizes without proposals between models, and the
fraction of time a coefficient spends away from zero is its posterior
inclusion probability.

To illustrate this, below a sticky Zig-Zag samples a two-dimensional spike-and-slab posterior.
The flat stretches on the dashed axes are periods where one coefficient is excluded.

:::tabs key:language

== Julia

```@example pdmp
μ = [1.0, 0.4]
slab = MvNormal(μ, I(2))
sticky_model = PDMPModel(2, LogDensity(x -> logpdf(slab, x)), ADTypes.AutoForwardDiff(), true)
κ = [pdf(Normal(μ[i], 1), 0.0) for i in 1:2]       # prior inclusion probability 0.5
sticky_alg = Sticky(GridThinningStrategy(), κ)
sticky_path = sample_path(ZigZag(2), sticky_model, sticky_alg, [1.5, 1.5], 25.0; seed=3)
trajectory_svg([sticky_path], ["Sticky Zig-Zag"]; show_axes=true)
```

== R

```r
slab_mean <- c(1, 0.4)
sticky_gradient <- function(x) x - slab_mean
sticky_model <- pdmp_model(2, sticky_gradient, function(x) diag(2))
kappa <- dnorm(0, mean = slab_mean, sd = 1)
sticky_alg <- sticky(grid_thinning_strategy(), kappa)
sticky_path <- sample_path(zigzag(2), sticky_model, sticky_alg,
                           c(1.5, 1.5), 25, seed = 3)
plot(sticky_path[, 1], sticky_path[, 2], type = "l", asp = 1,
     xlab = "x1", ylab = "x2", main = "Sticky Zig-Zag")
abline(h = 0, v = 0, lty = 2, col = "grey")
```

:::

The [Variable selection](variable-selection.md) tutorial covers this in
detail.

### Subsampling

PDMPs have the appealing property that they can remain exact when the gradient is replaced by an unbiased estimator thereof.[^subsampling-exactness]
For example, in many generalized linear models, the gradient for ``N`` observations is a sum of ``N`` terms.
A PDMP with an appropriate subsampling event mechanism stays exact if we replace the gradient at a proposed event by an unbiased estimate from only a few observations, as long as the bound used for thinning covers every possible minibatch along the deterministic trajectory.
Each event then costs a handful of observations instead of evaluating the whole data set, while the output still targets the exact posterior.
Discrete-time MCMC samplers such as Hamiltonian Monte Carlo typically cannot use subsampled gradients without changing the target posterior.
For more details, see [Subsampling](subsampling.md).

## Further reading

```@bibliography
```

[^directional-derivative]: By the chain rule, ``\frac{\mathrm{d}}{\mathrm{d}t}U(x_t) = \langle v_t, \nabla U(x_t)\rangle`` because ``\frac{\mathrm{d}x_t}{\mathrm{d}t}=v_t``. Since ``U`` is the negative log posterior, this derivative is negative when the posterior density increases along the trajectory. The Bouncy Particle reflection rate is its positive part. Refreshments can still occur independently. The Zig-Zag has a separate reflection rate for each coordinate, and the Boomerang uses the gradient of the negative log density relative to its Gaussian reference distribution.

[^subsampling-exactness]: The minibatch gradient estimator must be unbiased under the sampling distribution of the minibatch, including the appropriate weights for unequal sampling probabilities. The event rate and velocity update must also be constructed together to preserve the posterior as the stationary distribution. In general, ``\mathbb{E}[\max\{0, Z\}] \neq \max\{0, \mathbb{E}[Z]\}``, so unbiasedness of the gradient alone does not imply unbiasedness of the event rate. In PDMPSamplers, the accepted stochastic gradient is reused for the corresponding reflection, and thinning requires a valid upper bound on the candidate rates throughout the deterministic segment. See [Bierkens2019,BouchardCote2018,Bierkens2020](@cite) for constructions of exact subsampling PDMPs.
