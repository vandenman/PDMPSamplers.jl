# Variable selection in a random-intercept cross-lagged panel model

Suppose we measure two related variables, such as anxiety and depression, in the same participants on three occasions.
We might be interested in whether a person's deviation from their typical level of anxiety predicts a subsequent deviation in depression, and vice versa, after accounting for stable differences between participants.
A random-intercept cross-lagged panel model (RI-CLPM) separates these within-person associations from the stable between-person associations.
This example illustrates how sticky samplers with a dependent Gaussian slab prior can select the cross-lagged effects in such a model.

## Model and data

Let ``z_{it}`` denote the vector of the two observed variables for person ``i`` at wave ``t``.
We decompose it as

```math
z_{it}=\mu_t+b_i+w_{it},\qquad w_{it}=Aw_{i,t-1}+\varepsilon_{it}\quad(t\geq2),
```

where ``\mu_t`` contains the wave-specific means, ``b_i`` contains the person-specific random intercepts, and ``w_{it}`` contains the within-person deviations.
The diagonal elements of the matrix ``A`` represent autoregressive effects and the off-diagonal elements represent cross-lagged effects.
With Gaussian random intercepts, initial deviations, and innovations, the model implies a multivariate normal distribution for the six observed scores of each person.
We use the sufficient statistics of these scores to evaluate the likelihood in Stan.

```@raw html
<p>Download <a href="../stan/riclpm_sufficient.stan" download>the Stan model</a>
and <a href="../stan/riclpm_data.json" download>the example data</a> to your
working directory.</p>
```
The example data consist of a simulated sample of 36 persons measured on three occasions.
The file contains the number of participants, the sum of their six-dimensional score vectors, and the sum of their outer products, as well as the prior specifications needed by the Stan model.

## Selecting cross-lagged effects

We place a spike-and-slab prior on the two cross-lagged coefficients, so there are four possible models depending on which directions of the cross-lagged association are included.
The two coefficients have a beta-binomial model prior with hyperparameters ``a=1`` and ``b=2`` and a joint Gaussian slab with mean zero and covariance

```math
\Sigma=\begin{pmatrix}0.20&0.04\\0.04&0.16\end{pmatrix}.
```

We use the dependent slab sampler introduced in the [dependent slab guide](../dependent-slabs.md), which adjusts the prior gradient and release rates as the set of included cross-lagged effects changes.
All other model parameters remain active.
The following code shows how to identify the cross-lagged coefficients in a Stan model and run the sampler using three different dynamics.
In Julia, we obtain the indices from BridgeStan's unconstrained parameter names.
In R, we can specify the parameter block by name.

:::tabs key:language

== R

```r
library(PDMPSamplersR)
model_file <- "riclpm_sufficient.stan"
data_file <- "riclpm_data.json"
slab_mean <- c(0, 0)
slab_cov <- matrix(c(0.20, 0.04, 0.04, 0.16), 2, 2)
slab <- dense_gaussian_slab(slab_mean, slab_cov, coef = "cross_lagged")

model <- pdmp_model(model_file, data_file)
alg <- aggregate_sticky(grid_thinning_strategy(N = 8L, t_max = 0.15),
                        betabernoulli(1, 2), slab, can_stick = "cross_lagged")
flows <- list(ZigZag = zigzag(), BouncyParticle = bouncy_particle(),
              AdaptiveBoomerang = adaptive_boomerang())
warmups <- c(0, 0, 0.4)
fits <- setNames(lapply(seq_along(flows), function(i) {
  pdmp_sample(model, flows[[i]], alg, T = 2, t_warmup = warmups[i],
              seed = 610L + i, show_progress = FALSE)
}), names(flows))

lapply(fits, inclusion_probs)
```

== Julia

```julia
using PDMPSamplers, BridgeStan, Statistics

model_file = "riclpm_sufficient.stan"
data_file = "riclpm_data.json"
slab_mean = [0.0, 0.0]
slab_cov = [0.20 0.04; 0.04 0.16]
sm = StanModel(model_file, data_file)
names = param_unc_names(sm)
beta = findall(name -> startswith(name, "cross_lagged."), names)
@assert length(beta) == 2
d = param_unc_num(sm)
can_stick = falses(d)
can_stick[beta] .= true

function sample_flow(flow, seed, warmup)
    # Construct a fresh target for each run: its active-face cache is mutable.
    posterior = PDMPModel(model_file, data_file)
    slab = DenseGaussianSlab(slab_mean, slab_cov, beta)
    prior = BetaBernoulliModelPrior(2, 1.0, 2.0)
    target = DependentSlabTarget(d, posterior.grad, slab, prior)
    model = PDMPModel(target)
    clock = default_aggregate_unstick_clock(slab, prior, flow)
    alg = AggregateSticky(GridThinningStrategy(N=8, t_max=0.15),
                          clock, can_stick)
    pdmp_sample(model, flow, alg; T=2.0, t_warmup=warmup,
                seed, progress=false)
end

fits = Dict(
    "ZigZag" => sample_flow(ZigZag(d), 611, 0.0),
    "BouncyParticle" => sample_flow(BouncyParticle(d), 612, 0.0),
    "AdaptiveBoomerang" => sample_flow(AdaptiveBoomerang(d), 613, 0.4),
)
Dict(name => inclusion_probs(chains)[beta] for (name, chains) in fits)
```

:::

## Interpreting the results

The posterior inclusion probabilities of the two cross-lagged effects represent the fraction of time each effect is included in its corresponding run.
Here we used very short runs to demonstrate the three dynamics on this model.
For estimating the inclusion probabilities and comparing models in an applied analysis, increase the run length substantially and assess the Monte Carlo uncertainty across chains, especially for the inclusion indicators.
The same code can be used with longer runs and data from an actual longitudinal study if the model and priors are appropriate for the application.
