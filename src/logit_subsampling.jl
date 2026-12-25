# Prepared residual for an affine Bernoulli or binomial logit likelihood.
# Arrays are read-only after preparation. In particular, anchor-bank entries
# can share the design, coordinate map, offsets and observation multipliers.
struct LogitResidual
    design::Matrix{Float64}
    indices::Vector{Int}
    offsets::Vector{Float64}
    multipliers::Vector{Float64}
    anchor::Vector{Float64}
    anchor_predictors::Vector{Float64}
    anchor_kernel_values::Vector{Float64}
    likelihood_hessian::Union{Nothing,Matrix{Float64}}
    damping::Float64
    envelope::Union{
        SeparableResidualEnvelope{TrajectoryComponentScales,TrajectoryComponentScales},
        SeparableResidualEnvelope{DampedHCVComponentScales,DampedHCVComponentScales}}
end

@inline function _logit_predictor(design, indices, offset, i, x)
    eta = offset
    @inbounds for j in eachindex(indices)
        eta += design[i, j] * x[indices[j]]
    end
    return eta
end

function LogitResidual(X::AbstractMatrix, anchor::AbstractVector;
        indices=axes(X, 2), offsets=zeros(size(X, 1)),
        multipliers=ones(size(X, 1)), use_hcv::Bool=false,
        damping::Real=length(anchor))
    design = X isa Matrix{Float64} ? X : Matrix{Float64}(X)
    active = indices isa Vector{Int} ? indices : collect(Int, indices)
    offset = offsets isa Vector{Float64} ? offsets : collect(Float64, offsets)
    multiplier = multipliers isa Vector{Float64} ? multipliers : collect(Float64, multipliers)
    a = _stored_subsampling_anchor(anchor)
    N, p = size(design)
    N > 0 || throw(ArgumentError("logit subsampling requires at least one observation"))
    length(active) == p || throw(DimensionMismatch("design columns must match active coordinates"))
    all(j -> 1 <= j <= length(a), active) && allunique(active) ||
        throw(ArgumentError("active coordinates must be unique indices into the anchor"))
    length(offset) == length(multiplier) == N ||
        throw(DimensionMismatch("offsets and multipliers must have one entry per observation"))
    all(isfinite, design) && all(isfinite, a) && all(isfinite, offset) ||
        throw(ArgumentError("design, anchor and offsets must be finite"))
    all(w -> isfinite(w) && w >= 0, multiplier) ||
        throw(ArgumentError("multipliers must be finite and nonnegative"))
    damping = Float64(damping)
    isfinite(damping) && damping > 0 || throw(ArgumentError("HCV damping must be finite and positive"))

    predictors = zeros(N)
    probabilities = zeros(N)
    weights = zeros(N)
    remainder_weights = use_hcv ? zeros(N) : nothing
    hessian = use_hcv ? zeros(length(a), length(a)) : nothing
    @inbounds for i in 1:N
        predictors[i] = _logit_predictor(design, active, offset[i], i, a)
        probability = probabilities[i] = LogExpFunctions.logistic(predictors[i])
        row_norm = sqrt(sum(abs2, view(design, i, :)))
        weights[i] = multiplier[i] * row_norm^2 / 4
        if use_hcv
            remainder_weights[i] = multiplier[i] * row_norm^3 / (12sqrt(3.0))
            coefficient = multiplier[i] * probability * (1 - probability)
            for col in eachindex(active), row in eachindex(active)
                hessian[active[row], active[col]] += coefficient * design[i, row] * design[i, col]
            end
        end
    end
    envelope = if use_hcv
        DampedHCVResidualEnvelope(weights, remainder_weights, a; damping)
    else
        TrajectoryResidualEnvelope(reshape(weights, 1, N), a)
    end
    return LogitResidual(design, active, offset, multiplier, a, predictors,
        probabilities, hessian, damping, envelope)
end

@inline function _logit_displacement2(x, anchor)
    displacement2 = zero(eltype(x))
    @inbounds for j in eachindex(x, anchor)
        displacement2 += abs2(x[j] - anchor[j])
    end
    return displacement2
end

function (r::LogitResidual)(out, x, subset, anchor)
    fill!(out, 0.0)
    use_hcv = r.likelihood_hessian !== nothing
    α = use_hcv ? r.damping / (r.damping + _logit_displacement2(x, r.anchor)) : 0.0
    @inbounds for i in subset
        eta = _logit_predictor(r.design, r.indices, r.offsets[i], i, x)
        p_anchor = r.anchor_kernel_values[i]
        coefficient = r.multipliers[i] * (LogExpFunctions.logistic(eta) - p_anchor)
        if use_hcv
            coefficient -= α * r.multipliers[i] * p_anchor * (1 - p_anchor) *
                (eta - r.anchor_predictors[i])
        end
        for j in eachindex(r.indices)
            out[r.indices[j]] += coefficient * r.design[i, j]
        end
    end
    return out
end

# Add the damped Hessian control-variate correction to the deterministic
# gradient, or its directional derivative to the deterministic HVP.
function add_logit_control!(out, r::LogitResidual, x)
    H = r.likelihood_hessian
    H === nothing && return out
    α = r.damping / (r.damping + _logit_displacement2(x, r.anchor))
    @inbounds for j in eachindex(x)
        coefficient = α * (x[j] - r.anchor[j])
        for i in eachindex(out)
            out[i] += H[i, j] * coefficient
        end
    end
    return out
end

function add_logit_control!(out, r::LogitResidual, x, v)
    H = r.likelihood_hessian
    H === nothing && return out
    denominator = r.damping + _logit_displacement2(x, r.anchor)
    α = r.damping / denominator
    directional_displacement = zero(eltype(x))
    @inbounds for j in eachindex(x, v)
        directional_displacement += (x[j] - r.anchor[j]) * v[j]
    end
    derivative_α = -2 * α * directional_displacement / denominator
    @inbounds for j in eachindex(x)
        coefficient = α * v[j] + derivative_α * (x[j] - r.anchor[j])
        for i in eachindex(out)
            out[i] += H[i, j] * coefficient
        end
    end
    return out
end

"""
    logistic_subsampling(X, y, m; anchor, prior_precision, use_hcv=false,
                         damping=length(anchor))

Construct a fixed-anchor [`SubsampledControlVariate`](@ref) for binary logistic
regression with one observation per row of `X` and a centered Gaussian prior
with precision `prior_precision * I`. Include an intercept column in `X` if
desired. `anchor` is a reference point, usually near the posterior mode, and
`m` is the minibatch size. The likelihood gradient and residual bounds are
prepared once at the anchor. Set `use_hcv=true` to add a damped Hessian control
variate with damping coefficient `damping`.

Pass the result to `PDMPModel(size(X, 2), cv)` for sampling.
"""
function logistic_subsampling(X::AbstractMatrix, y::AbstractVector, m::Integer;
        anchor::AbstractVector, prior_precision::Real, use_hcv::Bool=false,
        damping::Real=length(anchor))
    N, d = size(X)
    length(y) == N || throw(DimensionMismatch("y must have one entry per observation"))
    length(anchor) == d || throw(DimensionMismatch("anchor must have one entry per predictor"))
    all(yi -> yi == 0 || yi == 1, y) || throw(ArgumentError("y must contain binary responses"))
    precision = Float64(prior_precision)
    isfinite(precision) && precision > 0 || throw(ArgumentError("prior_precision must be finite and positive"))
    1 <= m <= N || throw(ArgumentError("minibatch size m must lie in 1:N"))
    # Take ownership of the fixed design and anchor before creating the
    # callbacks so callers can reuse their input arrays freely.
    r = LogitResidual(Matrix{Float64}(X), collect(Float64, anchor); use_hcv, damping)
    anchor_gradient = r.design' * (r.anchor_kernel_values .- y)

    function deterministic_gradient!(out, x)
        @. out = anchor_gradient + precision * x
        return add_logit_control!(out, r, x)
    end

    function deterministic_hvp!(out, x, v)
        @. out = precision * v
        return add_logit_control!(out, r, x, v)
    end

    return SubsampledControlVariate(deterministic_gradient!, r, r.envelope, r.anchor, m;
        deterministic_hvp!)
end
