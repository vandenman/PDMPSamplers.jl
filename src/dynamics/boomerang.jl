struct Boomerang{U, T, S, LT} <: NonFactorizedDynamics
    Γ::U
    μ::T
    λref::S
    ρ::S  # velocity persistence at refreshment
    L::LT
    ΣL::LT  # cholesky(Symmetric(Γ)).L
end

"""
    MutableBoomerang{U, T, S, LT, B, PL} <: NonFactorizedDynamics

Mutable version of `Boomerang` for adaptation during warmup.
Includes chain-local scratch space for velocity refreshment.
Created via the `AdaptiveBoomerang` convenience constructors.
"""
mutable struct MutableBoomerang{U, T, S, LT, B, PL} <: NonFactorizedDynamics
    Γ::U
    μ::T
    λref::S
    const ρ::S
    L::PL  # nothing when precision operations use a specialized representation
    ΣL::LT
    const refresh_buffer::B
    const policy::Union{Nothing,ReferenceAdaptation}
end

MutableBoomerang(Γ, μ, λref, ρ, L, ΣL; policy=nothing) =
    MutableBoomerang(Γ, μ, λref, ρ, L, ΣL, similar(μ, promote_type(eltype(μ), typeof(ρ))), policy)

"""
    AnyBoomerang

Union type matching both `Boomerang` and `MutableBoomerang`.
All Boomerang dynamics methods dispatch on this type.
"""
const AnyBoomerang = Union{Boomerang, MutableBoomerang}

# For mutable references the precision representation is authoritative.
# Structured operators may store a placeholder in the factor field.
const _VelocityPreservingBoomerang = Union{
    Boomerang{U,T,S,LT} where {U,T,S,LT<:Diagonal},
    MutableBoomerang{U,T,S,LT} where {U<:Diagonal,T,S,LT<:Diagonal},
}

# Log-linear Gaussian scale slabs have harmonic log scales along every
# Boomerang flight, so Boomerang-family flows use the certified harmonic clock;
# the generic three-argument fallback would otherwise select
# ExponentialSumAggregateClock and then SummedRateClock.
default_aggregate_unstick_clock(provider::AbstractLogLinearIndependentGaussianSlab,
                                model_prior::AbstractModelPrior,
                                ::AnyBoomerang) =
    HarmonicLogLinearAggregateClock(provider, model_prior)


"""
    LowRankPrecision{T<:Real}

Represents a precision matrix Γ = Σ⁻¹ via a low-rank covariance decomposition:
    Σ = D + V Λ V'
where D is diagonal (d), V is d×r (eigenvectors), Λ is r (eigenvalues).
Products, solves and draws cost O(dr) after O(dr²) setup.
"""
mutable struct LowRankPrecision{T<:Real}
    D::Vector{T}           # d, diagonal part of Σ
    V::Matrix{T}           # d × r, eigenvectors of off-diagonal Σ
    Λ::Vector{T}           # r, eigenvalues (positive)
    invpivot::Vector{T}    # inverse diagonal of the implicit covariance Cholesky
    gain::Matrix{T}        # r × d, latent coefficients of each innovation
    factor::Matrix{T}      # r × r, scratch for square-root updates
    # For sampling from N(0, Σ) = D^{1/2}ε₁ + V Λ^{1/2} ε₂
    Dsqrt::Vector{T}       # √D, length d
    Λsqrt::Vector{T}       # √Λ, length r
    # Buffers
    buf_r1::Vector{T}      # length r
    buf_d::Vector{T}       # length d
end

Base.copy(lrp::LowRankPrecision) = deepcopy(lrp)

function LowRankPrecision(d::Int, r::Int)
    T = Float64
    LowRankPrecision{T}(
        ones(T, d), zeros(T, d, r), ones(T, r),
        ones(T, d), zeros(T, r, d), zeros(T, r, r),
        ones(T, d), ones(T, r),
        zeros(T, r), zeros(T, d),
    )
end

"""
    lowrank_precompute!(lrp::LowRankPrecision)

Recompute derived quantities after D, V, Λ are updated.
"""
function lowrank_precompute!(lrp::LowRankPrecision)
    lrp.Dsqrt .= sqrt.(lrp.D)
    lrp.Λsqrt .= sqrt.(lrp.Λ)

    # Eliminate latent noise from [sqrt(D) V*sqrt(Λ)] one row at a time.
    # After row i the remaining latent noise has factor F. Each rotation
    # moves one component into pivot p and saves its latent loading in G.
    # The resulting lower factor has L[i,j] = V[i,:]'G[:,j] for i > j.
    F = fill!(lrp.factor, 0)
    G = fill!(lrp.gain, 0)
    r = eachindex(lrp.Λ)
    for k in r
        F[k,k] = lrp.Λsqrt[k]
    end
    for i in eachindex(lrp.D)
        p = lrp.Dsqrt[i]
        for j in r
            b = zero(p)
            for k in r
                b += lrp.V[i,k] * F[k,j]
            end
            iszero(b) && continue
            h = hypot(p,b)
            c, s = p/h, b/h
            for k in r
                g, f = G[k,i], F[k,j]
                G[k,i] = c*g + s*f
                F[k,j] = c*f - s*g
            end
            p = h
        end
        ispositive(p) || throw(PosDefException(i))
        lrp.invpivot[i] = inv(p)
    end
    return lrp
end

# Forward substitution keeps only the r accumulated latent coefficients.
# Unlike Woodbury subtraction this never forms two O(1/D[i]) terms.
function _lowrank_whiten!(lrp::LowRankPrecision, x)
    t = fill!(lrp.buf_r1, 0)
    z = lrp.buf_d
    for i in eachindex(z)
        v = x[i]
        for k in eachindex(t)
            v -= lrp.V[i,k] * t[k]
        end
        z[i] = v * lrp.invpivot[i]
        for k in eachindex(t)
            t[k] += lrp.gain[k,i] * z[i]
        end
    end
    return z
end

function lowrank_mul!(y::AbstractVector, lrp::LowRankPrecision, x::AbstractVector, α::Real, β::Real)
    buf_d = _lowrank_whiten!(lrp,x)
    # Back substitution with the transpose of the same factor.
    t = fill!(lrp.buf_r1, 0)
    for i in reverse(eachindex(buf_d))
        v = buf_d[i]
        for k in eachindex(t)
            v -= lrp.gain[k,i] * t[k]
        end
        buf_d[i] = v * lrp.invpivot[i]
        for k in eachindex(t)
            t[k] += lrp.V[i,k] * buf_d[i]
        end
    end
    if iszero(β)
        y .= α .* buf_d
    else
        y .= α .* buf_d .+ β .* y
    end
    return y
end

"""
    lowrank_solve!(z, lrp)

In-place solve z ← Γ⁻¹z = Σz = (D + VΛV')z.
"""
function lowrank_solve!(z::AbstractVector, lrp::LowRankPrecision)
    # Σz = Dz + V(Λ(V'z))
    buf_r1 = lrp.buf_r1
    mul!(buf_r1, lrp.V', z)         # V'z
    buf_r1 .*= lrp.Λ                # Λ V'z
    z .*= lrp.D                      # Dz
    mul!(z, lrp.V, buf_r1, 1.0, 1.0)  # z = Dz + V Λ V'z
    return z
end

lowrank_quadform(lrp::LowRankPrecision, v::AbstractVector) =
    sum(abs2, _lowrank_whiten!(lrp, v))

"""
    lowrank_sample!(rng, θ, lrp)

Sample θ ~ N(0, Σ) where Σ = D + VΛV'.
Uses θ = D^{1/2}ε₁ + V Λ^{1/2}ε₂ with ε₁ ~ N(0,I_d), ε₂ ~ N(0,I_r).
"""
function lowrank_sample!(rng::Random.AbstractRNG, θ::AbstractVector, lrp::LowRankPrecision)
    randn!(rng, θ)
    θ .*= lrp.Dsqrt  # D^{1/2} ε₁

    buf_r1 = lrp.buf_r1
    randn!(rng, buf_r1)
    buf_r1 .*= lrp.Λsqrt  # Λ^{1/2} ε₂

    mul!(θ, lrp.V, buf_r1, 1.0, 1.0)  # θ += V Λ^{1/2} ε₂
    return θ
end

# inv(Symmetric(Diagonal(...))) materializes a dense matrix.
_boomerang_precision(Γ) = Symmetric(Γ)
_boomerang_precision(Γ::Diagonal) = Γ

function Boomerang(Γ, μ, λ = 0.1; ρ=0.0)
    Q = Γ isa PDMats.PDMat ? Γ : _boomerang_precision(Γ)
    return Boomerang(Q, μ, λ, ρ, cholesky(Q).L, cholesky(inv(Q)).L)
end
Boomerang(d::Integer) = Boomerang(I(d), zeros(d), 0.1)
Boomerang(d::Integer, λref::Real) = Boomerang(I(d), zeros(d), λref)

function initialize_cache(::Random.AbstractRNG, ::AnyBoomerang, ::GlobalGradientStrategy, ::PoissonTimeStrategy, ::Real, ξ::SkeletonPoint)
    return (; z=similar(ξ.x), tmp=similar(ξ.x))
end

function Base.copy(flow::MutableBoomerang)
    MutableBoomerang(
        copy(flow.Γ), copy(flow.μ), flow.λref, flow.ρ,
        flow.L === nothing ? nothing : copy(flow.L),
        flow.ΣL === nothing ? nothing : copy(flow.ΣL); policy=flow.policy
    )
end

function MutableBoomerang(Γ, μ, λ = 0.1; ρ=0.0, policy=nothing)
    Q = _boomerang_precision(Γ)
    return MutableBoomerang(Q, μ, λ, ρ, cholesky(Q).L, cholesky(inv(Q)).L; policy)
end

"""
    AdaptiveBoomerang(d::Integer; λref=0.1, ρ=0.0, scheme=:fixed)

Convenience constructor for an adaptive Boomerang sampler with dimension `d`.
The default keeps identity precision and zero mean while allowing refresh
tuning. Empirical diagonal updates can underestimate posterior variance.
Longer sampling after warmup may leave this error largely unchanged.

- `scheme=:fixed`: keep the reference fixed.
- `scheme=:diagonal`: adapts only diag(Γ) and μ. O(d) per update and per step.
- `scheme=:block`: starts at identity with a sparse block factor for `CurvatureAdaptation`.
- `scheme=:fullrank`: adapts full Γ and μ. O(d³) per update, O(d) per step.
- `scheme=:lowrank`: adapts low-rank Γ and μ. O(d³) per update, O(dr) per step.
  Use `rank` keyword to set the rank (default: `min(d-1, 5)`).

Returns a `MutableBoomerang`.
"""
function AdaptiveBoomerang(d::Integer; λref=0.1, ρ=0.0, scheme=:fixed, rank::Int=min(d - 1, 5))
    if scheme in (:fixed, :diagonal)
        adapt = scheme === :fixed ? :fixed : :empirical
        AdaptiveBoomerang(Diagonal(ones(d)), zeros(d); λref, ρ, adapt)
    elseif scheme === :block
        return _identity_block_boomerang(d, λref, ρ)
    elseif scheme == :fullrank
        Γ = Symmetric(Matrix{Float64}(I, d, d))
        μ = zeros(d)
        L = LowerTriangular(Matrix{Float64}(I, d, d))
        ΣL = LowerTriangular(Matrix{Float64}(I, d, d))
        MutableBoomerang(Γ, μ, Float64(λref), Float64(ρ), L, ΣL)
    elseif scheme == :lowrank
        r = min(rank, d - 1)
        r < 1 && error("Low-rank scheme requires d ≥ 2 and rank ≥ 1.")
        lrp = LowRankPrecision(d, r)
        lowrank_precompute!(lrp)
        μ = zeros(d)
        MutableBoomerang(lrp, μ, Float64(λref), Float64(ρ), nothing, nothing)
    else
        error("Unknown adaptation scheme: $scheme. Use :fixed, :diagonal, :fullrank, or :lowrank.")
    end
end

"""
    AdaptiveBoomerang(Γ, μ; λref=0.1, ρ=0.0, adapt=:fixed)

Convenience constructor for an adaptive Boomerang sampler with initial guess `(Γ, μ)`.
Use `adapt=:empirical` to learn the reference during warmup. Empirical
diagonal updates can underestimate posterior variance.
"""
function AdaptiveBoomerang(Γ, μ; λref=0.1, ρ=0.0, adapt=:fixed)
    adapt in (:fixed, :empirical) || throw(ArgumentError("choose :fixed or :empirical"))
    adapt === :empirical && Γ isa Diagonal && _warn_empirical_reference()
    policy = adapt === :fixed ? _fixed_warmup_policy() : nothing
    MutableBoomerang(Γ, μ, λref; ρ, policy)
end

# The first draw has no previous velocity. Persistence applies only to refreshes.
function initialize_velocity(rng::Random.AbstractRNG, flow::AnyBoomerang, d::Integer)
    return _fresh_velocity!(rng, Vector{Float64}(undef, d), flow)
end

_fresh_velocity!(rng, θ, flow::AnyBoomerang) = ldiv!(flow.L', randn!(rng, θ))
_refresh_buffer(flow::MutableBoomerang, θ) = flow.refresh_buffer
_refresh_buffer(::Boomerang, θ) = similar(θ)

# Boomerang-specific velocity refreshment (complete refresh from Gaussian)
refresh_rate(flow::AnyBoomerang) = flow.λref
refresh_velocity!(rng::Random.AbstractRNG, ξ::SkeletonPoint, flow::AnyBoomerang) = refresh_velocity!(rng, ξ.θ, flow)
function refresh_velocity!(rng::Random.AbstractRNG, θ::AbstractVector, flow::AnyBoomerang)
    iszero(flow.ρ) && return _fresh_velocity!(rng, θ, flow)
    _persistent_refresh!(rng, θ, flow, _refresh_buffer(flow, θ))
end

function _persistent_refresh!(rng, θ, flow, scratch)
    _fresh_velocity!(rng, scratch, flow)
    ρ = flow.ρ
    θ .= ρ .* θ .+ sqrt(1 - ρ^2) .* scratch
    return θ
end

# Immutable flows can be shared across chains. Keep their temporary draw in the state cache.
_refresh_event!(rng, state, flow, cache) = refresh_velocity!(rng, state, flow)
function _refresh_event!(rng, state::PDMPState, flow::Boomerang, cache)
    iszero(flow.ρ) && return refresh_velocity!(rng, state, flow)
    _persistent_refresh!(rng, state.ξ.θ, flow, cache.tmp)
end

refresh_velocity!(rng::Random.AbstractRNG, state::StickyPDMPState,
    flow::AnyBoomerang) = draw_stratum_velocity!(rng, state, flow)

reflect!(::Random.AbstractRNG, ξ::SkeletonPoint, ∇ϕ::AbstractVector, flow::AnyBoomerang, cache) = reflect!(ξ, ∇ϕ, flow, cache)
function _covariance_mul!(out, flow::AnyBoomerang, g, tmp)
    copyto!(out,g)
    ldiv!(flow.L, out)
    ldiv!(flow.L', out)
end

function reflect!(ξ::SkeletonPoint, g::AbstractVector, flow::AnyBoomerang, cache)
    z = _covariance_mul!(cache.z, flow, g, hasproperty(cache,:tmp) ? cache.tmp : nothing)
    denom = dot(g,z)
    iszero(denom) && return nothing
    c = 2dot(ξ.θ,g)/denom
    ξ.θ .-= c .* z
    return nothing
end

reflect!(::Random.AbstractRNG, state::StickyPDMPState, ∇ϕ::AbstractVector, flow::AnyBoomerang, cache) = reflect!(state, ∇ϕ, flow, cache)

# Reference implementation retained both for non-diagonal Boomerang factors and
# for regression/benchmark comparisons with the diagonal specialization below.
function _reflect_sticky_boomerang_generic!(state::StickyPDMPState,
        ∇ϕ::AbstractVector, flow::AnyBoomerang, cache)
    free = state.free
    θ_free = view(state.ξ.θ, free)
    ∇ϕ_free = view(∇ϕ, free)

    # Active velocities follow N(0, Σ[free, free]), where Σ = Γ⁻¹.
    # Reflect in that marginal metric. A full-space reflection incorrectly
    # lets gradients of frozen coordinates weaken active-coordinate bounces.
    ΣL_free = view(flow.ΣL, free, :)
    # tmp = similar(state.ξ.θ)
    tmp = cache.tmp
    mul!(tmp, transpose(ΣL_free), ∇ϕ_free)
    z_free = view(cache.z, eachindex(θ_free))
    mul!(z_free, ΣL_free, tmp)

    denominator = dot(∇ϕ_free, z_free)
    iszero(denominator) && return nothing
    reflection_coeff = 2 * dot(θ_free, ∇ϕ_free) / denominator
    θ_free .-= reflection_coeff .* z_free
    return nothing
end

reflect!(state::StickyPDMPState, ∇ϕ::AbstractVector,
    flow::AnyBoomerang, cache) =
    _reflect_sticky_boomerang_generic!(state, ∇ϕ, flow, cache)

@inline function _reflect_sticky_diagonal!(
        state::StickyPDMPState, ∇ϕ::AbstractVector,
        diagonal::AbstractVector, cache)
    θ = state.ξ.θ
    free = state.free
    z = cache.z
    numerator = zero(promote_type(eltype(θ), eltype(∇ϕ), eltype(diagonal)))
    denominator = zero(typeof(numerator))
    @inbounds for i in eachindex(θ, ∇ϕ, free, diagonal, z)
        if free[i]
            zi = abs2(diagonal[i]) * ∇ϕ[i]
            z[i] = zi
            numerator += θ[i] * ∇ϕ[i]
            denominator += ∇ϕ[i] * zi
        end
    end
    iszero(denominator) && return nothing
    reflection_coeff = 2 * numerator / denominator
    @inbounds for i in eachindex(θ, free, z)
        free[i] && (θ[i] -= reflection_coeff * z[i])
    end
    return nothing
end

# Diagonal adaptive Boomerang stores the covariance factor directly as a
# Diagonal.  On a sticky stratum, Σ[free,free]g therefore needs only one pass;
# Boolean matrix views and the two generic matrix products are unnecessary.
function reflect!(state::StickyPDMPState, ∇ϕ::AbstractVector,
        flow::_VelocityPreservingBoomerang, cache)
    return _reflect_sticky_diagonal!(state, ∇ϕ, flow.ΣL.diag, cache)
end

function move_forward_time!(state::AbstractPDMPState, τ::Real, flow::AnyBoomerang)
    state.t[] += τ
    move_forward_time!(state.ξ, τ, flow)
    state
end

function move_forward_time!(state::StickyPDMPState, τ::Real, flow::AnyBoomerang)
    state.t[] += τ
    move_forward_time!(state.ξ, τ, flow, state.free)
    state
end

function move_forward_time!(ξ::SkeletonPoint, τ::Real, flow::AnyBoomerang, free::AbstractVector{Bool})
    x, θ = ξ.x, ξ.θ
    μ = flow.μ
    s, c = sincos(τ)
    for i in eachindex(x)
        free[i] || continue
        Δ = x[i] - μ[i]
        x[i] =  Δ*c + θ[i]*s + μ[i]
        θ[i] = -Δ*s + θ[i]*c
    end
end

function move_forward_time!(ξ::SkeletonPoint, τ::Real, flow::AnyBoomerang)
    x, θ = ξ.x, ξ.θ
    μ = flow.μ
    s, c = sincos(τ)
    for i in eachindex(x)
        Δ = x[i] - μ[i]
        x[i] =  Δ*c + θ[i]*s + μ[i]
        θ[i] = -Δ*s + θ[i]*c
    end
end

λ(ξ::SkeletonPoint, ∇ϕ::AbstractVector, flow::AnyBoomerang) = pos(dot(∇ϕ, ξ.θ))

function _reference_mul!(out::AbstractVector, flow::AnyBoomerang, x::AbstractVector)
    mul!(out, flow.Γ, x)
    return out
end

function _reference_mul!(
    out::AbstractVector,
    flow::MutableBoomerang{<:LowRankPrecision},
    x::AbstractVector,
)
    lowrank_mul!(out, flow.Γ, x, 1.0, 0.0)
    return out
end

function _boomerang_rate_and_derivative(
    state::AbstractPDMPState,
    flow::AnyBoomerang,
    grad,
    hvp,
    corrected_gradient::AbstractVector,
)
    x = state.ξ.x
    θ = state.ξ.θ
    Hθ = hvp(x, θ)
    return dot(corrected_gradient, θ), ∂λ∂t(state, corrected_gradient, Hθ, flow)
end

function rate_and_derivative(
    state::AbstractPDMPState,
    flow::AnyBoomerang,
    provider::GradHVPProvider,
)
    grad = _provider_grad(provider)
    return _boomerang_rate_and_derivative(
        state, flow, grad, _provider_hvp(provider), grad(state.ξ.x))
end

function rate_and_derivative(
    state::AbstractPDMPState,
    flow::AnyBoomerang,
    provider::GradHVPProvider,
    cached_gradient::AbstractVector,
)
    return _boomerang_rate_and_derivative(
        state, flow, _provider_grad(provider), _provider_hvp(provider), cached_gradient)
end

# With a vector-Hessian-vector provider (e.g. dependent slabs), as in
# `_get_rate_and_deriv_vhv`: `provider.vhv` is the curvature of the raw target
# gradient, and the Boomerang `∂λ∂t` subtracts the reference contribution itself.
function rate_and_derivative(state::AbstractPDMPState, flow::AnyBoomerang, provider::VHVProvider)
    ∇U = provider.grad(state.ξ.x)
    return dot(∇U, state.ξ.θ), ∂λ∂t(state, ∇U, _compute_vhv_scalar(provider, state, ∇U, flow), flow)
end

function rate_and_derivative(state::AbstractPDMPState, flow::AnyBoomerang, provider::VHVProvider,
    cached_gradient::AbstractVector)
    return dot(cached_gradient, state.ξ.θ),
        ∂λ∂t(state, cached_gradient, _compute_vhv_scalar(provider, state, cached_gradient, flow), flow)
end

function sticking_time(ξ::SkeletonPoint, flow::AnyBoomerang, i::Integer)
    x = ξ.x[i]
    θ = ξ.θ[i]
    μ = flow.μ[i]
    if iszero(μ)
        iszero(x) && iszero(θ) && return Inf
        iszero(θ) && return oftype(float(x), π / 2)
        if θ * x >= 0.0 # TODO: ispositive(θ * x) or !isnegative?
            return π - atan(x / θ)
        else
            return atan(-x / θ)
        end
    else
        u = x^2 - 2μ * x + θ^2
        u < 0 && return Inf # same here, maybe an oftype?
        denom = 2μ - x
        sqrtu = sqrt(u)
        t1 = mod(2atan(sqrtu - θ, denom), 2π)
        t2 = mod(-2atan(sqrtu + θ, denom), 2π)
        # At the boundary one of the roots is the current time.  Select the
        # other root as the next crossing; replacing the zero root with a full
        # period before taking `max` incorrectly skipped the next boundary
        # crossing for every nonzero boundary velocity.
        if iszero(x)
            next_crossing = max(t1, t2)
            return iszero(next_crossing) ? oftype(next_crossing, 2π) : next_crossing
        end
        # t = 0 means "now", not a future crossing; replace with 2π (full period)
        iszero(t1) && (t1 = oftype(t1, 2π))
        iszero(t2) && (t2 = oftype(t2, 2π))
        return min(t1, t2)
    end
end

function ab(ξ::SkeletonPoint, c::AbstractVector, flow::AnyBoomerang, cache)
    # Boomerang sampler with reference Gaussian N(μ, Γ⁻¹).
    #
    # The CORRECTED gradient is: ∇ϕ_corrected = ∇ϕ_target - Γ(x - μ)
    # The corrected rate is: λ(t) = max(0, ⟨∇ϕ_corrected(x(t)), θ(t)⟩)
    #
    # The user-provided c_val has two interpretations:
    #
    # 1. c_val = 0: The target matches the reference Gaussian exactly.
    #    In this case, ∇ϕ_corrected = 0, so the bound should be 0.
    #    Only refreshments drive exploration (correct and efficient).
    #
    # 2. c_val > 0: The target differs from the reference by at most c_val.
    #    Specifically, c_val bounds max_t |⟨∇ϕ_target(x(t)) - Γ(x(t)-μ), θ(t)⟩|.
    #    This is the bound on the CORRECTED gradient's dot product with velocity.
    #
    # Note: Unlike BPS/ZigZag, c_val for Boomerang should bound the deviation
    # from the reference, not the raw target gradient.

    c_val = maximum(c)

    # When c_val = 0, user asserts target = reference, so no bounces needed
    # When c_val > 0, it directly bounds the corrected rate
    a = c_val
    b = 0.0  # No linear growth for Boomerang (periodic dynamics)

    return (a, b, nothing)
end

function correct_gradient!(∇ϕ::AbstractVector, x::AbstractVector, ::AbstractVector, flow::AnyBoomerang, cache)
    # For Boomerang dynamics, the corrected gradient is: ∇U(x) - Γ(x - μ)
    # This ensures sampling from the correct distribution with precision Γ
    z = cache.z
    z .= x .- flow.μ
    # mul!(∇ϕ, flow.Γ, z, one(eltype(∇ϕ)), one(eltype(∇ϕ)))  # ∇ϕ += Γ(x-μ)
    mul!(∇ϕ, flow.Γ, z, -one(eltype(∇ϕ)), one(eltype(∇ϕ)))  # ∇ϕ -= Γ(x-μ)
    return ∇ϕ
end

# ─── Low-rank Boomerang method overrides ──────────────────────────────────────
# These override AnyBoomerang methods that use flow.L, flow.ΣL, or flow.Γ
# with direct operations on the LowRankPrecision structure.

"""
    LowRankMutableBoomerang

Type alias for `MutableBoomerang` with a `LowRankPrecision` Γ.
Used for method dispatch on low-rank Boomerang dynamics.
"""
const LowRankMutableBoomerang = MutableBoomerang{<:LowRankPrecision}

_fresh_velocity!(rng, θ, flow::LowRankMutableBoomerang) = lowrank_sample!(rng, θ, flow.Γ)

refresh_velocity!(rng::Random.AbstractRNG, state::StickyPDMPState,
    flow::LowRankMutableBoomerang) = draw_stratum_velocity!(rng, state, flow)

function _covariance_mul!(out, flow::LowRankMutableBoomerang, g, tmp)
    copyto!(out,g)
    lowrank_solve!(out,flow.Γ)
    out
end

function reflect!(state::StickyPDMPState, ∇ϕ::AbstractVector, flow::LowRankMutableBoomerang, cache)
    lrp = flow.Γ
    free = state.free
    θ = state.ξ.θ
    z = cache.z
    fill!(z, zero(eltype(z)))

    # z_free = Σ[free, free] ∇ϕ_free for Σ = D + VΛV'.
    coeff = lrp.buf_r1
    fill!(coeff, zero(eltype(coeff)))
    for k in eachindex(coeff), i in eachindex(free)
        free[i] && (coeff[k] += lrp.V[i, k] * ∇ϕ[i])
    end
    coeff .*= lrp.Λ
    for i in eachindex(free)
        if free[i]
            zi = lrp.D[i] * ∇ϕ[i]
            for k in eachindex(coeff)
                zi += lrp.V[i, k] * coeff[k]
            end
            z[i] = zi
        end
    end

    numerator = zero(eltype(θ))
    denominator = zero(eltype(θ))
    for i in eachindex(free)
        if free[i]
            numerator += θ[i] * ∇ϕ[i]
            denominator += ∇ϕ[i] * z[i]
        end
    end
    iszero(denominator) && return nothing
    reflection_coeff = 2 * numerator / denominator
    for i in eachindex(free)
        free[i] && (θ[i] -= reflection_coeff * z[i])
    end
    return nothing
end

function correct_gradient!(∇ϕ::AbstractVector, x::AbstractVector, ::AbstractVector, flow::LowRankMutableBoomerang, cache)
    z = cache.z
    z .= x .- flow.μ
    lowrank_mul!(∇ϕ, flow.Γ, z, -one(eltype(∇ϕ)), one(eltype(∇ϕ)))
    return ∇ϕ
end

function ∂λ∂t(state::PDMPState, ∇U_xt::AbstractVector, curvature_input, flow::AnyBoomerang)
    vt = state.ξ.θ
    xt = state.ξ.x
    f_prime_t = extract_vhv(vt, curvature_input)
    f_prime_t -= dot(vt, flow.Γ, vt)
    for i in eachindex(xt)
        f_prime_t += (flow.μ[i] - xt[i]) * ∇U_xt[i]
    end
    return f_prime_t
end

function ∂λ∂t(state::StickyPDMPState, ∇U_xt::AbstractVector, curvature_input, flow::AnyBoomerang)
    vt = state.ξ.θ
    xt = state.ξ.x
    f_prime_t = extract_vhv(vt, curvature_input)
    f_prime_t -= _face_quadform(state, flow, vt)
    for i in eachindex(xt)
        state.free[i] && (f_prime_t += (flow.μ[i] - xt[i]) * ∇U_xt[i])
    end
    return f_prime_t
end

function ∂λ∂t(state::PDMPState, ∇U_xt::AbstractVector, curvature_input, flow::LowRankMutableBoomerang)
    vt = state.ξ.θ
    xt = state.ξ.x
    f_prime_t = extract_vhv(vt, curvature_input)
    f_prime_t -= lowrank_quadform(flow.Γ, vt)
    for i in eachindex(xt)
        f_prime_t += (flow.μ[i] - xt[i]) * ∇U_xt[i]
    end
    return f_prime_t
end
