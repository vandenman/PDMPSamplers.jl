"""
    CurvatureAdaptation(logdensity_hessian; warmup_model=nothing, precision_floor=0)
    CurvatureAdaptation(ld::LogDensity, backend::ADTypes.AbstractADType; warmup_model=nothing, precision_floor=0)
    CurvatureAdaptation(sm::BridgeStan.StanModel; warmup_model=nothing, precision_floor=0)

Pass as the `adapter` to `pdmp_sample` with a continuous, mutable
Boomerang. For identity exploration use `AdaptiveBoomerang(d; scheme=:block)`
for conditionally independent blocks or `scheme=:fullrank` for dense storage.
Blocks are rediscovered from the nonzeros at the warmup mean. No nonzero
couplings are dropped. If no economical partition is found, the block
strategy warns and keeps the previous precision.
This replaces scheduled adaptation. Once at the warmup boundary, center the
reference at the time average and evaluate `logdensity_hessian(x)` there.
The callback returns the Hessian matrix of the full **log density**. Its
negative must be positive definite. Invalid curvature warns and leaves the
previous precision in place. The center still moves to the warmup mean.

Set a positive `precision_floor` to regularize curvature in the unconstrained
coordinates. When needed, add a scalar multiple of the identity, starting at
the floor and doubling until all eigenvalues exceed the floor. This preserves
the sparsity pattern. Zero disables regularization.

An optional `warmup_model` may supply subsampled gradients for the same
target and coordinates. The model passed to `pdmp_sample` drives retention.
Changing models requires grid thinning. No update occurs without warmup.
The dense factorization requires quadratic memory and cubic setup time.
"""
struct CurvatureAdaptation{F,M<:Union{Nothing,PDMPModel}} <: AbstractAdapter
    hessian::F
    warmup_model::M
    precision_floor::Float64
    regularization::Symbol
end

function CurvatureAdaptation(hessian; warmup_model::Union{Nothing,PDMPModel}=nothing,
        precision_floor::Real=0, regularization::Symbol=:global, hessian_pattern=nothing)
    floor = _check_regularization(precision_floor, regularization)
    provider = isnothing(hessian_pattern) ? hessian : _SparseHessian(hessian, hessian_pattern)
    CurvatureAdaptation(provider, warmup_model, floor, regularization)
end

CurvatureAdaptation(ld::LogDensity, backend::ADTypes.AbstractADType; kwargs...) =
    CurvatureAdaptation(x -> DI.hessian(ld.f, backend, x); kwargs...)

_copy_adapter(a::CurvatureAdaptation) = CurvatureAdaptation(_copy_callable(a.hessian);
    warmup_model=isnothing(a.warmup_model) ? nothing : copy(a.warmup_model),
    precision_floor=a.precision_floor, regularization=a.regularization)

_warmup_target(::AbstractAdapter, flow, model, alg) = model
function _warmup_target(a::CurvatureAdaptation, flow, model, alg)
    flow isa Union{BlockBoomerang,MutableBoomerang{Symmetric{Float64,Matrix{Float64}}}} ||
        throw(ArgumentError("CurvatureAdaptation requires a dense or block mutable Boomerang"))
    requires_sticky_state(alg) && throw(ArgumentError(
        "CurvatureAdaptation requires a continuous target"))
    isnothing(a.warmup_model) && return model
    alg isa GridThinningStrategy || throw(ArgumentError(
        "Changing models at warmup requires grid thinning"))
    a.warmup_model.d == model.d || throw(DimensionMismatch("warmup model dimension"))
    return a.warmup_model
end

function _curvature_factors(policy, center, flow)
    H = policy.hessian(center)
    d = length(center)
    size(H) == (d,d) || throw(DimensionMismatch("log density Hessian must be $d × $d"))
    isapprox(H,H') || return nothing
    A = flow isa BlockBoomerang || H isa SparseMatrixCSC ? sparse(Float64.(H)) : Matrix{Float64}(H)
    Q = -0.5 .* (A + A')
    all(isfinite, Q isa SparseMatrixCSC ? nonzeros(Q) : Q) || return nothing
    Q = _regularized_precision(Q, policy.precision_floor, policy.regularization)
    isnothing(Q) && return nothing
    return _factor_curvature(flow, Q)
end

function _factor_curvature(flow::BlockBoomerang, Q)
    dropzeros!(Q)
    groups, shared = _laplace_groups(Q)
    if isempty(shared) && nnz(Q) == size(Q,1)
        all(>(0),diag(Q)) || return nothing
        return BlockPrecision(Q,groups,shared,flow.Γ.prior_time), nothing,
               spdiagm(inv.(sqrt.(diag(Q))))
    end
    if isempty(groups) || isempty(shared) || 2length(shared) > size(Q,1)
        return nothing
    end
    candidate = _block_boomerang(Q,flow.μ,groups,shared,flow.Γ.prior_time,flow.λref,flow.ρ)
    return candidate.Γ, nothing, candidate.ΣL
end

function _factor_curvature(::MutableBoomerang, precision)
    Q = Symmetric(precision isa SparseMatrixCSC ? Matrix(precision) : precision)
    F = cholesky(Q; check=false)
    isposdef(F) || return nothing
    C = inv(F)
    all(isfinite,C) || return nothing
    G = cholesky(Symmetric(C); check=false)
    isposdef(G) || return nothing
    return Q, F.L, G.L
end

function _finish_adaptation!(rng, ad::ReferenceAdapter{<:CurvatureAdaptation},
                             state, flow, grad, trace_mgr, stats)
    ad.duration > 0 || return false
    center = flow.μ .+ ad.first ./ ad.duration
    all(isfinite,center) || throw(DomainError(center,"nonfinite warmup center"))
    factors = try
        _curvature_factors(ad.policy, center, flow)
    catch e
        e isa Union{DomainError,PosDefException} || rethrow()
        nothing
    end
    if isnothing(factors)
        @warn "Unusable curvature at the warmup mean. Keeping the previous Boomerang precision."
    elseif flow isa BlockBoomerang
        flow.Γ, _, flow.ΣL = factors
    else
        Q, L, ΣL = factors
        copyto!(parent(flow.Γ), parent(Q))
        copyto!(flow.L, L)
        copyto!(flow.ΣL, ΣL)
    end
    copyto!(flow.μ, center)
    _fresh_velocity!(rng,state.ξ.θ,flow)
    _invalidate_boundary_velocity_cache!(state)
    ad.updates += 1
    return true
end
