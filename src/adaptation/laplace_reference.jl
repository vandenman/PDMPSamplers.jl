"""A fitted Gaussian reference in the target's unconstrained coordinates."""
struct LaplaceReference{M}
    center::Vector{Float64}
    precision::M
    structure::Symbol
    fallback_reason::Union{Nothing,Symbol}
    iterations::Int
    gradient_norm::Float64
    dropped_entries::Int
    groups::Vector{Vector{Int}}
    shared::Vector{Int}
end

function Base.show(io::IO, r::LaplaceReference)
    print(io, "LaplaceReference(", length(r.center), " dimensions, ", r.structure)
    if r.structure === :block
        print(io, ", ", length(r.groups), " blocks, ", length(r.shared), " shared")
    end
    r.dropped_entries > 0 && print(io, ", ", r.dropped_entries, " entries dropped")
    isnothing(r.fallback_reason) || print(io, ", fallback=", r.fallback_reason)
    print(io, ")")
end

function _identity_reference(center, reason, iterations, residual, strict)
    strict && throw(ArgumentError("No usable Laplace fit ($reason)"))
    @warn "No usable Laplace fit. Using identity precision at the best available point. AdaptiveBoomerang defaults to empirical diagonal adaptation." reason iterations residual
    LaplaceReference(copy(center), Diagonal(ones(length(center))), :identity, reason, iterations,
        residual, 0, Vector{Int}[], Int[])
end

# For incomplete loading patterns, adjacent traits need not have identical
# neighbors. Try connected components after removing high-degree coordinates.
function _laplace_groups(pattern; maxdim=8)
    groups, shared = _reference_groups(pattern; maxdim)
    n = size(pattern,1)
    isempty(shared) && return groups, shared
    degree = diff(pattern.colptr)
    candidates = degree .<= median(degree)
    (all(candidates) || count(candidates) <= n-length(shared)) && return groups, shared
    alternative = Vector{Int}[]
    seen = .!candidates
    for j in 1:n
        seen[j] && continue
        component = [j]
        seen[j] = true
        for i in component
            for k in nzrange(pattern,i)
                v = rowvals(pattern)[k]
                if !seen[v]
                    push!(component,v)
                    seen[v] = true
                end
            end
        end
        length(component) <= maxdim || return groups, shared
        push!(alternative,sort!(component))
    end
    alternative, findall(!,candidates)
end

# Solve one column at a time to avoid materializing a dense covariance.
function _marginal_precision(F,n)
    e = zeros(n)
    values = similar(e)
    for i in 1:n
        e[i] = 1
        values[i] = inv((F \ e)[i])
        e[i] = 0
    end
    Diagonal(values)
end

function _laplace_structure(x, H, it, residual, structure, rtol, structural, strict)
    n = length(x)
    fail(reason) = _identity_reference(x,reason,it,residual,strict)
    isapprox(H,H'; rtol=1e-7) || return fail(:asymmetric_hessian)
    # A sparse AD Hessian retains structurally present entries even when the
    # value happens to vanish at the mode. Do not threshold this pattern.
    pattern = if structural
        graph = H isa SparseMatrixCSC ? copy(H) : sparse(H)
        fill!(nonzeros(graph),1)
        graph + graph'
    end
    Q = sparse(-0.5 .* (H + H'))
    dropzeros!(Q)
    diagonal = collect(diag(Q))
    all(>(0),diagonal) || return fail(:not_positive_definite)
    if structure in (:auto,:diagonal) && nnz(Q)==n && (!structural || nnz(pattern)==n)
        return LaplaceReference(x,Diagonal(diagonal),:diagonal,nothing,it,residual,
            0,Vector{Int}[],Int[])
    end
    F = cholesky(Symmetric(Q);check=false)
    issuccess(F) || return fail(:not_positive_definite)
    fit(M,kind) = LaplaceReference(x,M,kind,nothing,it,residual,0,Vector{Int}[],Int[])
    structure === :diagonal && return fit(_marginal_precision(F,n),:diagonal)
    structure === :dense && return fit(Matrix(Q),:dense)
    structure === :sparse && return fit(Q,:sparse)
    A = copy(Q)
    if !structural
        scale = sqrt.(diagonal)
        SparseArrays.fkeep!((i,j,a) -> i==j || abs(a)>rtol*scale[i]*scale[j],A)
        pattern = A
    end
    dropped = nnz(Q)-nnz(A)
    if structure === :auto && nnz(pattern)==n
        return LaplaceReference(x,Diagonal(diagonal),:diagonal,nothing,it,residual,
            dropped,Vector{Int}[],Int[])
    end
    # Block roots trade setup and storage for cheap draws. Limit automatic
    # construction to small partitions. Larger fits often favor BLAS or CSC.
    if structure === :block || n<=32
        groups, shared = _laplace_groups(pattern)
        if !isempty(shared) && !isempty(groups) && 2 * length(shared)<=n &&
                (dropped==0 || isposdef(Symmetric(A)))
            return LaplaceReference(x,A,:block,nothing,it,residual,dropped,groups,shared)
        end
        structure === :block && throw(ArgumentError("No usable positive definite block partition"))
    end
    if dropped>0
        reduced = cholesky(Symmetric(A);check=false)
        if issuccess(reduced)
            Q,F = A,reduced
        else
            dropped = 0
        end
    end
    # Estimate fill from the factor already computed for the SPD check.
    dense = nnz(Q) >= 0.45*n^2 || (n<=768 &&
        (nnz(Q) >= 0.18*n^2 || nnz(F) >= 0.25*n*(n+1)))
    LaplaceReference(x,dense ? Matrix(Q) : Q,dense ? :dense : :sparse,nothing,
        it,residual,dropped,Vector{Int}[],Int[])
end

"""
    laplace_reference(x0; logdensity_gradient, logdensity_hessian, kwargs...)
    laplace_reference(logdensity::LogDensity, x0, backend; kwargs...)
    laplace_reference(sm::BridgeStan.StanModel; x0, kwargs...)

Fit a Gaussian reference once using L-BFGS and the negative log-density
Hessian at the mode. The callbacks return (log density, gradient) and
(log density, gradient, Hessian) in unconstrained coordinates.

With `structure=:auto`, select diagonal, small block, sparse or dense factors.
Override with `:dense`, `:sparse`, `:block` (requires a suitable partition)
or `:diagonal` (matches marginal variances).
Numerical curvature entries below `rtol=1e-12` relative to the geometric
mean of the diagonal entries are pruned in automatic and block fits when positive definiteness is preserved. Sparse AD
uses the stored structural pattern. Automatic thresholds are heuristics measured
with one BLAS thread. An unfinished optimization uses local curvature at the
best finite iterate if possible. Invalid curvature falls back to identity there.
Use `strict=true` to throw on fallback. Inspect `fallback_reason` before
passing the result to `AdaptiveBoomerang`.
"""
function laplace_reference(x0::AbstractVector; logdensity_gradient, logdensity_hessian=nothing,
        structure=:auto, maxiter::Integer=200, tol=1e-6, rtol=1e-12, strict::Bool=false,
        structural::Bool=false, mode_preconditioner=nothing)
    x = collect(Float64,x0)
    n = length(x)
    n>0 && all(isfinite,x) || throw(ArgumentError("expected finite initial coordinates"))
    structure in (:auto,:diagonal,:block,:dense,:sparse) || throw(ArgumentError("unsupported structure $structure"))
    maxiter>0 || throw(ArgumentError("maxiter must be positive"))
    isfinite(tol) && tol>0 || throw(ArgumentError("tol must be positive and finite"))
    0<=rtol<1 || throw(ArgumentError("rtol must be in [0,1)"))
    it, residual = 0, Inf
    best, best_lp = copy(x), -Inf
    fail(reason) = _identity_reference(best,reason,it,residual,strict)
    isnothing(logdensity_hessian) && return fail(:missing_hessian)
    function fg!(F,G,z)
        lp,g = logdensity_gradient(z)
        length(g)==n || throw(DimensionMismatch("invalid log density gradient"))
        if lp>best_lp && isfinite(lp) && all(isfinite,g) && all(isfinite,z)
            best_lp = lp
            copyto!(best,z)
        end
        isnothing(G) || (G .= .-g)
        isnothing(F) ? nothing : -lp
    end
    try
        result = Optim.optimize(Optim.NLSolversBase.only_fg!(fg!),x,Optim.LBFGS(m=8,P=mode_preconditioner),
            Optim.Options(iterations=Int(maxiter),g_abstol=Float64(tol)))
        it = Optim.iterations(result)
        mode = Optim.minimizer(result)
        isfinite(Optim.minimum(result)) && all(isfinite,mode) || return fail(:nonfinite_mode)
        residual = Optim.g_residual(result)
        isfinite(residual) || return fail(:nonfinite_derivatives)
        reason = residual <= tol ? nothing : it>=maxiter ? :iteration_limit : :not_stationary
        if !isnothing(reason)
            strict && return fail(reason)
            mode = best
        end
        lp,g,H = logdensity_hessian(mode)
        size(H)==(n,n) && length(g)==n || throw(DimensionMismatch("invalid log density derivatives"))
        residual = norm(g,Inf)
        isfinite(lp) && isfinite(residual) && all(isfinite,H) || return fail(:nonfinite_derivatives)
        residual>tol && isnothing(reason) && (reason=:not_stationary)
        !isnothing(reason) && strict && return fail(reason)
        r = _laplace_structure(mode,H,it,residual,structure,rtol,structural,strict)
        (isnothing(reason) || r.structure===:identity) && return r
        @warn "No usable Laplace mode. Using local curvature at the best finite iterate. AdaptiveBoomerang defaults to mean and bounded low-rank expansion during warmup." reason it residual
        LaplaceReference(r.center,r.precision,r.structure,reason,it,residual,
            r.dropped_entries,r.groups,r.shared)
    catch err
        err isa Union{DomainError,PosDefException,SingularException} || rethrow()
        fail(:numerical_failure)
    end
end

function laplace_reference(ld::LogDensity, x0::AbstractVector, backend::ADTypes.AbstractADType; kwargs...)
    grad_backend = _gradient_backend(ADTypes.dense_ad(backend))
    prep = DI.prepare_gradient(ld.f,grad_backend,collect(Float64,x0))
    laplace_reference(x0; logdensity_gradient=x -> DI.value_and_gradient(ld.f,prep,grad_backend,x),
        logdensity_hessian=x -> DI.value_gradient_and_hessian(ld.f,backend,x),
        structural=backend isa ADTypes.AutoSparse, kwargs...)
end

function _validate_reference_options(prior_time,λref,ρ)
    isfinite(prior_time) && prior_time>0 || throw(ArgumentError("prior_time must be positive"))
    isfinite(λref) && λref>=0 || throw(ArgumentError("λref must be finite and nonnegative"))
    isfinite(ρ) && abs(ρ)<=1 || throw(ArgumentError("ρ must be between -1 and 1"))
end

"""
    ReferenceAdaptation(ref; adapt_mean=true, covariance=:none, adapt_refresh=false, kwargs...)

Build an immutable warmup configuration for a fitted reference. Pass it as
`adapt` to `AdaptiveBoomerang`. A successful fit defaults to one center update.
Unfinished fits with usable curvature default to bounded low-rank expansion.
Identity fallbacks default to scheduled empirical diagonal updates.
"""
function ReferenceAdaptation(ref::LaplaceReference; adapt=nothing, covariance=nothing,
        adapt_mean::Union{Nothing,Bool}=nothing, adapt_refresh::Bool=false,
        prior_time=10., rank::Integer=min(8,length(ref.center)), contractions::Integer=0,
        variance_bounds=(.85,1.5), shrinkage=0.)
    if !isnothing(adapt)
        isnothing(covariance) || throw(ArgumentError("choose either adapt or covariance"))
        adapt===false && adapt_refresh && throw(ArgumentError("adapt=false disables refresh tuning"))
        if adapt===false || adapt===:fixed || adapt===:mean
            isnothing(adapt_mean) || throw(ArgumentError("adapt already specifies the center update"))
            adapt_mean = adapt===:mean
            covariance = :none
        elseif adapt in (:empirical,:lowrank)
            covariance = adapt
        else
            throw(ArgumentError("unsupported adaptation $adapt"))
        end
    end
    if isnothing(covariance)
        covariance = ref.structure===:identity ? :empirical :
            ref.fallback_reason in (:iteration_limit,:not_stationary) ? :lowrank : :none
    end
    covariance in (:none,:empirical,:lowrank) || throw(ArgumentError("unsupported covariance $covariance"))
    center = something(adapt_mean,true)
    strategy = covariance===:none ? (center ? :mean : :fixed) : covariance
    rank<=length(ref.center) || throw(ArgumentError("rank exceeds reference dimension"))
    length(variance_bounds)==2 || throw(ArgumentError("expected two variance bounds"))
    lo,hi = variance_bounds
    ReferenceAdaptation(strategy,center,adapt_refresh,rank,contractions,
        lo,hi,shrinkage,prior_time)
end

"""
    AdaptiveBoomerang(ref::LaplaceReference; λref=0.3, ρ=0, kwargs...)

Use `adapt=false` for a fixed fit. Select `covariance=:lowrank` for a bounded
update at the warmup boundary or `:empirical` for scheduled updates. Set
`adapt_mean=false` for covariance only. Refresh tuning is opt-in.
The legacy shorthands `adapt=:mean` and `adapt=:fixed` specify the mean
themselves. A reusable `ReferenceAdaptation(ref; ...)` can replace the keywords.

Empirical updates can narrow the reference and slow variance estimation.
Only low-rank updates use relative variance bounds. The low-rank fit uses
dense moments and a single eigendecomposition. Reserve `contractions` of
the `rank` directions for decreases.
"""
function AdaptiveBoomerang(ref::LaplaceReference; λref=0.3, ρ=0., adapt=nothing, kwargs...)
    policy = if adapt isa ReferenceAdaptation
        isempty(kwargs) || throw(ArgumentError("pass warmup settings in ReferenceAdaptation"))
        adapt
    else
        ReferenceAdaptation(ref;adapt,kwargs...)
    end
    prior_time = policy.prior_time
    _validate_reference_options(prior_time,λref,ρ)
    x = copy(ref.center)
    if policy.strategy===:empirical
        ref.structure===:sparse && throw(ArgumentError(
            "Use :lowrank for sparse fits, or request structure=:block or :dense for empirical updates"))
        if ref.structure!==:identity
            @warn "Empirical covariance updates can narrow a fitted reference and slow variance estimation. Use covariance=:lowrank for bounded updates."
        end
    elseif policy.strategy===:lowrank && policy.rank>length(x)
        throw(ArgumentError("rank exceeds reference dimension"))
    end
    λ,r = Float64(λref),Float64(ρ)
    base = if ref.structure === :block
        _block_boomerang(ref.precision,x,deepcopy(ref.groups),copy(ref.shared),
            Float64(prior_time),λ,r;policy)
    elseif ref.structure === :sparse
        MutableBoomerang(SparsePrecision(ref.precision),x,λ,r,nothing,nothing;policy)
    else
        MutableBoomerang(copy(ref.precision),x,λ;ρ=r,policy)
    end
    policy.strategy===:lowrank ? _relative_boomerang(base) : base
end

function AdaptiveBoomerang(x0::AbstractVector; logdensity_gradient, logdensity_hessian=nothing,
        structure=:auto,maxiter=200,tol=1e-6,rtol=1e-12,strict=false,structural=false,kwargs...)
    ref = laplace_reference(x0;logdensity_gradient,logdensity_hessian,structure,
        maxiter,tol,rtol,strict,structural)
    AdaptiveBoomerang(ref;kwargs...)
end
