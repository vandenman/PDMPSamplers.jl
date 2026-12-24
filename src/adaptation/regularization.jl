function _check_regularization(precision_floor, method)
    floor = Float64(precision_floor)
    isfinite(floor) && floor >= 0 || throw(ArgumentError(
        "precision_floor must be finite and nonnegative"))
    method in (:global, :schur) || throw(ArgumentError("unknown regularization $method"))
    method === :schur && iszero(floor) && throw(ArgumentError(
        "Schur regularization requires a positive precision_floor"))
    floor
end

# Test shifted positive definiteness without materializing dense eigenvectors.
function _regularized_precision(Q, floor)
    iszero(floor) && return Q
    shift = 0.0
    while !isposdef(Symmetric(Q + (shift-floor)*I))
        shift = iszero(shift) ? floor : 2shift
        isfinite(shift) || return nothing
    end
    return iszero(shift) ? Q : Q + shift*I
end

# For Q - floor*I = [D B; B' C], a shared-only update can enforce
# the floor iff D is positive definite. The negative inertia is then
# entirely in C - B'*(D\B). Never form the full covariance.
function _schur_precision(Q, floor)
    A = sparse(Q)
    n = size(A,1)
    graph = copy(A)
    fill!(nonzeros(graph), 1)
    groups, shared = _laplace_groups(graph + spdiagm(ones(n)))
    if isempty(groups) || isempty(shared) || 2length(shared) > n
        return nothing, :no_partition
    end
    local_idx = reduce(vcat,groups)
    F = cholesky(Symmetric(A[local_idx,local_idx] - floor*I); check=false)
    issuccess(F) || return nothing, :indefinite_local
    B = A[local_idx,shared]
    S = Matrix(A[shared,shared]) - floor*I - B' * (F \ B)
    all(isfinite,S) || return nothing, :nonfinite_schur
    E = eigen(Symmetric(S))
    # A small safety margin keeps the corrected shifted matrix factorizable.
    margin = max(1e-7, 64eps(Float64)*maximum(abs,E.values))
    k = count(<(margin), E.values)
    k == 0 && return nothing, :unstable_schur
    U = view(E.vectors,:,1:k)
    Δ = Symmetric(U * Diagonal(margin .- E.values[1:k]) * U')
    corrected = copy(A)
    corrected[shared,shared] = Matrix(A[shared,shared]) + Δ
    isposdef(Symmetric(corrected - floor*I)) || return nothing, :unstable_schur
    return Q isa SparseMatrixCSC ? corrected : Matrix(corrected), nothing
end

function _regularized_precision(Q, floor, method)
    if method === :schur
        isposdef(Symmetric(Q - floor*I)) && return Q
        corrected, reason = _schur_precision(Q, floor)
        isnothing(reason) && return corrected
        @warn "Shared-only Schur correction unavailable. Using global precision shift." reason
    end
    return _regularized_precision(Q, floor)
end
