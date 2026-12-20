# CHOLMOD chooses a fill-reducing permutation p with Q[p,p] = L*L'.
# Retain a Julia CSC factor rather than a foreign handle for chain copying
# and streaming. Column j starts at its positive diagonal.
struct SparsePrecision
    Q::SparseMatrixCSC{Float64,Int}
    L::SparseMatrixCSC{Float64,Int}
    p::Vector{Int}
    work::Vector{Float64}
end

function SparsePrecision(Q)
    A = SparseMatrixCSC{Float64,Int}(Q)
    F = cholesky(Symmetric(A))
    L = sparse(F.L)
    @assert all(j -> rowvals(L)[L.colptr[j]] == j, axes(L,2))
    SparsePrecision(A,L,F.p,zeros(size(A,1)))
end

Base.copy(A::SparsePrecision) = deepcopy(A)
LinearAlgebra.mul!(y::AbstractVector,A::SparsePrecision,x::AbstractVector) = mul!(y,A.Q,x)
LinearAlgebra.mul!(y::AbstractVector,A::SparsePrecision,x::AbstractVector,α::Number,β::Number) =
    mul!(y,A.Q,x,α,β)
LinearAlgebra.dot(x::AbstractVector,A::SparsePrecision,y::AbstractVector) = dot(x,A.Q,y)
const SparseBoomerang = MutableBoomerang{SparsePrecision}

# Back substitution for L' z = b followed by the inverse permutation.
function _sparse_backsolve!(out,A,z)
    length(out)==length(z)==length(A.p) || throw(DimensionMismatch("sparse velocity"))
    L = A.L
    rows, vals = rowvals(L),nonzeros(L)
    @inbounds for j in length(z):-1:1
        a = z[j]
        for k in L.colptr[j]+1:L.colptr[j+1]-1
            a -= vals[k]*z[rows[k]]
        end
        z[j] = a/vals[L.colptr[j]]
        out[A.p[j]] = z[j]
    end
    out
end

function _fresh_velocity!(rng,θ,flow::SparseBoomerang)
    A = flow.Γ
    _sparse_backsolve!(θ,A,randn!(rng,A.work))
end

function _covariance_mul!(out,flow::SparseBoomerang,g,tmp)
    A = flow.Γ
    length(g)==length(tmp)==length(A.p) || throw(DimensionMismatch("sparse solve"))
    L = A.L
    rows, vals = rowvals(L),nonzeros(L)
    @inbounds for j in eachindex(A.p)
        tmp[j] = g[A.p[j]]
    end
    @inbounds for j in eachindex(A.p)
        tmp[j] /= vals[L.colptr[j]]
        for k in L.colptr[j]+1:L.colptr[j+1]-1
            tmp[rows[k]] -= vals[k]*tmp[j]
        end
    end
    _sparse_backsolve!(out,A,tmp)
end

# Selected inverse (Takahashi recursion). For j ≥ i, solve the (i,j)
# entry of L' C = inv(L) in reverse column order. The later neighbors
# of each eliminated vertex form a clique in the filled graph.
function _reference_variances(flow::SparseBoomerang)
    A = flow.Γ
    L = A.L
    rows,vals = rowvals(L),nonzeros(L)
    C = zeros(nnz(L))
    variances = similar(A.work)
    for i in reverse(axes(L,2))
        d = L.colptr[i]
        last = L.colptr[i+1]-1
        # Accumulate -C[J,J] * L[J,i] for the later neighbors J.
        # Walk each sorted column once and use symmetry for the other half.
        for k in d+1:last
            j = rows[k]
            q = L.colptr[j]
            C[k] -= C[q]*vals[k]
            for h in k+1:last
                q += 1
                while q<L.colptr[j+1] && rows[q] < rows[h]
                    q += 1
                end
                # A conversion which prunes a structural zero can leave a
                # missing clique entry. Direct solves need no fill pattern.
                if q>=L.colptr[j+1] || rows[q]!=rows[h]
                    return _sparse_variances_by_solve(flow)
                end
                C[k] -= C[q]*vals[h]
                C[h] -= C[q]*vals[k]
            end
        end
        z = inv(vals[d])
        for k in d+1:last
            C[k] /= vals[d]
            z -= vals[k]*C[k]
        end
        C[d] = z/vals[d]
        variances[A.p[i]] = C[d]
    end
    variances
end

function _sparse_variances_by_solve(flow)
    e = zeros(length(flow.μ))
    out,tmp,variances = similar(e),similar(e),similar(e)
    for i in eachindex(e)
        e[i] = 1.
        variances[i] = _covariance_mul!(out,flow,e,tmp)[i]
        e[i] = 0.
    end
    variances
end
