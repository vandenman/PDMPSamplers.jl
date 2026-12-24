# The supplied graph must cover the whole unconstrained log density, including
# priors and transformations. Stored zeros count as structural entries.
struct _BlockProbes
    graph::SparseMatrixCSC{Float64,Int}
    groups::Vector{Vector{Int}}
    shared::Vector{Int}
end

function _BlockProbes(pattern::SparseMatrixCSC, d)
    size(pattern) == (d,d) || throw(DimensionMismatch("expected a $d × $d Hessian pattern"))
    A = similar(pattern, Float64)
    fill!(nonzeros(A), 1)
    graph = A + A' + spdiagm(ones(d))
    groups, shared = _laplace_groups(graph)
    _BlockProbes(graph, groups, shared)
end

function _block_hessian(hvp!, plan::_BlockProbes, x)
    H = copy(plan.graph)
    d = size(H,1)
    length(x) == d || throw(DimensionMismatch("wrong point dimension"))
    v, y = zeros(d), zeros(d)
    shared = falses(d)
    shared[plan.shared] .= true
    # Shared columns also determine the cross-block rows by symmetry.
    for j in plan.shared
        v[j] = 1
        hvp!(y, x, v)
        v[j] = 0
        for k in nzrange(H,j)
            i = rowvals(H)[k]
            nonzeros(H)[k] = y[i]
            shared[i] || (H[j,i] = y[i])
        end
    end
    # One column per independent group can be probed simultaneously.
    for col in 1:maximum(length, plan.groups; init=0)
        fill!(v, 0)
        for g in plan.groups
            length(g) >= col && (v[g[col]] = 1)
        end
        hvp!(y, x, v)
        for g in plan.groups
            length(g) >= col || continue
            for k in nzrange(H,g[col])
                i = rowvals(H)[k]
                shared[i] || (nonzeros(H)[k] = y[i])
            end
        end
    end
    # Average numerical asymmetry without losing structurally present zeros.
    for j in axes(H,2), k in nzrange(H,j)
        i = rowvals(H)[k]
        i < j || continue
        H[j,i] = nonzeros(H)[k] = (nonzeros(H)[k] + H[j,i])/2
    end
    # Catch common pattern mistakes. A single check cannot certify the graph.
    randn!(Random.Xoshiro(1729), v)
    hvp!(y, x, v)
    all(isfinite, y) && isapprox(H*v, y; rtol=1e-5, atol=1e-7) ||
        throw(ArgumentError("Hessian probe mismatch. Check structural pattern and HVP accuracy."))
    H
end

struct _SparseHessian{F}
    hvp!::F
    plan::_BlockProbes
end
_SparseHessian(hvp!, pattern::SparseMatrixCSC) =
    _SparseHessian(hvp!, _BlockProbes(pattern, size(pattern,1)))
Base.copy(f::_SparseHessian) = _SparseHessian(_copy_callable(f.hvp!), f.plan)
(f::_SparseHessian)(x) = _block_hessian(f.hvp!, f.plan, x)
