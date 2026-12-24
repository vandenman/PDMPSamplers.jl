# A fixed partition of coordinates into conditionally independent small blocks
# and a shared set. All indices refer to the original unconstrained coordinates.
struct BlockPrecision
    Q::SparseMatrixCSC{Float64,Int}
    groups::Vector{Vector{Int}}
    shared::Vector{Int}
    prior_time::Float64
end
Base.copy(A::BlockPrecision) = deepcopy(A)
LinearAlgebra.mul!(y::AbstractVector, A::BlockPrecision, x::AbstractVector) = mul!(y,A.Q,x)
LinearAlgebra.mul!(y::AbstractVector, A::BlockPrecision, x::AbstractVector, α::Number, β::Number) =
    mul!(y,A.Q,x,α,β)
LinearAlgebra.dot(x::AbstractVector, A::BlockPrecision, y::AbstractVector) = dot(x,A.Q,y)

# Equal closed neighborhoods identify small cliques such as a person's
# multiple latent traits. Adjacent cliques cannot both be eliminated.
function _reference_groups(Q; maxdim=8)
    neighborhoods = Dict{Vector{Int},Vector{Int}}()
    for j in axes(Q,2)
        adj = rowvals(Q)[nzrange(Q,j)]
        push!(get!(Vector{Int},neighborhoods,adj),j)
    end
    blocked = falses(size(Q,1))
    groups = Vector{Int}[]
    for (adj,g) in sort!(collect(neighborhoods),by=x->(length(first(x)),first(last(x))))
        if length(g) <= maxdim && !any(view(blocked,g))
            push!(groups,g)
            blocked[adj] .= true
        end
    end
    groups, setdiff(axes(Q,1), reduce(vcat,groups;init=Int[]))
end

# In grouped order x_g = B_g y + e_g with independent residuals e_g.
# Assemble their covariance root and restore the original coordinate order.
function _block_covariance_root(groups, shared, B, residuals, V)
    p = invperm(vcat(reduce(vcat, groups), shared))
    root(C) = sparse(cholesky(Symmetric(C)).L)
    # Avoid constructing one sparse matrix per scalar residual.
    D = if all(g -> length(g) == 1, groups)
        spdiagm([sqrt(only(C)) for C in residuals])
    else
        blockdiag(map(root, residuals)...)
    end
    S = root(V)
    return [D sparse(B) * S; spzeros(length(shared), size(B, 1)) S][p, p]
end

const BlockBoomerang = MutableBoomerang{BlockPrecision}

function _identity_block_boomerang(d, λref, ρ)
    Q = spdiagm(ones(d))
    Γ = BlockPrecision(Q, [[j] for j in 1:d], Int[], 1.)
    MutableBoomerang(Γ, zeros(d), Float64(λref), Float64(ρ), nothing, copy(Q);
        policy=_fixed_warmup_policy())
end

function _block_boomerang(precision, center; prior_time=10.0, λref=0.1, ρ=0.0)
    n = length(center)
    size(precision)==(n,n) || throw(DimensionMismatch("reference precision"))
    Q = dropzeros!(sparse(Float64.(precision)))
    issymmetric(Q) && all(isfinite,nonzeros(Q)) && all(isfinite,center) ||
        throw(ArgumentError("expected finite center and finite symmetric precision"))
    isfinite(prior_time) && prior_time > 0 || throw(ArgumentError("prior_time must be positive"))
    groups,s = _reference_groups(Q)
    _block_boomerang(Q,center,groups,s,Float64(prior_time),Float64(λref),Float64(ρ))
end

function _block_boomerang(Q,center,groups,s,prior_time,λref,ρ;policy=nothing)
    (isempty(s) || isempty(groups)) && throw(ArgumentError("no usable block partition"))
    x = reduce(vcat,groups)
    residuals = [inv(cholesky(Symmetric(Matrix(Q[g,g])))) for g in groups]
    B = -reduce(vcat,[C*Matrix(Q[g,s]) for (g,C) in zip(groups,residuals)])
    V = inv(cholesky(Symmetric(Matrix(Q[s,s]) + Q[s,x]*B)))
    ΣL = _block_covariance_root(groups,s,B,residuals,V)
    Γ = BlockPrecision(copy(Q),groups,s,Float64(prior_time))
    MutableBoomerang(Γ,collect(Float64,center),Float64(λref),Float64(ρ),nothing,ΣL;policy)
end

function refresh_velocity!(rng::Random.AbstractRNG, θ::AbstractVector, flow::BlockBoomerang)
    z = randn!(rng,flow.refresh_buffer)
    mul!(θ,flow.ΣL,z,sqrt(1-flow.ρ^2),flow.ρ)
end

_fresh_velocity!(rng, θ, flow::BlockBoomerang) =
    mul!(θ, flow.ΣL, randn!(rng, flow.refresh_buffer))

# L is a permuted square root, not triangular. Use inverse marginal scales.
function _reference_variances(flow::BlockBoomerang)
    variances = zeros(length(flow.μ))
    A = flow.ΣL
    for k in eachindex(nonzeros(A))
        variances[rowvals(A)[k]] += abs2(nonzeros(A)[k])
    end
    variances
end

function _covariance_mul!(out,flow::BlockBoomerang,g,tmp)
    mul!(tmp,transpose(flow.ΣL),g)
    mul!(out,flow.ΣL,tmp)
end

# For S = [R G; 0 V] in block-first order, S*S' is the fitted
# covariance and S^(-T) = [U 0; W D], U=R^(-T), D=V^(-T), W=-D*G'*U.
# Only the small shared and within-group matrices need dense storage.
struct BlockRefit
    shared_root::Matrix{Float64}
    shared_inverse::Matrix{Float64}
    shared_precision::Matrix{Float64}
    roots::Vector{Matrix{Float64}}
    inverses::Vector{Matrix{Float64}}
    cross::Vector{Matrix{Float64}}
    inverse_cross::Vector{Matrix{Float64}}
    precision::SparseMatrixCSC{Float64,Int}
    ΣL::SparseMatrixCSC{Float64,Int}
end

function BlockRefit(G, pattern)
    m = length(G.shared)
    # Reserve all potentially nonzero entries, including initially zero ones.
    ΣL = copy(pattern)
    Q = ΣL + sparse(transpose(pattern))
    BlockRefit(zeros(m,m),zeros(m,m),zeros(m,m),
        [zeros(length(g),length(g)) for g in G.groups],
        [zeros(length(g),length(g)) for g in G.groups],
        [zeros(length(g),m) for g in G.groups],
        [zeros(m,length(g)) for g in G.groups],Q,ΣL)
end

function _block_root!(R,U)
    F = cholesky!(Symmetric(R,:L); check=false)
    issuccess(F) || return false
    tril!(R)
    fill!(U,0.0)
    for i in axes(U,1)
        U[i,i] = 1.0
    end
    ldiv!(UpperTriangular(transpose(R)),U)
    true
end

function _fit_blocks!(ws, G, t)
    work = ws.refit
    s = G.shared
    V,D,H = work.shared_root,work.shared_inverse,work.shared_precision
    for (j,b) in enumerate(s), (i,a) in enumerate(s)
        V[i,j] = ws.second[a,b]/t - (ws.first[a]/t)*(ws.first[b]/t)
    end
    _block_root!(V,D) || return false
    mul!(H,D,D')
    for (k,g) in enumerate(G.groups)
        R,U = work.roots[k], work.inverses[k]
        B,W = work.cross[k], work.inverse_cross[k]
        for (j,b) in enumerate(s), (i,a) in enumerate(g)
            B[i,j] = ws.second[a,b]/t - (ws.first[a]/t)*(ws.first[b]/t)
        end
        rdiv!(B,UpperTriangular(transpose(V)))
        for (j,b) in enumerate(g), (i,a) in enumerate(g)
            R[i,j] = ws.second[a,b]/t - (ws.first[a]/t)*(ws.first[b]/t)
        end
        mul!(R,B,B',-1.0,1.0)
        _block_root!(R,U) || return false
        mul!(W,D,B',-1.0,0.0)
        rmul!(W,UpperTriangular(U))
        mul!(H,W,W',1.0,1.0)
    end
    true
end

# Commit after all Cholesky checks pass. Sparse patterns remain unchanged.
function _install_blocks!(flow, ws, t)
    G = flow.Γ
    s = G.shared
    work = ws.refit
    Q,S = work.precision,work.ΣL
    for (j,b) in enumerate(s), (i,a) in enumerate(s)
        S[a,b] = work.shared_root[i,j]
        Q[a,b] = work.shared_precision[i,j]
    end
    for (k,g) in enumerate(G.groups)
        R,U = work.roots[k],work.inverses[k]
        B,W = work.cross[k],work.inverse_cross[k]
        for (j,b) in enumerate(g), (i,a) in enumerate(g)
            S[a,b] = R[i,j]
            Q[a,b] = dot(view(U,i,:),view(U,j,:))
        end
        for (j,b) in enumerate(s), (i,a) in enumerate(g)
            S[a,b] = B[i,j]
            Q[a,b] = Q[b,a] = dot(view(U,i,:),view(W,j,:))
        end
    end
    flow.Γ = BlockPrecision(Q,G.groups,s,G.prior_time)
    flow.ΣL = S
    flow.μ .= ws.origin .+ ws.first ./ t
    flow
end

# Accumulate moments relative to the original center. The initial reference
# contributes prior_time units of covariance, with zero centered first moment.
struct BlockMoments
    origin::Vector{Float64}
    first::Vector{Float64}
    second::SparseMatrixCSC{Float64,Int}
    refit::BlockRefit
end

function BlockMoments(flow::BlockBoomerang)
    G = flow.Γ
    n = length(flow.μ)
    rows,cols = Int[],Int[]
    for block in G.groups
        for j in block, i in block
            push!(rows,i)
            push!(cols,j)
        end
    end
    for j in G.shared, i in 1:n
        push!(rows,i)
        push!(cols,j)
    end
    S = sparse(rows,cols,ones(length(rows)),n,n)
    refit = BlockRefit(G,S)
    # Columns of A are rows of the covariance root.
    A = sparse(transpose(flow.ΣL))
    for j in axes(S,2), k in nzrange(S,j)
        i = rowvals(S)[k]
        nonzeros(S)[k] = G.prior_time * dot(view(A,:,i),view(A,:,j))
    end
    BlockMoments(copy(flow.μ),zeros(n),S,refit)
end

function _block_segment!(ws::BlockMoments, stats, state, flow)
    stats.initialized || return
    dt = state.t[] - stats.prev_t
    sd,cd = sincos(dt)
    c2 = (dt + sd*cd)/2
    s2 = (dt - sd*cd)/2
    cs = sd^2/2
    S = ws.second
    v = stats.prev_theta
    μ = flow.μ
    x = stats.prev_x
    @inbounds for j in eachindex(x)
        aj = x[j]-μ[j]
        mj = μ[j]-ws.origin[j]
        hj = sd*aj + (1-cd)*v[j]
        ws.first[j] += hj + dt*mj
        for k in nzrange(S,j)
            i = rowvals(S)[k]
            ai = x[i]-μ[i]
            mi = μ[i]-ws.origin[i]
            hi = sd*ai + (1-cd)*v[i]
            nonzeros(S)[k] += c2*ai*aj + s2*v[i]*v[j] + cs*(ai*v[j]+aj*v[i]) +
                              mi*hj + mj*hi + dt*mi*mj
        end
    end
end

function update_boomerang!(flow::BlockBoomerang, stats::WelfordBoomerangStats,
        ::Val{:block}, ws::BlockMoments, options, can_stick, variance_floor)
    _has_data(stats) || return flow
    t = stats.total_time + flow.Γ.prior_time
    if !_fit_blocks!(ws,flow.Γ,t)
        @warn "Keeping previous Boomerang reference after singular warmup update" maxlog=1
        return flow
    end
    _install_blocks!(flow,ws,t)
end
