# Masking a full Gaussian leaves covariance Σ[F,F] on the free coordinates.
# Its inverse is Q[F,F] - Q[F,S] * inv(Q[S,S]) * Q[S,F], with S frozen.
# Factor the smaller principal matrix, using only existing operator products.
function _face_workspace(state, flow)
    scratch = state.boundary_scratch
    free = state.free
    w = scratch.face
    if isnothing(w)
        d = length(free)
        w = FacePrecision(falses(d), Int[], zeros(0,0), zeros(d), zeros(d), zeros(d),
                          nothing, zero(UInt))
        scratch.face = w
    end
    if w.source !== flow.Γ || w.generation != scratch.reference_generation || w.free != free
        w.source = nothing
        copyto!(w.free, free)
        direct = 2count(free) <= length(free)
        empty!(w.indices)
        for i in eachindex(free)
            free[i] == direct && push!(w.indices,i)
        end
        k = length(w.indices)
        if size(w.factor,1) < k
            w.factor = Matrix{Float64}(undef,k,k)
        end
        fill!(w.input,0)
        for (j,i) in enumerate(w.indices)
            w.input[i] = 1
            if direct
                _covariance_mul!(w.output,flow,w.input,w.tmp)
            else
                _reference_mul!(w.output,flow,w.input)
            end
            w.input[i] = 0
            for a in j:k
                w.factor[a,j] = w.output[w.indices[a]]
            end
        end
        k > 0 && cholesky!(Symmetric(view(w.factor,1:k,1:k),:L))
        w.source = flow.Γ
        w.generation = scratch.reference_generation
    end
    return w
end

function _face_product(state,flow,x,center)
    w = _face_workspace(state,flow)
    k = length(w.indices)
    direct = k == count(w.free)
    for i in eachindex(x)
        w.input[i] = w.free[i] ? (isnothing(center) ? x[i] : x[i]-center[i]) : 0.
    end
    direct || _reference_mul!(w.output,flow,w.input)
    if k > 0
        b = view(w.tmp,1:k)
        for (j,i) in enumerate(w.indices)
            b[j] = direct ? w.input[i] : -w.output[i]
        end
        L = LowerTriangular(view(w.factor,1:k,1:k))
        ldiv!(L,b)
        ldiv!(L',b)
        for (j,i) in enumerate(w.indices)
            w.input[i] = b[j]
        end
    end
    direct && return w.input
    k > 0 && _reference_mul!(w.output,flow,w.input)
    return w.output
end

function _correct_gradient!(g,x,θ,flow::AnyBoomerang,cache,state::StickyPDMPState)
    (flow.Γ isa Diagonal || all(state.free)) && return correct_gradient!(g,x,θ,flow,cache)
    z = _face_product(state,flow,x,flow.μ)
    for i in eachindex(g)
        state.free[i] && (g[i] -= z[i])
    end
    return g
end

# Grid probes and finite differences move x within the current face.
function (p::GradientProvider{V,F,G,C,Sticky})(x::AbstractVector) where
        {V,F<:AnyBoomerang,G,C,Sticky<:StickyPDMPState}
    g = compute_gradient!(p.gradient_strategy,x,p.cache.∇ϕx)
    _correct_gradient!(g,x,p.θ,p.flow,p.cache,p.state)
end

function _face_quadform(state,flow,v)
    if flow.Γ isa Diagonal || all(state.free)
        return flow isa LowRankMutableBoomerang ? lowrank_quadform(flow.Γ,v) : dot(v,flow.Γ,v)
    end
    dot(v,_face_product(state,flow,v,nothing))
end

const StructuredBoomerang = Union{BlockBoomerang,SparseBoomerang,RelativeBoomerang}

_sample_full_gaussian!(rng, velocity, scratch, flow::StructuredBoomerang) =
    _fresh_velocity!(rng,velocity,flow)
_gaussian_covariance_mul!(out,flow::StructuredBoomerang,x,scratch) =
    _covariance_mul!(out,flow,x,scratch.solved_θ)

function _boomerang_covariance_entry(flow::SparseBoomerang,i::Integer,j::Integer)
    e = fill!(flow.refresh_buffer,0)
    e[j] = 1
    _covariance_mul!(e,flow,e,flow.Γ.work)
    e[i]
end
function _boomerang_covariance_entry(flow::RelativeBoomerang,i::Integer,j::Integer)
    A = flow.Γ
    s = _boomerang_covariance_entry(A.base,i,j)
    for k in eachindex(A.dc)
        s += A.V[i,k]*A.dc[k]*A.V[j,k]
    end
    s
end

function reflect!(state::StickyPDMPState,g::AbstractVector,flow::StructuredBoomerang,cache)
    w = _ensure_product_boundary_scratch!(state.boundary_scratch,length(g))
    for i in eachindex(g)
        w.θA[i] = state.free[i] ? g[i] : 0.
    end
    z = _covariance_mul!(w.solved_cross,flow,w.θA,w.solved_θ)
    denom = dot(w.θA,z)
    iszero(denom) && return nothing
    v = state.ξ.θ
    a = 2dot(v,w.θA)/denom
    for i in eachindex(v)
        state.free[i] && (v[i] -= a*z[i])
    end
    nothing
end
