# For Q₀ = LL' and orthonormal U, V = L⁻ᵀU, W = LU, W'V = I.
# Apply corrections to the base operators without forming the updated matrices.
struct RelativePrecision{B}
    base::B
    V::Matrix{Float64}
    W::Matrix{Float64}
    dc::Vector{Float64}
    dq::Vector{Float64}
    ds::Vector{Float64}
    buf::Vector{Float64}
    tmp::Vector{Float64}
end
Base.copy(A::RelativePrecision) = deepcopy(A)
const RelativeBoomerang = MutableBoomerang{<:RelativePrecision}

function _relative_boomerang(base)
    n,r = length(base.μ),base.policy.rank
    A = RelativePrecision(base,zeros(n,r),zeros(n,r),zeros(r),zeros(r),zeros(r),zeros(r),zeros(n))
    MutableBoomerang(A,copy(base.μ),base.λref,base.ρ,nothing,nothing;policy=base.policy)
end

function _correction!(y,left,weights,right,x,buf,α)
    mul!(buf,transpose(right),x)
    buf .*= weights
    mul!(y,left,buf,α,1.)
end

function LinearAlgebra.mul!(y::AbstractVector,A::RelativePrecision,x::AbstractVector,α::Number,β::Number)
    mul!(y,A.base.Γ,x,α,β)
    _correction!(y,A.W,A.dq,A.W,x,A.buf,α)
end
LinearAlgebra.mul!(y::AbstractVector,A::RelativePrecision,x::AbstractVector) = mul!(y,A,x,1.,0.)
LinearAlgebra.dot(x::AbstractVector,A::RelativePrecision,y::AbstractVector) =
    dot(x,mul!(A.tmp,A,y))

function _covariance_mul!(out,flow::RelativeBoomerang,g,tmp)
    A = flow.Γ
    _covariance_mul!(out,A.base,g,tmp)
    _correction!(out,A.V,A.dc,A.V,g,A.buf,1.)
end
function _fresh_velocity!(rng,θ,flow::RelativeBoomerang)
    A = flow.Γ
    _fresh_velocity!(rng,θ,A.base)
    _correction!(θ,A.V,A.ds,A.W,θ,A.buf,1.)
end

_base_precision(G) = G
_base_precision(G::Union{BlockPrecision,SparsePrecision}) = G.Q
function _reference_variances(flow::RelativeBoomerang)
    A = flow.Γ
    _reference_variances(A.base) + abs2.(A.V)*A.dc
end

# One dense fit at the phase boundary. Store only rank-r factors afterwards.
function _fit_relative!(flow::RelativeBoomerang,C,t,p=flow.policy)
    A = flow.Γ
    L = cholesky(Symmetric(Matrix(_base_precision(A.base.Γ)))).L
    E = eigen!(Symmetric(L'*C*L))
    n,r,k = length(flow.μ),p.rank,p.contractions
    ids = vcat(1:k,n-r+k+1:n)
    U = E.vectors[:,ids]
    copyto!(A.V,U)
    ldiv!(L',A.V)
    mul!(A.W,L,U)
    weight = (1-p.shrinkage)*t/(t+p.prior_time)
    for (j,i) in enumerate(ids)
        w = 1 + weight*(E.values[i]-1)
        w = j<=k ? clamp(w,p.lower,1.) : clamp(w,1.,p.upper)
        A.dc[j] = w-1
        A.dq[j] = inv(w)-1
        A.ds[j] = sqrt(w)-1
    end
    flow
end

# Keep the Laplace origin fixed during warmup, so moments can be integrated
# directly on centered trajectories, including the first and last intervals.
mutable struct ReferenceAdapter{P} <: AbstractAdapter
    const policy::P
    const x::Vector{Float64}
    const v::Vector{Float64}
    const zero::Vector{Float64}
    const first::Vector{Float64}
    const second::Matrix{Float64}
    last::Float64
    duration::Float64
    updates::Int
end
ReferenceAdapter(n,p) = ReferenceAdapter(p,zeros(n),zeros(n),zeros(n),zeros(n),
    p isa ReferenceAdaptation && p.strategy===:lowrank ? zeros(n,n) : zeros(0,0),0.,0.,0)
_boomerang_update_count(ad::ReferenceAdapter) = ad.updates
_adaptation_update_count(ad::ReferenceAdapter) = ad.updates

_warmup_position_stats(::AbstractAdapter) = nothing
_warmup_position_stats(ad::BoomerangAdapter) = ad.stats
function _warmup_position_stats(seq::SequenceAdapter)
    for ad in seq.adapters
        stats = _warmup_position_stats(ad)
        isnothing(stats) || return stats
    end
    return nothing
end

_start_reference!(::AbstractAdapter,state,flow) = nothing
function _start_reference!(ad::BoomerangAdapter,state,flow::MutableBoomerang)
    _boomerang_stats_update!(ad.stats,state,flow)
    nothing
end
function _start_reference!(seq::SequenceAdapter,state,flow)
    foreach(seq.adapters) do ad
        _start_reference!(ad,state,flow)
    end
end
function _start_reference!(ad::ReferenceAdapter,state,flow)
    ad.x .= state.ξ.x .- flow.μ
    copyto!(ad.v,state.ξ.θ)
    if state isa StickyPDMPState
        # A frozen deviation is constant at -μ, not a harmonic orbit.
        for i in eachindex(ad.x)
            ad.zero[i] = state.free[i] ? 0.0 : ad.x[i]
        end
    end
    ad.last = state.t[]
    nothing
end
function adapt!(rng::Random.AbstractRNG,ad::ReferenceAdapter,state,flow,grad,trace_mgr;
        phase=:warmup,kwargs...)
    phase===:warmup || return
    dt = state.t[]-ad.last
    _boom_raw_S1!(ad.first,ad.x,ad.v,ad.zero,dt)
    isempty(ad.second) || _boom_raw_S11!(ad.second,ad.x,ad.v,ad.zero,dt)
    ad.duration += dt
    _start_reference!(ad,state,flow)
end

# Keep the existing finish_warmup! interface for user-provided adapters.
_finish_adaptation!(rng,ad::AbstractAdapter,args...) = finish_warmup!(ad,args...)
function _finish_adaptation!(rng,seq::SequenceAdapter,args...)
    return foldl(seq.adapters; init=false) do changed, ad
        changed | _finish_adaptation!(rng,ad,args...)
    end
end
function _finish_adaptation!(rng,ad::ReferenceAdapter,state,flow,grad,trace_mgr,stats)
    t = ad.duration
    t>0 || return false
    if flow isa RelativeBoomerang
        C = ad.second
        C ./= t
        BLAS.ger!(-1/t^2,ad.first,ad.first,C)
        _fit_relative!(flow,C,t,ad.policy)
        if state isa StickyPDMPState
            draw_stratum_velocity!(rng,state,flow)
        else
            _fresh_velocity!(rng,state.ξ.θ,flow)
        end
        _invalidate_boundary_velocity_cache!(state)
    end
    if ad.policy.mean
        divisor = t + ad.policy.prior_time
        limit = ad.policy.max_center_shift
        if isfinite(limit)
            # Bound the joint displacement in the fitted Gaussian metric.
            # For unchanged precision this caps the Gaussian KL at limit²/2.
            norm_Q = sqrt(max(0.0, dot(ad.first, flow.Γ, ad.first)))
            divisor = max(divisor, norm_Q / limit)
        end
        flow.μ .+= ad.first ./ divisor
    end
    ad.updates += 1
    true
end
