# A, B and C are stored transposed so that a row of observations occupies
# one sparse column in each predictor. All data below are read-only.
struct ProductLogitRows
    design::NTuple{3,SparseMatrixCSC{Float64,Int}}
    offsets::NTuple{3,Vector{Float64}}
    anchor::Vector{Float64}
    y::Vector{Float64}
    base::Vector{NTuple{5,Float64}}
    hcv::Bool
    adapt_anchor::Bool
end

@inline function _row_dot(M, i, x)
    z = 0.0
    @inbounds for k in nzrange(M,i)
        z += nonzeros(M)[k] * x[rowvals(M)[k]]
    end
    return z
end

@inline function _logit_product_score(a, b, c, y)
    u = exp(a)
    η = u*b + c
    isfinite(u) && isfinite(η) || throw(DomainError(η, "nonfinite product logit"))
    return u, LogExpFunctions.logistic(η) - y
end

function ProductLogitRows(design, offsets, anchor, y, hcv, adapt_anchor)
    n, d = length(y), length(anchor)
    n > 0 && d > 0 || throw(ArgumentError("empty response or anchor"))
    all(v -> v == 0 || v == 1, y) || throw(ArgumentError("expected binary responses"))
    all(isfinite, anchor) || throw(ArgumentError("nonfinite anchor"))
    matrices = map(design) do X
        size(X) == (n,d) || throw(DimensionMismatch("expected $n by $d design"))
        M = SparseMatrixCSC{Float64,Int}(sparse(transpose(X)))
        all(isfinite, nonzeros(M)) || throw(ArgumentError("nonfinite design"))
        M
    end
    shifts = map(offsets) do o
        v = o isa Real ? fill(Float64(o),n) : collect(Float64,o)
        length(v) == n || throw(DimensionMismatch("wrong offset length"))
        all(isfinite,v) || throw(ArgumentError("nonfinite offset"))
        v
    end
    return _product_rows(matrices,shifts,collect(Float64,anchor),collect(Float64,y),hcv,adapt_anchor)
end

function _product_rows(matrices,shifts,x,y,hcv,adapt_anchor)
    n = length(y)
    base = map(1:n) do i
        a,b,c = ntuple(j -> shifts[j][i] + _row_dot(matrices[j],i,x),3)
        u,k = _logit_product_score(a,b,c,y[i])
        (a,b,c,u,k)
    end
    return ProductLogitRows(matrices,shifts,x,y,base,hcv,adapt_anchor)
end

# Coefficients in the signed design basis. The second tuple is the
# directional derivative at the anchor, including the predictor curvature.
@inline function _product_coefficients(r,i,a,b,c)
    a0,b0,c0,u0,k0 = r.base[i]
    u,k = _logit_product_score(a,b,c,r.y[i])
    da = a-a0
    df = u0*(b-b0+b0*da)
    dk = abs(k0)*(1-abs(k0))*(df+(c-c0))
    return (k*u*b-k0*u0*b0,k*u-k0*u0,k-k0), (dk*u0*b0+k0*df,dk*u0+k0*u0*da,dk)
end

@inline function _add_product_row!(g,r,i,weights)
    for j in 1:3
        M = r.design[j]
        @inbounds for k in nzrange(M,i)
            g[rowvals(M)[k]] += nonzeros(M)[k]*weights[j]
        end
    end
    return g
end

function (r::ProductLogitRows)(g,x,subset,anchor)
    fill!(g,0.0)
    d = length(x)
    α = r.hcv ? d/(d+sum(j -> abs2(x[j]-anchor[j]),eachindex(x))) : 0.0
    for i in subset
        a,b,c = ntuple(j -> r.offsets[j][i]+_row_dot(r.design[j],i,x),3)
        delta,h = _product_coefficients(r,i,a,b,c)
        _add_product_row!(g,r,i,ntuple(j -> delta[j]-α*h[j],3))
    end
    return g
end

function _product_hessian(r)
    A,B,C = map(M -> sparse(transpose(M)),r.design)
    b,u,k = (getindex.(r.base,j) for j in (2,4,5))
    J = Diagonal(u.*b)*A + Diagonal(u)*B + C
    cross = A'*Diagonal(k.*u)*B
    return J'*Diagonal(abs.(k).*(1 .- abs.(k)))*J + A'*Diagonal(k.*u.*b)*A + cross + cross'
end

struct ProductLogitGradient{F,H}
    prior!::F
    base::Vector{Float64}
    anchor::Vector{Float64}
    H::H
    work::Vector{Float64}
end

Base.copy(g::ProductLogitGradient) = ProductLogitGradient(
    _copy_callable(g.prior!),g.base,g.anchor,g.H,similar(g.work))

function (f::ProductLogitGradient)(g,x)
    f.prior!(g,x)
    g .+= f.base
    if !isnothing(f.H)
        @. f.work = x - f.anchor
        d = length(x)
        mul!(g,f.H,f.work,d/(d+dot(f.work,f.work)),1.0)
    end
    return g
end

"""
    product_logit_cv(prior!, (A,B,C), y, anchor, m; offsets=(0,0,0), hcv=false, adapt_anchor=true)

Internal Bernoulli-logit row provider for logits `exp.(a) .* b .+ c`.
Each predictor uses an observation-by-parameter design and a scalar or
per-observation offset. Columns may overlap. Supply the negative log prior
gradient as `prior!(out,x)` in the same coordinates, including any Jacobian.
After positive warmup, rebuild the likelihood control variate once at the
integrated warmup mean. This includes the optional damped Hessian correction
and the residual envelope. The new anchor stays fixed throughout sampling.
Set `adapt_anchor=false` to retain the supplied anchor throughout.
Only the residual bound is analytic. Use grid thinning for the deterministic
part and validate the parameter mapping against the full target.
"""
function product_logit_cv(prior!, design::Tuple{AbstractMatrix,AbstractMatrix,AbstractMatrix},
        y::AbstractVector, anchor::AbstractVector, m::Integer;
        offsets::Tuple{Any,Any,Any}=(0,0,0), hcv::Bool=false, adapt_anchor::Bool=true)
    r = ProductLogitRows(design,offsets,anchor,y,hcv,adapt_anchor)
    return _product_cv(prior!,r,m)
end

function _product_cv(prior!,r,m)
    g = zeros(length(r.anchor))
    for (i,(_,b,_,u,k)) in enumerate(r.base)
        _add_product_row!(g,r,i,(k*u*b,k*u,k))
    end
    H = r.hcv ? _product_hessian(r) : nothing
    det = ProductLogitGradient(prior!,g,r.anchor,H,similar(g))
    return SubsampledControlVariate(det,r,ProductLogitEnvelope(r),r.anchor,m)
end

# Only read-only inputs are shared. Constructing a complete provider before
# phase initialization keeps the gradient, residual and envelope consistent.
function _retained_target(model::PDMPModel{<:SubsampledControlVariate{<:ProductLogitGradient,ProductLogitRows}}, trace, adapter)
    cv = model.grad
    r = cv.residual_oracle
    r.adapt_anchor || return model
    # A mutable center cannot be used to replay flights from earlier updates.
    stats = _warmup_position_stats(adapter)
    x = isnothing(stats) ? Statistics.mean(trace) : stats_mean(stats)
    all(isfinite,x) || throw(DomainError(x,"nonfinite control-variate anchor"))
    rows = _product_rows(r.design,r.offsets,x,r.y,r.hcv,r.adapt_anchor)
    return PDMPModel(model.d,_product_cv(cv.deterministic_gradient!.prior!,rows,cv.m))
end

mutable struct ProductLogitEnvelope <: AbstractResidualEnvelope
    rows::ProductLogitRows
    displacement::Vector{Float64}
    speed::Vector{Float64}
    totals::Vector{Float64}
    scales::Vector{Float64}
    cell_scales::Vector{Float64}
    cumulative_masses::Vector{Float64}
    left::Float64
    right::Float64
    αlo::Float64
    αhi::Float64
end

function ProductLogitEnvelope(r)
    n = length(r.y)
    ProductLogitEnvelope(r,similar(r.anchor),similar(r.anchor),ones(n),zeros(n),
        zeros(n),zeros(n),Inf,-Inf,0.0,0.0)
end

_copy_subsampling_envelope(e::ProductLogitEnvelope) = ProductLogitEnvelope(e.rows)
instrumented_envelope(e::ProductLogitEnvelope) = _copy_subsampling_envelope(e)
n_observations(e::ProductLogitEnvelope) = length(e.rows.y)
trajectory_scale_anchor(e::ProductLogitEnvelope) = e.rows.anchor
validate_subsampling_grid_envelope(::AnyBoomerang,::ProductLogitEnvelope) = nothing
_validate_subsampling_thinning_envelope(::AnyBoomerang,::ProductLogitEnvelope) = nothing
_validate_subsampling_thinning_envelope(::Union{BouncyParticle,ZigZag},::ProductLogitEnvelope) =
    throw(ArgumentError("nonlinear product logits on linear paths require GridThinningStrategy"))
draw_distinguished(rng,e::ProductLogitEnvelope,j) = j
observation_residual_bound(e::ProductLogitEnvelope,i::Integer) = e.scales[i]

function _product_box(M,i,e)
    x = v = 0.0
    @inbounds for k in nzrange(M,i)
        j = rowvals(M)[k]
        q = abs(nonzeros(M)[k])
        x += q*e.displacement[j]
        v += q*e.speed[j]
    end
    return x,v
end

# Write the corrected residual as (Δscore - α*dscore)*J₀ +
# score*ΔJ - α*score₀*dJ. The sigmoid secant and α times its derivative
# both lie in [0,1/4]. For binary y the two scores also have the same sign.
# Bound each coefficient difference by the larger magnitude before summing.
function _product_row_bound(e,i)
    A,B,C = e.rows.design
    a,va = _product_box(A,i,e)
    b,vb = _product_box(B,i,e)
    c,vc = _product_box(C,i,e)
    _,b0,_,u,k = e.rows.base[i]
    z = abs(b0)
    ex = expm1(a)
    change = u*(exp(a)*b + z*ex)
    delta = change+c
    dk = min(delta/4,1+e.αhi*abs(k)*(1-abs(k))*(u*(b+z*a)+c))
    return dk*(u*(z*va+vb)+vc) + min(1.0,abs(k)+delta/4)*(change*va+u*ex*vb)
end

function component_cell_scales!(out,e::ProductLogitEnvelope,state,flow,left,right)
    flow isa Union{AnyBoomerang,ZigZag,BouncyParticle} ||
        throw(ArgumentError("unsupported product-logit dynamics"))
    r = e.rows
    d = length(r.anchor)
    length(state.ξ.x) == d || throw(DimensionMismatch("wrong state dimension"))
    far = near = 0.0
    for j in eachindex(r.anchor)
        x,v = _trajectory_coordinate_bounds(state,flow,j,r.anchor[j],left,right)
        e.displacement[j] = x
        e.speed[j] = v
        far += x*x
        near += max(0.0,x-v*(right-left))^2
    end
    e.αlo = r.hcv ? d/(d+far) : 0.0
    e.αhi = r.hcv ? d/(d+near) : 0.0
    for i in eachindex(out,e.scales)
        out[i] = _product_row_bound(e,i)
    end
    _validate_component_scales(out,e.totals,"product logit")
    out === e.scales || copyto!(e.scales,out)
    store_residual_masses!(e,out)
    e.left,e.right = left,right
    return out
end

component_scales!(out,e::ProductLogitEnvelope,s,f,t) = component_cell_scales!(out,e,s,f,t,t)

# The grid builds a fresh cell after every change of trajectory. A proposal
# in an earlier cell needs a fresh pointwise certificate and matching masses.
function grid_residual_screen(e::ProductLogitEnvelope,s,f,t)
    e.left <= t <= e.right || component_scales!(e.scales,e,s,f,t)
    return last(e.cumulative_masses),true
end

function _product_path(M,i,state,flow,t,sn,cs)
    z = w = 0.0
    @inbounds for p in nzrange(M,i)
        j = rowvals(M)[p]
        a = nonzeros(M)[p]
        x,v = state.ξ.x[j],state.ξ.θ[j]
        if !_coordinate_is_free(state,j)
            v = 0.0
        elseif flow isa AnyBoomerang
            u = x-flow.μ[j]
            x,v = flow.μ[j]+u*cs+v*sn,v*cs-u*sn
        else
            x += t*v
        end
        z += a*x
        w += flow isa ZigZag ? abs(a*v) : a*v
    end
    return z,w
end

# A maximum of positive parts (or absolute values for ZigZag) is convex
# in the common damping weight, so both endpoints suffice for the batch.
function grid_mark_bound(e::ProductLogitEnvelope,s,f,t,subset,scale,D,M)
    @assert e.left <= t <= e.right
    sn,cs = f isa AnyBoomerang ? sincos(t) : (0.0,1.0)
    r = e.rows
    low = high = 0.0
    for i in subset
        values = ntuple(j -> _product_path(r.design[j],i,s,f,t,sn,cs),3)
        a,b,c = ntuple(j -> values[j][1]+r.offsets[j][i],3)
        delta,h = _product_coefficients(r,i,a,b,c)
        for j in 1:3
            x = values[j][2]*(delta[j]-e.αlo*h[j])
            y = values[j][2]*(delta[j]-e.αhi*h[j])
            low += f isa ZigZag ? abs(x) : x
            high += f isa ZigZag ? abs(y) : y
        end
    end
    return min(M,D+scale*max(0.0,low,high)+128eps(Float64)*max(1.0,M))
end
