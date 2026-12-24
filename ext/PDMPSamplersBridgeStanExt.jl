module PDMPSamplersBridgeStanExt

using PDMPSamplers
using BridgeStan
import JSON
using Base.Libc.Libdl: dlsym, dlpath
import PDMPSamplers: PDMPModel, FullGradient, _SupportBoundaryProbeError, _last_gradient_potential, _potential_available, _potential

struct StanCurvature{T}
    sm::BridgeStan.StanModel
    probes::T
    hvp::Symbol
end

function StanCurvature(sm; hessian_pattern=nothing, hvp=:bridgestan)
    hvp in (:bridgestan, :finite_difference) || throw(ArgumentError("unknown HVP method $hvp"))
    if isnothing(hessian_pattern)
        hvp === :bridgestan || throw(ArgumentError("finite difference HVP requires hessian_pattern"))
        return StanCurvature(sm, nothing, hvp)
    end
    # The pattern describes the whole unconstrained target, including priors.
    # BridgeStan itself exposes no structural sparsity information.
    plan = PDMPSamplers._BlockProbes(hessian_pattern, BridgeStan.param_unc_num(sm))
    StanCurvature(sm, plan, hvp)
end

Base.copy(f::StanCurvature) = StanCurvature(
    BridgeStan.StanModel(dlpath(f.sm.lib), f.sm.data, f.sm.seed; warn=false), f.probes, f.hvp)

(f::StanCurvature{Nothing})(x) = last(BridgeStan.log_density_hessian(f.sm,x))

function (f::StanCurvature)(x)
    if f.hvp === :bridgestan
        return PDMPSamplers._block_hessian(f.probes, x) do out, q, v
            BridgeStan.log_density_hessian_vector_product!(f.sm, q, v, out)
        end
    end
    point, minus = similar(x), similar(x)
    scale = cbrt(eps(Float64))*max(1.,maximum(abs,x))
    PDMPSamplers._block_hessian(f.probes, x) do out, q, v
        h = scale / maximum(abs,v)
        @. point = q + h*v
        BridgeStan.log_density_gradient!(f.sm, point, out)
        @. point = q - h*v
        BridgeStan.log_density_gradient!(f.sm, point, minus)
        @. out = (out - minus)/(2h)
    end
end

function PDMPSamplers.CurvatureAdaptation(sm::BridgeStan.StanModel;
        hessian_pattern=nothing, hvp=:bridgestan, kwargs...)
    PDMPSamplers.CurvatureAdaptation(StanCurvature(sm; hessian_pattern, hvp); kwargs...)
end

function PDMPSamplers.initial_position(sm::BridgeStan.StanModel;
        x0=zeros(BridgeStan.param_unc_num(sm)), kwargs...)
    PDMPSamplers.initial_position(x0;
        logdensity_gradient=x -> BridgeStan.log_density_gradient(sm,x), kwargs...)
end

function _stan_reference(build, sm; x0=zeros(BridgeStan.param_unc_num(sm)),
        hessian_pattern=nothing, hvp=:bridgestan, kwargs...)
    curvature = StanCurvature(sm; hessian_pattern, hvp)
    gradient = x -> BridgeStan.log_density_gradient(sm,x)
    hessian = isnothing(hessian_pattern) ? (x -> BridgeStan.log_density_hessian(sm,x)) :
        (x -> (gradient(x)..., curvature(x)))
    build(x0; logdensity_gradient=gradient, logdensity_hessian=hessian,
        structural=!isnothing(hessian_pattern), kwargs...)
end

PDMPSamplers.laplace_reference(sm::BridgeStan.StanModel; kwargs...) =
    _stan_reference(PDMPSamplers.laplace_reference, sm; kwargs...)
PDMPSamplers.AdaptiveBoomerang(sm::BridgeStan.StanModel; kwargs...) =
    _stan_reference(PDMPSamplers.AdaptiveBoomerang, sm; kwargs...)

# ── FastBridgeStanModel ──────────────────────────────────────────────────────
# Eliminates per-call overhead from BridgeStan: caches dlsym function pointers
# and pre-allocates Ref{Float64}/Ref{Cstring} buffers that are reused across
# millions of gradient/HVP evaluations.

struct BridgeStanCallError <: _SupportBoundaryProbeError
    operation::Symbol
    code::Cint
    message::String
end

function Base.showerror(io::IO, err::BridgeStanCallError)
    print(io, "BridgeStan ", err.operation, " failed (code ", err.code, ")")
    isempty(err.message) || print(io, ": ", err.message)
end

struct FastBridgeStanModel
    # all the pointers are "owned" by the StanModel, so we keep it here to avoid it from going out of scope
    owner::BridgeStan.StanModel
    lib::Ptr{Nothing}
    stanmodel::Ptr{BridgeStan.StanModelStruct}
    log_density_fn::Ptr{Nothing}
    grad_fn::Ptr{Nothing}
    hvp_fn::Ptr{Nothing}
    free_error_fn::Ptr{Nothing}
    lp::Base.RefValue{Float64}
    potential_lp::Base.RefValue{Float64}
    err::Base.RefValue{Cstring}
    d::Int
end

function FastBridgeStanModel(sm::BridgeStan.StanModel)
    d = BridgeStan.param_unc_num(sm)
    log_density_fn = dlsym(sm.lib, :bs_log_density)
    grad_fn = dlsym(sm.lib, :bs_log_density_gradient)
    hvp_fn = dlsym(sm.lib, :bs_log_density_hessian_vector_product)
    free_error_fn = dlsym(sm.lib, :bs_free_error_msg)
    lp = Ref(0.0)
    potential_lp = Ref(0.0)
    err = Ref{Cstring}(C_NULL)
    FastBridgeStanModel(sm, sm.lib, sm.stanmodel, log_density_fn, grad_fn, hvp_fn, free_error_fn, lp, potential_lp, err, d)
end

function _take_bridgestan_error_message!(m::FastBridgeStanModel)
    ptr = m.err[]
    m.err[] = C_NULL
    ptr == C_NULL && return ""
    try
        return unsafe_string(ptr)
    finally
        @ccall $(m.free_error_fn)(ptr::Cstring)::Cvoid
    end
end

function fast_potential(m::FastBridgeStanModel, q::Vector{Float64})
    m.potential_lp[] = 0.0
    m.err[] = C_NULL
    rc = @ccall $(m.log_density_fn)(
        m.stanmodel::Ptr{BridgeStan.StanModelStruct},
        true::Bool, true::Bool,
        q::Ref{Cdouble}, m.potential_lp::Ref{Cdouble},
        m.err::Ref{Cstring},
    )::Cint
    if rc != 0
        throw(BridgeStanCallError(:log_density, rc, _take_bridgestan_error_message!(m))) # COV_EXCL_LINE
    end
    return -m.potential_lp[]
end

function Base.copy(m::FastBridgeStanModel)
    # BridgeStan.StanModel is explicitly not thread-safe. PDMP multi-chain
    # sampling copies the model before spawning chains, so make that copy own a
    # fresh C++ model instance rather than sharing m.stanmodel.
    sm = BridgeStan.StanModel(dlpath(m.owner.lib), m.owner.data, m.owner.seed; warn=false)
    return FastBridgeStanModel(sm)
end

function fast_log_density_gradient!(m::FastBridgeStanModel, q::Vector{Float64}, out::Vector{Float64})
    m.lp[] = 0.0
    m.err[] = C_NULL
    rc = @ccall $(m.grad_fn)(
        m.stanmodel::Ptr{BridgeStan.StanModelStruct},
        true::Bool, true::Bool,
        q::Ref{Cdouble}, m.lp::Ref{Cdouble}, out::Ref{Cdouble},
        m.err::Ref{Cstring},
    )::Cint
    if rc != 0
        throw(BridgeStanCallError(:gradient, rc, _take_bridgestan_error_message!(m))) # COV_EXCL_LINE
    end
    return out
end

function fast_log_density_hvp!(m::FastBridgeStanModel, q::Vector{Float64}, v::Vector{Float64}, out::Vector{Float64})
    m.lp[] = 0.0
    m.err[] = C_NULL
    rc = @ccall $(m.hvp_fn)(
        m.stanmodel::Ptr{BridgeStan.StanModelStruct},
        true::Bool, true::Bool,
        q::Ref{Cdouble}, v::Ref{Cdouble},
        m.lp::Ref{Cdouble}, out::Ref{Cdouble},
        m.err::Ref{Cstring},
    )::Cint
    if rc != 0
        throw(BridgeStanCallError(:hvp, rc, _take_bridgestan_error_message!(m))) # COV_EXCL_LINE
    end
    return out
end

struct BridgeStanGradient{M<:FastBridgeStanModel} <: Function
    model::M
end

function (g::BridgeStanGradient)(out::Vector{Float64}, x::Vector{Float64})
    fast_log_density_gradient!(g.model, x, out)
    out .= .-out
    return out
end

Base.copy(g::BridgeStanGradient) = BridgeStanGradient(copy(g.model))
PDMPSamplers._copy_callable(g::BridgeStanGradient) = copy(g)
_potential_available(::BridgeStanGradient) = true
_potential(g::BridgeStanGradient, x::Vector{Float64}) = fast_potential(g.model, x)
_last_gradient_potential(g::BridgeStanGradient) = -g.model.lp[]

struct BridgeStanHVP{M<:FastBridgeStanModel,V<:Vector{Float64}} <: Function
    model::M
    out::V
end

function (h::BridgeStanHVP)(x::Vector{Float64}, v::Vector{Float64})
    fast_log_density_hvp!(h.model, x, v, h.out)
    h.out .= .-h.out
    return h.out
end

Base.copy(h::BridgeStanHVP) = BridgeStanHVP(copy(h.model), similar(h.out))
PDMPSamplers._copy_callable(h::BridgeStanHVP) = copy(h)

# ── PDMPModel constructors ───────────────────────────────────────────────────

"""
    PDMPModel(sm::BridgeStan.StanModel; hvp::Bool=false)

Construct a `PDMPModel` from a BridgeStan StanModel.

BridgeStan provides compiled Stan models with efficient gradient computations.
This constructor wraps the model's log density gradient function for use with PDMP samplers.

Uses `FastBridgeStanModel` internally to cache function pointers and pre-allocate
buffers, eliminating per-call dlsym/allocation overhead.

When `hvp=false` (default), directional curvature is computed via scalar finite
differences (`FiniteDiffVHV`), which reuses the base gradient from the rate
computation and adds only one extra gradient call per grid point. When `hvp=true`,
Stan's compiled Hessian-vector product is used instead.

# Arguments
- `sm::BridgeStan.StanModel`: A compiled Stan model
- `hvp::Bool=false`: Whether to use Stan's compiled HVP for curvature

# Example
```julia
using BridgeStan, PDMPSamplers

# Assume you have a compiled Stan model
sm = StanModel("path/to/model.so", "path/to/data.json")
pdmp_model = PDMPModel(sm)

flow = ZigZag(...)
alg = GridThinningStrategy()
trace, stats = only(pdmp_sample(x0, flow, pdmp_model, alg, 0.0, 10_000.0))
```

# Notes
- BridgeStan works in the unconstrained parameter space
- The model automatically handles the appropriate transformations
- Gradients are computed efficiently through Stan's autodiff system
"""
function PDMPModel(sm::BridgeStan.StanModel; hvp::Bool=false)

    fsm = FastBridgeStanModel(sm)
    d = fsm.d

    grad_f! = BridgeStanGradient(fsm)

    if hvp
        hvp_f = BridgeStanHVP(fsm, zeros(d))
        return PDMPModel(d, FullGradient(grad_f!), hvp_f, false)
    end

    return PDMPModel(d, FullGradient(grad_f!))
end

"""
    PDMPModel(model_path::String, data_path::String=""; kwargs...)

Construct a `PDMPModel` by loading a Stan model from a source or shared-library path.

This is a convenience constructor that first creates a BridgeStan.StanModel
and then constructs the PDMPModel from it. HVP is disabled by default since
finite-difference curvature is faster for BridgeStan models.

# Arguments
- `model_path::String`: Path to the compiled Stan model (.so file)
- `data_path::String=""`: Optional path to a JSON data file, or a JSON string
- `kwargs...`: Additional keyword arguments passed to `BridgeStan.StanModel`

# Example
```julia
using PDMPSamplers

pdmp_model = PDMPModel("model.stan", "data.json")
```
"""
function PDMPModel(model_path::String, data_path::String=""; hvp::Bool=false, kwargs...)
    sm = BridgeStan.StanModel(model_path, data_path; kwargs...)
    return PDMPModel(sm; hvp=hvp)
end

# Stan's JSON arrays are nested by the first dimension (rows for matrices).
# JSON.jl normally nests Julia arrays by the last dimension.
_stan_json_data(x) = x
_stan_json_data(x::Bool) = Int(x)
_stan_json_data(x::NamedTuple) = map(_stan_json_data, x)
_stan_json_data(x::AbstractDict) = Dict(k => _stan_json_data(v) for (k, v) in x)
_stan_json_data(x::Tuple) = map(_stan_json_data, x)
_stan_json_data(x::AbstractVector) = map(_stan_json_data, x)
_stan_json_data(x::AbstractArray{T,0}) where {T} = _stan_json_data(x[])
function _stan_json_data(x::AbstractArray)
    return [_stan_json_data(selectdim(x, 1, i)) for i in axes(x, 1)]
end

"""
    PDMPModel(model_path::String, data::Union{NamedTuple,AbstractDict}; hvp=false, kwargs...)

Construct a Stan-backed model from Julia data. The field names or dictionary keys
are the Stan data variable names. Vectors, matrices, and higher-dimensional arrays
are encoded as JSON arrays in Stan's dimension order. BridgeStan receives the JSON
string directly. Additional keywords are forwarded to `BridgeStan.StanModel`.

```julia
model = PDMPModel("regression.stan", (N=length(y), y=y))
```
"""
function PDMPModel(model_path::String, data::Union{NamedTuple,AbstractDict}; hvp::Bool=false, kwargs...)
    return PDMPModel(model_path, JSON.json(_stan_json_data(data)); hvp, kwargs...)
end

# TODO: move these to the R package only
# Precompile entry-point signatures.
# We cannot invoke these (no .so on disk at precompile time), but recording
# the specialisations caches the inference work for these constructors.
# import PrecompileTools
# PrecompileTools.@compile_workload begin
#     precompile(PDMPModel, (BridgeStan.StanModel,))
#     precompile(PDMPModel, (String, String))
#     precompile(PDMPModel, (String,))
# end

end # module
