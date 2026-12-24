struct ReferenceAdaptation
    strategy::Symbol
    mean::Bool
    refresh::Bool
    rank::Int
    contractions::Int
    lower::Float64
    upper::Float64
    shrinkage::Float64
    prior_time::Float64
    max_center_shift::Float64

    function ReferenceAdaptation(strategy,mean,refresh,rank,contractions,lower,upper,shrinkage,prior_time,
                                 max_center_shift=Inf)
        strategy in (:fixed,:mean,:lowrank,:empirical) || throw(ArgumentError("unknown adaptation"))
        (strategy===:fixed && mean || strategy===:mean && !mean) &&
            throw(ArgumentError("inconsistent center update"))
        0<=contractions<=rank && rank>=1 || throw(ArgumentError("invalid rank or contractions"))
        0<lower<=1<=upper && isfinite(upper) ||
            throw(ArgumentError("variance bounds must contain one and be positive and finite"))
        0<=shrinkage<=1 || throw(ArgumentError("shrinkage must be in [0,1]"))
        isfinite(prior_time) && prior_time>0 || throw(ArgumentError("prior_time must be positive"))
        max_center_shift > 0 || throw(ArgumentError("max_center_shift must be positive"))
        strategy === :mean || isinf(max_center_shift) ||
            throw(ArgumentError("max_center_shift requires mean-only adaptation"))
        new(strategy,mean,refresh,rank,contractions,lower,upper,shrinkage,prior_time,max_center_shift)
    end
end

# Keep refresh tuning independent of the fixed, user-supplied reference.
_fixed_warmup_policy() = ReferenceAdaptation(:fixed,false,true,1,0,1.,1.,0.,1.)

function _warn_empirical_reference()
    @warn "Empirical covariance updates can underestimate posterior variance, even with a long retained run. Prefer a fixed identity or Laplace reference."
end
