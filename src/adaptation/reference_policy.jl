# Only fitted references opt into this policy. The dimension-based constructors
# retain their existing warmup schemes and sticky-coordinate behavior.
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

    function ReferenceAdaptation(strategy,mean,refresh,rank,contractions,lower,upper,shrinkage,prior_time)
        strategy in (:fixed,:mean,:lowrank,:empirical) || throw(ArgumentError("unknown adaptation"))
        (strategy===:fixed && mean || strategy===:mean && !mean) &&
            throw(ArgumentError("inconsistent center update"))
        0<=contractions<=rank && rank>=1 || throw(ArgumentError("invalid rank or contractions"))
        0<lower<=1<=upper && isfinite(upper) ||
            throw(ArgumentError("variance bounds must contain one and be positive and finite"))
        0<=shrinkage<=1 || throw(ArgumentError("shrinkage must be in [0,1]"))
        isfinite(prior_time) && prior_time>0 || throw(ArgumentError("prior_time must be positive"))
        new(strategy,mean,refresh,rank,contractions,lower,upper,shrinkage,prior_time)
    end
end
