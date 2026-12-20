# Postprocessing only. Integrate along the flights, never over the event index.
function _diagnostic_segments(f, trace::PDMPTrace)
    isnothing(trace.free_masks) || throw(ArgumentError("Expected a continuous Boomerang trace"))
    for j in 1:length(trace.times)-1
        f(trace.times[j],trace.times[j+1],view(trace.positions,:,j),view(trace.velocities,:,j))
    end
end

function _diagnostic_segments(f, trace::StreamingPDMPTrace)
    trace.write_events || throw(ArgumentError("Diagnostics require recorded events"))
    _foreach_streaming_segment(trace) do t,u,x,_,v,_,free
        all(free) || throw(ArgumentError("Expected a continuous Boomerang trace"))
        f(t,u,x,v)
    end
end

# Equal-duration bin averages can be combined without discretizing the flights.
# Return the estimated variance of the time average, not the long-run variance.
function _overlap_mcse2(row, avg, width)
    n = length(row)
    rolling = sum(x -> x - avg, view(row, 1:width))
    total = abs2(rolling)
    for i in width+1:n
        rolling += row[i] - row[i-width]
        total += abs2(rolling)
    end
    total / (width * (n-width) * (n-width+1))
end

function _batch_diagnostic(bins, second, method, n_batches)
    estimate = vec(mean(bins; dims=2))
    variance = max.(0.0, second .- estimate.^2)
    span = size(bins,2) ÷ n_batches
    coarse = span == 1 ? bins : dropdims(mean(reshape(bins,size(bins,1),span,n_batches);
        dims=2); dims=2)
    batch_mcse2 = vec(var(coarse; dims=2)) ./ n_batches
    mcse2 = copy(batch_mcse2)
    if method === :lugsail
        for (i,row) in enumerate(eachrow(bins))
            wide = _overlap_mcse2(row,estimate[i],span)
            narrow = _overlap_mcse2(row,estimate[i],span ÷ 3)
            mcse2[i] = 2wide - narrow
        end
    end
    # Guard against roundoff on constant-energy flights. Negative lugsail
    # estimates are possible and must never be treated as zero uncertainty.
    ess = map(variance,mcse2,second) do v,e,s
        v > 64eps(Float64)*abs(s) && isfinite(e) && e > 0 ? v/e : NaN
    end
    mcse = map((e,n) -> isfinite(n) ? sqrt(e) : NaN,mcse2,ess)
    # The ordinary B-batch ESS cannot be below B-1. Flag values within 25%
    # of this limit, also when the lugsail estimate itself looks plausible.
    near_floor = (batch_mcse2 .> 0) .& (variance .<= 1.25*(n_batches-1).*batch_mcse2)
    unresolved = near_floor .| .!isfinite.(ess)
    available = filter(isfinite,ess)
    q10 = isempty(available) ? NaN : quantile(available,0.1)
    (;estimate,variance,mcse,ess,q10,undefined=count(!isfinite,ess),unresolved)
end

"""
    boomerang_diagnostics(trace; method=:lugsail, n_batches=10, center=nothing)
    boomerang_diagnostics(chains; method=:lugsail, n_batches=10, center=nothing)

Integrate location, squared deviations and reference energy over continuous
Boomerang flights. The default center is the pooled time mean. Pass zeros for
raw second moments. Each result includes coordinate-wise MCSE, ESS and the
10th percentile of finite ESS values.

The lugsail estimate uses twice the overlapping batch variance estimate at
width T/B minus the estimate at T/(3B), with B = `n_batches` and stride T/(60B).
Use `method=:batch` for ordinary nonoverlapping batches. Undefined ESS and
nonpositive error estimates are NaN. The heuristic `unresolved` flags undefined
ESS or ordinary batch ESS within 25% of its mathematical floor B-1. Unflagged
values do not establish convergence.

With multiple independent chains, `replicate` gives equal-chain averages,
between-chain MCSE and approximate 95% Student t intervals. These assume
comparable, approximately normal chain estimates and treat the shared center
as fixed. The `spread` ratio compares observed between-chain variance with
mean predicted squared MCSE. Shared bias may escape either check. Energy
is specific to each reference and is reported only per chain.

For chains, `refreshments_per_batch` uses the observed retained count divided
by the number of batches. `low_refresh` flags fewer than ten per full window.
Each chain's `warnings` lists applicable flags, including `:unresolved_energy`
when energy ESS is undefined, near its floor, below twice B-1 or below 5%
of retained refreshments. These are screening heuristics for optimistic ESS.
For a standalone trace supply `refreshments` or these fields are missing.
"""
function boomerang_diagnostics(trace::Union{PDMPTrace,StreamingPDMPTrace};
        method::Symbol=:lugsail, n_batches::Integer=10, center=nothing,
        refreshments::Union{Nothing,Integer}=nothing)
    !isnothing(refreshments) && refreshments<0 && throw(ArgumentError("negative refreshment count"))
    flow = trace.flow
    flow isa AnyBoomerang || throw(ArgumentError("Expected a Boomerang trace"))
    n_batches >= 3 || throw(ArgumentError("At least three batches required"))
    d = length(flow.μ)
    start = first_event_time(trace)
    duration = last_event_time(trace)-start
    isfinite(duration) && duration > 0 || throw(ArgumentError("Expected positive finite duration"))
    c = isnothing(center) ? mean(trace) : center
    length(c)==d || throw(DimensionMismatch("center and trace dimensions differ"))
    all(isfinite,c) || throw(ArgumentError("Expected a finite center"))
    method in (:batch,:lugsail) || throw(ArgumentError("Expected :batch or :lugsail"))
    nbins = method === :lugsail ? Base.checked_mul(60,Int(n_batches)) : n_batches
    width = duration/nbins
    b1,b2 = zeros(d,nbins),zeros(d,nbins)
    fourth = zeros(d)
    energies = zeros(1,nbins)
    energy2 = Ref(0.0)
    delta,tmp = zeros(d),zeros(d)
    current = Ref(1)
    _diagnostic_segments(trace) do t,u,x,v
        delta .= x .- flow.μ
        E = (dot(delta,_reference_mul!(tmp,flow,delta)) +
             dot(v,_reference_mul!(tmp,flow,v)))/2
        energy2[] += (u-t)*E^2
        batch = current[]
        left = t
        while left < u
            right = batch == nbins ? u : min(u,start+batch*width)
            if right <= left
                batch += 1
                continue
            end
            sn,cs = sincos(left-t)
            dt = right-left
            sine,cosine = sincos(dt)
            for i in eachindex(delta)
                a = delta[i]*cs + v[i]*sn
                vel = v[i]*cs - delta[i]*sn
                i1,i2,i4 = _harmonic_integrals(a,vel,flow.μ[i]-c[i],dt,sine,cosine)
                b1[i,batch] += i1
                b2[i,batch] += i2
                fourth[i] += i4
            end
            energies[1,batch] += dt*E
            left = right
        end
        current[] = batch
    end
    b1 ./= width
    b2 ./= width
    location = _batch_diagnostic(b1,vec(mean(b2;dims=2)),method,n_batches)
    location.estimate .+= c
    second_moment = _batch_diagnostic(b2,fourth ./ duration,method,n_batches)
    energy = _batch_diagnostic(energies ./ width,[energy2[]/duration],method,n_batches)
    refreshments_per_batch = isnothing(refreshments) ? missing : refreshments/n_batches
    low_refresh = refreshments_per_batch < 10
    energy.unresolved[1] |= _weak_energy(only(energy.ess),n_batches,refreshments)
    warnings = Symbol[]
    low_refresh === true && push!(warnings,:low_refresh)
    only(energy.unresolved) && push!(warnings,:unresolved_energy)
    (;location,second_moment,energy,warnings,center=c,method,n_batches,duration,
        refreshments_per_batch,low_refresh)
end

_weak_energy(ess,batches,count) = ess < 2*(batches-1) ||
    (!isnothing(count) && ess < .05*count)

function _replicate_diagnostic(results,field)
    values = reduce(hcat,[getproperty(r,field).estimate for r in results])
    predicted = mean([getproperty(r,field).mcse.^2 for r in results])
    observed = vec(var(values;dims=2))
    spread = map((v,p)->p>0 ? v/p : NaN,observed,predicted)
    estimate = vec(mean(values;dims=2))
    mcse = sqrt.(observed ./ length(results))
    radius = quantile(TDist(length(results)-1),0.975) .* mcse
    (;estimate,mcse,lower=estimate.-radius,upper=estimate.+radius),spread
end

function boomerang_diagnostics(chains::PDMPChains; kwargs...)
    counts = [hasproperty(stats,:main_refreshment_events) ? stats.main_refreshment_events : nothing
        for stats in chains.stats]
    boomerang_diagnostics(chains.traces;refreshments=counts,kwargs...)
end

function boomerang_diagnostics(traces::AbstractVector{<:AbstractPDMPTrace};
        method::Symbol=:lugsail, n_batches::Integer=10, center=nothing, refreshments=nothing)
    isempty(traces) && throw(ArgumentError("Expected at least one trace"))
    lengths = [last_event_time(t)-first_event_time(t) for t in traces]
    c = isnothing(center) ? sum(w .* mean(t) for (w,t) in zip(lengths,traces))/sum(lengths) : center
    counts = isnothing(refreshments) ? fill(nothing,length(traces)) : refreshments
    length(counts)==length(traces) || throw(DimensionMismatch("one refreshment count per trace required"))
    results = [boomerang_diagnostics(t;method,n_batches,center=c,refreshments=k)
        for (t,k) in zip(traces,counts)]
    length(results)==1 && return (;chains=results,spread=nothing,replicate=nothing)
    location,locspread = _replicate_diagnostic(results,:location)
    second_moment,sqspread = _replicate_diagnostic(results,:second_moment)
    (;chains=results,spread=(location=locspread,second_moment=sqspread),
        replicate=(;location,second_moment))
end
