# Run separately from the fast tests. The cross product compiles many sampler types.
module Compatibility
include("fixture.jl")

function check(s,a,batch,kind,N)
    sticky = kind != :continuous
    warm = a in (:fixed,:laplace) ? 0. : 8.
    adapter = a == :curvature ? CurvatureAdaptation(x -> -Q;precision_floor=0.25) : P.NoAdaptation()
    for seed in (408,409)
        counts = exercise(dynamics(s,a),target(batch),strategy(kind,N),adapter,warm,seed)
        freezes,releases,subsets,updates = counts
        @assert batch ? subsets>0 : subsets==0
        @assert warm>0 ? updates>0 : updates==0
        # A short path may release once without ever revisiting the face.
        if sticky && min(freezes,releases)==0
            seed == 408 && continue
            error("sticky transitions not exercised with either seed")
        end
        @assert sticky || freezes==releases==0
        return seed,counts
    end
end

function restriction(s,a,kind)
    s == :sparse && a == :fitted_empirical && return "Use :lowrank for sparse fits"
    kind == :continuous && return nothing
    a == :curvature && return "CurvatureAdaptation requires a continuous target"
    s == :block && a == :fitted_empirical && return "Block adaptation currently requires a continuous target"
    nothing
end

function probe(io,s,a,batch,kind,N)
    expected = restriction(s,a,kind)
    seed,counts = 0,(0,0,0,0)
    status,detail = :pass,""
    try
        seed,counts = check(s,a,batch,kind,N)
        if expected !== nothing
            status,detail = :changed,"unexpected success, check restriction"
        end
    catch err
        err isa InterruptException && rethrow()
        detail = first(split(sprint(showerror,err),'\n'))
        status = expected !== nothing && err isa ArgumentError && occursin(expected,detail) ?
            :blocked : :failure
        status == :failure && println(stderr,(s,a,batch,kind)," ",detail)
    end
    println(io,join((s,a,batch,kind,N,status,seed,counts...,replace(detail,','=>' ')),','))
    flush(io)
    status
end

function audit(path)
    open(path,"w") do io
        println(io,"flow,policy,batch,selection,grid,status,seed,freezes,releases,subsets,updates,detail")
        @testset "Julia compatibility" begin
            for (s,a) in cases, batch in (false,true), kind in (:continuous,:sticky,:aggregate)
                status = probe(io,s,a,batch,kind,8)
                @test status in (:pass,:blocked)
            end
        end
    end
end
audit(only(ARGS))
end
