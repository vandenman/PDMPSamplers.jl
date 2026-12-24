include("cases.jl")
# Render the measured matrix. Run even when run.jl reports failures.
function report(input, output)
    records = readlines(input)
    columns = [(string(b),k) for k in ("continuous","sticky","aggregate") for b in (false,true)]
    matrix = Dict{Tuple{String,String},Dict{Tuple{String,String},String}}()
    rows = Tuple{String,String}[]
    counts = Dict{String,Int}()
    for line in records[2:end]
        parts = split(line, ','; keepempty=true)
        length(parts) == 12 || error("Malformed record: $line")
        s,a,b,k,_,result = parts[1:6]
        row = (s,a)
        haskey(matrix,row) || push!(rows,row)
        cells = get!(matrix,row,Dict{Tuple{String,String},String}())
        haskey(cells,(b,k)) && error("Duplicate cell: $line")
        cells[(b,k)] = result
        counts[result] = get(counts,result,0)+1
    end
    rows == [(string(s),string(a)) for (s,a) in cases] || error("Missing or unexpected rows")
    all(length(matrix[row])==length(columns) for row in rows) || error("Incomplete matrix")
    open(output,"w") do io
        println(io,"# Julia compatibility results\n")
        println(io,"Each pair of columns gives full gradients followed by batches of two. ",
            "The aggregate columns use a separate summed release clock with Gaussian slabs. ",
            "Pass means an execution check succeeded. Blocked means the expected explicit restriction was observed. ",
            "Failure requires investigation. Changed means a previously blocked route ran.\n")
        println(io,"Execution checks do not establish posterior accuracy. See the separate ",
            "balance tests in `test/compatibility/invariants.jl`.\n")
        println(io,"| Dynamics or reference | Policy | Full | Batch | Sticky full | Sticky batch | Aggregate full | Aggregate batch |")
        println(io,"|---|---|---|---|---|---|---|---|")
        for row in rows
            values = [uppercasefirst(matrix[row][key]) for key in columns]
            println(io,"| ",join([row...,values...]," | ")," |")
        end
        println(io,"\n",length(records)-1," cells. ",
            join(["$(counts[k]) $k" for k in sort!(collect(keys(counts)))],", "),".")
    end
end
report(ARGS...)
