using SHA, Serialization, Markdown

const EXAMPLE_FINGERPRINT = get(ENV, "PDMPSAMPLERS_DOCS_EXAMPLE_FINGERPRINT", "")
const FORCE_EXAMPLES = get(ENV, "PDMPSAMPLERS_DOCS_FORCE", "false") == "true"
const EXAMPLE_CACHE_DIR = joinpath(@__DIR__, ".cache", "examples")
const CachedExampleElement = Union{Documenter.MarkdownAST.CodeBlock, Documenter.MultiOutputElement}
const CachedExampleOutputs = Vector{Vector{CachedExampleElement}}

mutable struct ExampleSession
    path::String
    count::Int
    next::Int
    reused::Bool
    valid::Bool
    outputs::CachedExampleOutputs
end

function example_session(page, name, blocks)
    # Named examples share a sandbox, so cache all its blocks together. Include
    # hidden code, block order, package sources, dependencies and Julia version.
    key = bytes2hex(sha256(repr((EXAMPLE_FINGERPRINT, VERSION, Sys.MACHINE,
                               page.source, name, blocks))))
    path = joinpath(EXAMPLE_CACHE_DIR, key * ".jls")
    if !FORCE_EXAMPLES && isfile(path)
        outputs = try
            deserialize(path)
        catch err
            @warn "Could not read cached examples; rerunning" path exception=err
            nothing
        end
        if outputs isa CachedExampleOutputs && length(outputs) == length(blocks)
            @info "Reusing Julia examples" page=page.source session=name
            return ExampleSession(path, length(blocks), 1, true, true, outputs)
        end
    end
    @info "Running Julia examples" page=page.source session=name
    return ExampleSession(path, length(blocks), 1, false, true, CachedExampleOutputs())
end

function example_sessions(page)
    ast = convert(Documenter.MarkdownAST.Node, Markdown.parse(read(page.source, String)))
    groups = Dict{String, Vector{String}}()
    for node in Documenter.AbstractTrees.PreOrderDFS(ast)
        block = node.element
        block isa Documenter.MarkdownAST.CodeBlock || continue
        if startswith(block.info, "@example")
            name = match(r"^@example\s+([\w-]+)$", block.info)
            isnothing(name) && return Dict{String, ExampleSession}()
            push!(get!(groups, name[1], String[]), block.code)
        elseif startswith(block.info, "@eval")
            # The saved R output blocks are independent of Julia sessions.
            (block.info == "@eval" && occursin(r"^Main\.r_example_output\(\"\w+\"\)$", strip(block.code))) ||
                return Dict{String, ExampleSession}()
        elseif any(prefix -> startswith(block.info, prefix), ("@meta", "@setup", "@repl"))
            # These blocks may modify the example sandbox or its evaluation settings.
            return Dict{String, ExampleSession}()
        end
    end
    return Dict(name => example_session(page, name, blocks) for (name, blocks) in groups)
end

function save_example_session(session::ExampleSession)
    mkpath(EXAMPLE_CACHE_DIR)
    # Publish only complete, successful sessions. Documenter still handles
    # output rendering, including hidden lines, HTML, and image MIME types.
    mktemp(EXAMPLE_CACHE_DIR) do path, io
        serialize(io, session.outputs)
        close(io)
        mv(path, session.path; force=true)
    end
end

abstract type CachedExamples <: Documenter.Expanders.NestedExpanderPipeline end
Documenter.Selectors.order(::Type{CachedExamples}) = 7.9
Documenter.Selectors.matcher(::Type{CachedExamples}, node, page, doc) =
    !isempty(EXAMPLE_FINGERPRINT) && !Documenter.is_draft(doc, page) &&
    Documenter.Selectors.matcher(Documenter.Expanders.ExampleBlocks, node, page, doc)

function Documenter.Selectors.runner(::Type{CachedExamples}, node, page, doc)
    sessions = get!(page.globals.meta, :PDMPExampleSessions) do
        example_sessions(page)
    end
    name = match(r"^@example\s+([\w-]+)$", node.element.info)
    session = isnothing(name) ? nothing : get(sessions, name[1], nothing)
    if isnothing(session)
        return Documenter.Selectors.runner(Documenter.Expanders.ExampleBlocks, node, page, doc)
    end

    if session.reused
        node.element = Documenter.MultiOutput(node.element)
        append!(node.children, Documenter.MarkdownAST.Node.(session.outputs[session.next]))
    else
        Documenter.Selectors.runner(Documenter.Expanders.ExampleBlocks, node, page, doc)
        if node.element isa Documenter.MultiOutput
            push!(session.outputs, CachedExampleElement[child.element for child in node.children])
        else
            session.valid = false
        end
        if session.valid && session.next == session.count
            save_example_session(session)
        end
    end
    session.next += 1
    return nothing
end
