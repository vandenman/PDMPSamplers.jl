using Documenter, DocumenterVitepress, DocumenterCitations
using PDMPSamplers

include("check_example_outputs.jl")
check_r_example_outputs()
include("cache_examples.jl")

isfile(joinpath(@__DIR__, "src", "public", "r-api", "reference", "index.html")) ||
    error("Build the R reference first: Rscript docs/build_r_reference.R /path/to/PDMPSamplersR")

makedocs(;
    sitename = "PDMPSamplers",
    authors = "Don van den Bergh",
    repo = "github.com/vandenman/PDMPSamplers.jl",
    plugins = [CitationBibliography(joinpath(@__DIR__, "src", "refs.bib"); style=:authoryear)],
    # Only publish the guides that are ready. Draft Markdown files stay in src.
    pagesonly = true,
    pages = [
        "Home" => "index.md",
        "Getting Started" => "getting-started.md",
        "What are PDMPs?" => "what-are-pdmps.md",
        "Variable Selection" => "variable-selection.md",
        "Subsampling" => "subsampling.md",
        "Julia API" => "api.md",
        "R API" => "r/reference.md",
    ],
    format = DocumenterVitepress.MarkdownVitepress(;
        repo = "github.com/vandenman/PDMPSamplers.jl",
        devbranch = "main",
        devurl = "dev",
    ),
)
