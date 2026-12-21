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
    pages = [
        "Home" => "index.md",
        "Getting Started" => "getting-started.md",
        "What are PDMPs?" => "what-are-pdmps.md",
        "Variable Selection" => "variable-selection.md",
        "Subsampling" => "subsampling.md",
        "Dependent Slabs" => "dependent-slabs.md",
        "Choosing a Sampler" => "choosing-a-sampler.md",
        "Worked Examples" => [
        "Gaussian regression with adaptive dynamics" => "examples/regression.md",
        "Stan targets and variable selection" => "examples/stan-workflows.md",
        "RI-CLPM with dependent slabs" => "examples/riclpm.md",
        "Ordinal MRF subsampling" => "examples/omrf.md",
        ],
        # These are too many to show, even on a laptop there are missing elements in the ribbon
        # "Using Julia" => [
        #     "Stan models" => "julia/stan.md",
        #     "Turing.jl models" => "julia/turing.md",
        # ],
        # "Using R" => [
        #     "Overview" => "r.md",
        #     "Getting started" => "r/getting-started.md",
        #     "Stan models" => "r/stan.md",
        #     "brms models" => "r/brms.md",
        #     "Results" => "r/results.md",
        #     "Function reference" => "r/reference.md",
        # ],
        # "Extension Interface" => "extension-interface.md",
        "API" => "api.md",
    ],
    format = DocumenterVitepress.MarkdownVitepress(;
        repo = "github.com/vandenman/PDMPSamplers.jl",
        devbranch = "main",
        devurl = "dev",
    ),
)
