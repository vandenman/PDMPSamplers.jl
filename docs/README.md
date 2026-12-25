# Documentation development

The Julia and R guides and the R function reference are published as one site.
Documenter/VitePress builds the guides; pkgdown builds the R reference from
the R package's help files.

The published guides are listed in `docs/make.jl`. With `pagesonly = true`, draft Markdown files can remain in `docs/src/` until they are added to that list.

## Setup

Install Julia, R, Quarto, and Pandoc, then run:

```sh
docs/instantiate.sh
```

This restores the R packages recorded in `docs/renv.lock` into
`docs/renv/library` and instantiates the Julia documentation environment.
It also installs the frontend dependencies from `docs/package-lock.json`
using the Node runtime bundled with DocumenterVitepress. Builds and previews
automatically restore the npm installation if the dependency files change.
The renv bootstrap also installs locally. No R packages are installed into
your user or system library.

The R package dependencies are listed in `docs/DESCRIPTION`. Interactive R
sessions started in `docs/` activate renv automatically; the R build and
validation scripts also activate it when called directly.

## Build and preview

Use a checkout of PDMPSamplersR as the reference source:

```sh
git clone https://github.com/vandenman/PDMPSamplersR.git /path/to/PDMPSamplersR
docs/preview.sh /path/to/PDMPSamplersR
```

This builds the reference and guides if needed, checks the links after each
build, and starts VitePress. Open the local URL printed by the server.
Subsequent previews reuse the last successful build until documentation,
package sources, or build configuration change. On a rebuild, the R reference
is reused if its inputs are unchanged. Named Julia `@example` sessions use
cached outputs when their code, package sources, and dependencies are unchanged.
Prose edits therefore only rebuild the guides. The local caches live in
`docs/.cache/`.

To rebuild everything, build without starting a server, or serve an existing
build without checking it:

```sh
docs/preview.sh --build
docs/build.sh /path/to/PDMPSamplersR
docs/preview.sh --no-build
```

Use `docs/build.sh --force /path/to/PDMPSamplersR` to regenerate the reference
and execute every Julia example without starting the preview server.

The scripts work from any working directory. Instead of passing the R source
path each time, set `PDMPSAMPLERS_R_SOURCE`. By default, `docs/preview.sh`
uses `${HOME}/github/rpkgs/PDMPSamplersR`. The build and example update
scripts default to the `r-package/` checkout at the repository root, as CI does.
Set `JULIA` or `RSCRIPT` to select a different executable if needed.

Generated reference HTML is ignored by Git. The R package's `_pkgdown.yml`
supplies its reference grouping.

## Saved R example output

The Getting Started R tabs display output saved from actual runs. Local site
builds reuse it and check that it matches the example code. After changing an
R example, regenerate its output:

```sh
docs/update-examples.sh /path/to/PDMPSamplersR
```

This prepares the Julia project in `docs/examples/` and restores the separate `examples` renv profile.
It installs the checked-out R interface into that profile's library, executes the examples with knitr, and checks their estimated means and covariances.
Commit the updated files in `docs/examples/output/` with the example changes.
Ordinary local builds do not need the sampler runtime dependencies.

CI always runs this command before building, so the published site shows
output from the examples executed in that CI run. To update the examples
profile's dependency versions, start R in `docs/` with `RENV_PROFILE=examples`,
then run `renv::update()` and `renv::snapshot()`.

## Update dependencies

To intentionally update the R, Julia and npm documentation dependencies:

```sh
docs/update.sh
```

Review and commit the changes to `docs/renv.lock`, `docs/package-lock.json`
and any dependency declarations. Normal setup restores the lockfiles without
updating them. The npm overrides in `docs/package.json` keep the stable
VitePress release on a patched Vite version and a compatible Nolebase UI
release. To inspect npm advisories, run `npm audit` from `docs/`.

## Check examples

The Stan smoke script runs selected published examples with short
trajectories. The optional R mode also uses the docs renv library. To use it,
start R in `docs/` and install the R interface there with
`renv::install("/path/to/PDMPSamplersR")`. These sampler runtime dependencies
are not needed to build the site.

```sh
julia --project=docs docs/smoke/stan_workflows.jl --language julia
julia --project=docs docs/smoke/stan_workflows.jl --language r
```

## Deployment

CI uses `docs/instantiate.sh` and `docs/build.sh`, then runs
`docs/deploy.jl`. The deployment entry point also activates the R environment
and validates links before publishing. Building does not deploy.
