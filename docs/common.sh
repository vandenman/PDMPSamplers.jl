#!/usr/bin/env bash
# Shared paths and executable overrides for the documentation scripts.
set -euo pipefail

docs_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(dirname -- "$docs_dir")"
julia="${JULIA:-julia}"
rscript="${RSCRIPT:-Rscript}"
export RENV_PROJECT="$docs_dir"
export RENV_PATHS_LIBRARY="$docs_dir/renv/library"
export RENV_CONFIG_AUTO_SNAPSHOT=FALSE

build_stamp="$docs_dir/build/.source-fingerprint"

# Hash source paths and contents, including local edits and deleted files.
docs_build_fingerprint() {
    local r_source path
    local -a inputs=() hash=(sha256sum)
    r_source="$(cd -- "$1" && pwd -P)" || return
    if ! command -v sha256sum >/dev/null; then
        hash=(shasum -a 256)
    fi

    for path in "$repo_dir"/{Project.toml,src,ext} \
        "$docs_dir"/{src,examples/output,Project.toml,Manifest*.toml,LocalPreferences.toml} \
        "$docs_dir"/{DESCRIPTION,renv.lock,renv/activate.R,renv/settings.json} \
        "$docs_dir"/{build.sh,common.sh,make.jl,check_example_outputs.jl,build_r_reference.R,smoke/check_r_reference.R} \
        "$r_source"/{DESCRIPTION,NAMESPACE,LICENSE*,README*,NEWS*,_pkgdown.*,pkgdown,R,man,inst,src,data,vignettes}; do
        if [[ -e "$path" ]]; then
            inputs+=("$path")
        fi
    done

    {
        printf '%s\n' "$r_source" "$julia" "$rscript"
        find -L "${inputs[@]}" -path "$docs_dir/src/public/r-api" -prune -o \
            -type f -exec "${hash[@]}" {} + | LC_ALL=C sort || return 1
    } | "${hash[@]}"
}
