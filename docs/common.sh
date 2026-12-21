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
cache_dir="$docs_dir/.cache"
r_reference_stamp="$cache_dir/r-reference-fingerprint"

# Hash source paths and contents, including local edits and deleted files.
docs_fingerprint() {
    local path
    local -a inputs=() hash=(sha256sum)
    if ! command -v sha256sum >/dev/null; then
        hash=(shasum -a 256)
    fi
    for path in "$@"; do
        if [[ -e "$path" ]]; then
            inputs+=("$path")
        fi
    done
    {
        printf '%s\n' "$julia" "$rscript"
        find -L "${inputs[@]}" -path "$docs_dir/src/public/r-api" -prune -o \
            -type f -exec "${hash[@]}" {} + | LC_ALL=C sort || return 1
    } | "${hash[@]}"
}

docs_r_reference_fingerprint() {
    local r_source
    r_source="$(cd -- "$1" && pwd -P)" || return
    docs_fingerprint "$docs_dir"/{DESCRIPTION,renv.lock,renv/activate.R,renv/settings.json,build_r_reference.R} \
        "$r_source"/{DESCRIPTION,NAMESPACE,LICENSE*,README*,NEWS*,_pkgdown.*,pkgdown,R,man,inst,src,data,vignettes}
}

docs_julia_examples_fingerprint() {
    docs_fingerprint "$repo_dir"/{Project.toml,src,ext,LocalPreferences.toml} \
        "$docs_dir"/{Project.toml,Manifest*.toml,LocalPreferences.toml,make.jl,cache_examples.jl,src/public}
}

docs_npm() {
    "$julia" --project="$docs_dir" -e '
        using DocumenterVitepress: node, npm
        cd(ARGS[1]) do
            node(; adjust_PATH=true, adjust_LIBPATH=true) do _
                run(`$(npm) $(ARGS[2:end])`)
            end
        end
    ' "$docs_dir" "$@"
}

docs_ensure_npm() {
    local fingerprint stamp="$docs_dir/node_modules/.docs-fingerprint"
    if [[ ! -f "$docs_dir/package.json" || ! -f "$docs_dir/package-lock.json" ]]; then
        echo "Missing npm package manifest or lockfile in $docs_dir" >&2
        return 1
    fi
    fingerprint="$(docs_fingerprint "$docs_dir"/{package.json,package-lock.json})"
    if [[ -s "$stamp" && "$fingerprint" == "$(< "$stamp")" &&
          -f "$docs_dir/node_modules/vitepress/bin/vitepress.js" ]]; then
        return
    fi
    docs_npm ci --no-fund
    printf '%s\n' "$fingerprint" > "$stamp"
}

docs_build_fingerprint() {
    local r_source
    r_source="$(cd -- "$1" && pwd -P)" || return
    docs_fingerprint "$repo_dir"/{Project.toml,src,ext,LocalPreferences.toml} \
        "$docs_dir"/{src,examples/output,Project.toml,Manifest*.toml,LocalPreferences.toml} \
        "$docs_dir"/{DESCRIPTION,renv.lock,renv/activate.R,renv/settings.json,package.json,package-lock.json} \
        "$docs_dir"/{build.sh,common.sh,make.jl,cache_examples.jl,check_example_outputs.jl,build_r_reference.R,smoke/check_r_reference.R} \
        "$r_source"/{DESCRIPTION,NAMESPACE,LICENSE*,README*,NEWS*,_pkgdown.*,pkgdown,R,man,inst,src,data,vignettes}
}
