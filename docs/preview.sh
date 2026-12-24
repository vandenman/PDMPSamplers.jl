#!/usr/bin/env bash
# Rebuild stale documentation and start VitePress.
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

usage="Usage: docs/preview.sh [--build] [path/to/PDMPSamplersR] | --no-build"
if [[ "${1:-}" == --no-build ]]; then
    shift
    if [[ $# -ne 0 || ! -f "$docs_dir/build/.documenter/index.md" ]]; then
        echo "Build first with docs/build.sh [path/to/PDMPSamplersR]." >&2
        exit 1
    fi
else
    if [[ "${1:-}" == --help ]]; then
        echo "$usage"
        exit 0
    fi
    force_build=false
    if [[ "${1:-}" == --build ]]; then
        force_build=true
        shift
    fi
    if [[ $# -gt 1 ]]; then
        echo "$usage" >&2
        exit 2
    fi
    r_source="${1:-${PDMPSAMPLERS_R_SOURCE:-${HOME}/github/rpkgs/PDMPSamplersR}}"
    if [[ "$force_build" == false && -s "$build_stamp" && -f "$r_source/DESCRIPTION" &&
          -f "$docs_dir/build/.documenter/index.md" &&
          -f "$docs_dir/build/.documenter/public/r-api/reference/index.html" &&
          -f "$docs_dir/build/.documenter/public/r-api/search.json" ]] &&
       fingerprint="$(docs_build_fingerprint "$r_source")" &&
       [[ "$fingerprint" == "$(< "$build_stamp")" ]]; then
        echo "Documentation build is up to date; starting preview."
    else
        if [[ "$force_build" == true ]]; then
            "$docs_dir/build.sh" --force "$r_source"
        else
            "$docs_dir/build.sh" "$r_source"
        fi
    fi
fi
docs_ensure_npm
exec "$julia" --project="$docs_dir" -e '
    using DocumenterVitepress
    DocumenterVitepress.dev_docs(ARGS[1])
' "$docs_dir/build"
