#!/usr/bin/env bash
# Build and validate the shared site, using a checkout of PDMPSamplersR.
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

force_build=false
if [[ "${1:-}" == --force ]]; then
    force_build=true
    shift
fi
if [[ $# -gt 1 ]]; then
    echo "Usage: docs/build.sh [--force] [path/to/PDMPSamplersR]" >&2
    exit 2
fi
if [[ "${1:-}" == --help ]]; then
    echo "Usage: docs/build.sh [--force] [path/to/PDMPSamplersR]"
    exit 0
fi
r_source="${1:-${PDMPSAMPLERS_R_SOURCE:-$repo_dir/r-package}}"
if [[ ! -f "$r_source/DESCRIPTION" ]]; then
    echo "R package source not found: $r_source" >&2
    echo "Pass its checkout path, or set PDMPSAMPLERS_R_SOURCE." >&2
    exit 1
fi

docs_ensure_npm

# Invalidate the previous build before starting and record only successful builds.
fingerprint="$(docs_build_fingerprint "$r_source")" || fingerprint=""
if [[ -f "$build_stamp" ]]; then
    : > "$build_stamp"
fi
mkdir -p "$cache_dir"
r_fingerprint="$(docs_r_reference_fingerprint "$r_source")" || r_fingerprint=""
if [[ "$force_build" == false && -n "$r_fingerprint" && -s "$r_reference_stamp" &&
      "$r_fingerprint" == "$(< "$r_reference_stamp")" &&
      -f "$docs_dir/src/public/r-api/reference/index.html" &&
      -f "$docs_dir/src/public/r-api/search.json" ]]; then
    echo "R function reference is up to date."
else
    : > "$r_reference_stamp"
    "$rscript" --vanilla "$docs_dir/build_r_reference.R" "$r_source"
    if [[ -n "$r_fingerprint" ]]; then
        printf '%s\n' "$r_fingerprint" > "$r_reference_stamp"
    fi
fi
example_fingerprint="$(docs_julia_examples_fingerprint)" || example_fingerprint=""
PDMPSAMPLERS_DOCS_EXAMPLE_FINGERPRINT="$example_fingerprint" \
    PDMPSAMPLERS_DOCS_FORCE="$force_build" \
    "$julia" --project="$docs_dir" "$docs_dir/make.jl"
"$rscript" --vanilla "$docs_dir/smoke/check_r_reference.R"
if [[ -n "$fingerprint" ]]; then
    printf '%s\n' "$fingerprint" > "$build_stamp"
fi
