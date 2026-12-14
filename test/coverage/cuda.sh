#!/usr/bin/env bash
# Collect native CUDA host coverage in a clean checkout, or add to a local CPU run.
set -euo pipefail
cd "$(dirname "$0")/../.."
coverage_root=${COVERAGE_ROOT:-$(pwd -P)/julia}
: "${GPU_ENV:?Set GPU_ENV to the absolute path of the local CUDA project}"
case ${1:-} in
    ''|--publish) ;;
    *) echo "Usage: bash test/coverage/cuda.sh [--publish]" >&2; exit 2 ;;
esac

verify_checkout() {
    if [[ -n $(git status --porcelain) || $(git rev-parse HEAD) != "$tested_sha" ]]; then
        echo "Publishing requires one clean revision throughout the run" >&2
        exit 1
    fi
}

if [[ ${1:-} == --publish ]]; then
    tested_sha=$(git rev-parse HEAD)
    verify_checkout
    if [[ -n $(find julia -name '*.cov' -print -quit) ]]; then
        echo "Use a checkout without coverage files for the CUDA flag" >&2
        exit 1
    fi
fi

run_cuda_test() {
    julia --startup-file=no --threads=3,0 --code-coverage="@$coverage_root" \
        --project="$GPU_ENV" "$@" &
    local pid=$!
    wait "$pid"
    if [[ -z $(find julia -path '*/ext/*' -name "*.$pid.cov" -print -quit) ]]; then
        echo "No extension coverage from $1. Check the local paths in GPU_ENV." >&2
        exit 1
    fi
}

run_cuda_test test/native_gpu_release.jl cuda
for name in control_and_readout pyramid_pupil selected_pixels captured_worker controller_graph; do
    run_cuda_test "test/cuda/$name.jl"
done
for name in pdm_command_capture sparse_feedback_capture weighted_scc_capture compact_dense_vector_cuda feedback_tuning_cuda; do
    run_cuda_test "julia/FilterGraphAlgorithms/test/gpu/$name.jl"
done

if [[ ${1:-} == --publish ]]; then
    tmp=$(mktemp -d)
    trap 'rm -f "$tmp/cuda.info"; rmdir "$tmp"' EXIT
    julia --startup-file=no --project=test/coverage -e 'using Pkg; Pkg.instantiate()'
    julia --startup-file=no --project=test/coverage test/coverage/report.jl --cuda "$tmp/cuda.info"
    verify_checkout
    report=$(xz --stdout "$tmp/cuda.info" | base64 | tr -d '\n')
    if (( ${#report} > 65000 )); then
        echo "CUDA report exceeds the GitHub workflow input limit" >&2
        exit 1
    fi
    gh workflow run cuda-coverage.yml --ref main -f tested_sha="$tested_sha" -f report="$report"
fi
