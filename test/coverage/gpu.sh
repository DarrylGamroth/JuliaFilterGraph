#!/usr/bin/env bash
# Collect native GPU host coverage in a clean checkout, or add to a local CPU run.
set -euo pipefail
cd "$(dirname "$0")/../.."
coverage_root=${COVERAGE_ROOT:-$(pwd -P)/julia}
backend=${1:-}
if [[ ! $backend =~ ^(amdgpu|cuda)$ || $# -gt 2 || ($# == 2 && $2 != --publish) ]]; then
    echo "Usage: bash test/coverage/gpu.sh cuda|amdgpu [--publish]" >&2
    exit 2
fi
: "${GPU_ENV:?Set GPU_ENV to the absolute path of the local GPU project}"

verify_checkout() {
    if [[ -n $(git status --porcelain) || $(git rev-parse HEAD) != "$tested_sha" ]]; then
        echo "Publishing requires one clean revision throughout the run" >&2
        exit 1
    fi
}

if [[ ${2:-} == --publish ]]; then
    tested_sha=$(git rev-parse HEAD)
    verify_checkout
    if [[ -n $(find julia -name '*.cov' -print -quit) ]]; then
        echo "Use a checkout without coverage files for the $backend flag" >&2
        exit 1
    fi
fi

run_gpu_test() {
    julia --startup-file=no --threads=3,0 --code-coverage="@$coverage_root" \
        --project="$GPU_ENV" "$@" &
    local pid=$!
    wait "$pid"
    if [[ -z $(find julia -path '*/ext/*' -name "*.$pid.cov" -print -quit) ]]; then
        echo "No extension coverage from $1. Check the local paths in GPU_ENV." >&2
        exit 1
    fi
}

run_gpu_test test/native_gpu_release.jl "$backend"
run_gpu_test test/diagnostic_capture.jl "$backend"
if [[ $backend == amdgpu ]]; then
    run_gpu_test julia/FilterGraphAlgorithms/test/gpu/runtests.jl
else
    for name in control_and_readout pyramid_pupil selected_pixels captured_worker controller_graph engine_io; do
        run_gpu_test "test/cuda/$name.jl"
    done
    algorithms=(
        pdm_command_capture pdm_offsets_capture sparse_feedback_capture weighted_scc_capture
        compact_dense_vector_cuda compact_reconstruction_cuda piston_correction_cuda
        whitened_pyramid_cuda coupled_surface_cuda
        feedback_tuning_cuda modal_lqg_cuda frame_delay_capture
        leaky_integrator_capture readout_measurement_capture validation_capture
        validation_reuse_capture identity_projection_capture identity_forwarding_capture
        closed_loop_correction_capture
    )
    for name in "${algorithms[@]}"; do
        run_gpu_test "julia/FilterGraphAlgorithms/test/gpu/$name.jl"
    done
fi

if [[ ${2:-} == --publish ]]; then
    tmp=$(mktemp -d)
    trap 'rm -f "$tmp/gpu.info"; rmdir "$tmp"' EXIT
    julia --startup-file=no --project=test/coverage -e 'using Pkg; Pkg.instantiate()'
    julia --startup-file=no --project=test/coverage test/coverage/report.jl --flag "${backend^^}" "$tmp/gpu.info"
    verify_checkout
    report=$(xz --stdout "$tmp/gpu.info" | base64 | tr -d '\n')
    if (( ${#report} > 65000 )); then
        echo "$backend report exceeds the GitHub workflow input limit" >&2
        exit 1
    fi
    gh workflow run gpu-coverage.yml --ref main -f backend="${backend^^}" -f tested_sha="$tested_sha" -f report="$report"
fi
