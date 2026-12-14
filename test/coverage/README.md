# Combined project coverage

The project target is above 90% across all three packages, including every
`src` and `ext` directory. The GitHub jobs report CPU coverage separately
for each package. The steps below combine CPU and CUDA test runs.
Report the CPU-only result separately.

Julia measures host code, including device preparation and dispatch.
The numerical and rejection tests check the results of the kernels.
GPU instruction coverage is outside the scope of this report.

Use a clean checkout without previous `.cov` files. Keep one revision
throughout the run. Use Julia 1.13 with three default threads and local
packages resolved through this checkout's absolute path. Avoid mixing
symlink paths with resolved paths in the coverage prefix. Use fresh processes
for each test and stop on the first error. Start over with clean coverage
files if a test fails. CoverageTools combines all matching process records.
Check that each process wrote source records. A mismatched prefix can
silently leave a passing suite out of the report.

Run the [CPU workflow](../../.github/workflows/cpu.yml) commands for all
three packages, including the live diagnostic publisher. Set
`GITHUB_WORKSPACE` to the absolute checkout path. Keep the ordinary tests
for allocation checks. Leave the instrumented runs' files in place.

For the native portion use the environment described in the
[repository README](../../README.md), with cuTile installed for the tuning
checks. Set `GPU_ENV` to its absolute path. Run from the repository root.

```sh
set -e
run_cuda_test() {
    julia --startup-file=no --threads=3,0 --code-coverage="@$(pwd -P)/julia" \
        --project="$GPU_ENV" "$@"
}
run_cuda_test test/native_gpu_release.jl cuda
for name in control_and_readout pyramid_pupil selected_pixels captured_worker controller_graph
do
    run_cuda_test "test/cuda/$name.jl"
done
for name in pdm_command_capture sparse_feedback_capture weighted_scc_capture compact_dense_vector_cuda feedback_tuning_cuda
do
    run_cuda_test "julia/FilterGraphAlgorithms/test/gpu/$name.jl"
done
```

After all tests succeed, write one report to a new file outside the checkout.

```sh
julia --startup-file=no --project=test/coverage -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=test/coverage test/coverage/report.jl ../combined.info
```

The check uses the unrounded ratio. It writes the LCOV report locally,
including when the result falls below the target. Pooling raw records here
and merging per-job LCOV files on Codecov can produce different sets of
executable lines. Report both hits and total lines. Qualifying another GPU
backend or measuring real-time performance requires separate tests.
