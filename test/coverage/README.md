# Combined project coverage

The project target is above 90% across all three packages, including every
`src` and `ext` directory. The GitHub jobs report CPU coverage separately
for each package. Use the steps below to combine CPU, AMDGPU and
CUDA runs. Report the CPU-only result separately.

The report also prints CPU and portable coverage for each package and for
the project. It counts all three `src` trees and all extensions except the
CUDA, AMDGPU and cuTile entry points and their backend directories.
Shared kernels under `ext/gpu` and shared capture scheduling count toward
this figure. A mixed run can hit these lines on either backend. The LCOV
file and the project threshold still include every backend.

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
silently leave a passing suite out of the report. Julia can retain a
symlink path in its precompile cache even after updating the project.
In that case set `COVERAGE_ROOT` to the narrowest common directory of
the two paths before running the GPU script. Only records under the
checkout's `julia/` directory enter the report.

Run the [CPU workflow](../../.github/workflows/cpu.yml) commands for all
three packages, including the live diagnostic publisher. Set
`GITHUB_WORKSPACE` to the absolute checkout path. Keep the ordinary tests
for allocation checks. Leave the instrumented runs' files in place.

For each available backend set `GPU_ENV` to the absolute path of its
[native GPU environment](../../README.md). Use normal Julia precompilation.
Run the matching command from the repository root. The AMDGPU suite needs
AMDGPU.jl and runs the native release tests, diagnostic snapshots and
the device algorithm suite. The CUDA suite needs CUDA.jl and cuTile for
the tuning checks. Include Agent.jl in the CUDA environment to exercise the
optional worker wait strategies. Both backends run diagnostic snapshots.
CUDA also checks the optimized pupil mean against the portable GPU kernel,
along with stateful controller, projection and validation replays. Its engine
tests use CUDA allocations and a borrowed stream for camera and command
buffers. They exercise the device interface without requiring RDMA hardware.

```sh
bash test/coverage/gpu.sh amdgpu
bash test/coverage/gpu.sh cuda
```

To inspect one hardware run in isolation, start with no coverage files,
run just that backend and pass `--flag AMDGPU` or `--flag CUDA` before the output
path in the report command below. Each flag requires hits in the matching
extensions of both FilterGraphAlgorithms and FilterGraphs. It reports
the contribution of that run and skips the combined threshold.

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

## Publish hardware coverage

GitHub runs the three CPU suites and uploads one Codecov flag per package.
Each CPU job uses `--flag PACKAGE` to infer uncompiled methods in
the package’s CPU and portable sources, including shared kernels in
`ext/gpu`. The CUDA job owns the CUDA and cuTile extension entry points
and directories. The AMDGPU job owns the AMDGPU equivalents. Each hardware
job counts unused methods in its own extensions and contributes actual
hits and zeros on shared code. CPU-only runs cannot measure hardware
coverage. Compare the same flags across revisions.

The combined report still infers uncompiled methods in every `src` and
`ext` file and requires more than 90% line coverage. The regression in
`runtests.jl` checks that the three source sets together cover that full
denominator, including methods never invoked by a test.

To add a hardware flag for the same commit, run the following **instead of**
the local combined check above. Use a clean checkout of current `main`
on the trusted GPU host with no existing `.cov` files. Set `GPU_ENV` as
above. The command requires Julia, Bash, XZ, base64 and the GitHub CLI
authenticated with Actions write permission.

```sh
bash test/coverage/gpu.sh amdgpu --publish
# On a separate clean CUDA checkout
bash test/coverage/gpu.sh cuda --publish
```

The script runs the native tests, checks for fresh extension coverage
and exports their host line counts with `report.jl`. This
partial report has no project threshold. The combined local check retains
its strict 90% gate.

The script dispatches the [GPU workflow](../../.github/workflows/gpu-coverage.yml)
using compressed LCOV and the tested commit. The workflow accepts only
that revision of `main` and uses GitHub OIDC for the upload. If `main`
moves, update the checkout and retest. The workflow input is limited to
65,535 characters. The script fails on an oversized report. Verify
the workflow and the corresponding flag on the commit in Codecov. Each
later revision needs a fresh hardware run.

The Codecov project total combines all flags on that commit. The
[status checks](../../codecov.yml) compare CPU suites with CPU suites
and each hardware flag with the same backend. A commit with only CPU
uploads has no GPU status or inherited hardware results.
