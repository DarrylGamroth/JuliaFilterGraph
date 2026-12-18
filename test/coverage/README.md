# Combined project coverage

The project target is above 90% across all three packages, including every
`src` and `ext` directory. The GitHub jobs report CPU coverage separately
for each package. The steps below combine CPU and CUDA test runs.
Report the CPU-only result separately.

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
the two paths before running the CUDA script. Only records under the
checkout's `julia/` directory enter the report.

Run the [CPU workflow](../../.github/workflows/cpu.yml) commands for all
three packages, including the live diagnostic publisher. Set
`GITHUB_WORKSPACE` to the absolute checkout path. Keep the ordinary tests
for allocation checks. Leave the instrumented runs' files in place.

For the native portion use the environment described in the
[repository README](../../README.md), with cuTile installed for the tuning
checks. Set `GPU_ENV` to its absolute path. Run from the repository root.

```sh
bash test/coverage/cuda.sh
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

## Publish CUDA coverage

GitHub runs the three CPU suites and uploads one Codecov flag per package.
To add the CUDA flag for the same commit, run the following **instead of**
the local combined check above. Use a clean checkout of current `main`
on a trusted CUDA host, with no existing `.cov` files. Set `GPU_ENV` as
above. The command requires Julia, Bash, XZ, base64 and the GitHub CLI
authenticated with Actions write permission.

```sh
bash test/coverage/cuda.sh --publish
```

The script runs the native tests, checks for fresh extension coverage
and exports only their host line counts with `report.jl --cuda`. This
partial report has no project threshold. The combined local check retains
its strict 90% gate.

The script dispatches the [CUDA workflow](../../.github/workflows/cuda-coverage.yml)
using compressed LCOV and the tested commit. The workflow accepts only
that revision of `main` and uses GitHub OIDC for the upload. If `main`
moves, update the checkout and retest. The workflow input is limited to
65,535 characters. The script fails on an oversized report. Verify
the workflow and the CUDA flag on the commit in Codecov. A later revision
needs a fresh hardware run.

The Codecov project total combines all flags on that commit. The
[status checks](../../codecov.yml) compare CPU suites with CPU suites
and CUDA with CUDA, so an optional hardware upload on the base commit
does not distort a CPU-only pull request. A commit with only CPU uploads
has no CUDA status or inherited hardware results.
