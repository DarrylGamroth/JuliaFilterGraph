# Connected progressive RTC qualification

The [SDK 5 qualification](QUALIFICATION.md) established the 500 Hz
target. With two rows per block, the [rate sweep](SERVICE_LIMIT.md)
and [CPU and CUDA comparison](CUDA_COMPARISON.md) found that the time
between callbacks alone exceeded the 4,000 Hz budget. The
[block-size sweep](BLOCK_SIZE_SWEEP.md) found that eight rows per
block met every 250 µs deadline in two trials per backend.

## What belongs in PipeWireAO

Keep common NDArray host mechanics in PipeWireAO. The SDK 5 release
branch already shares [Run and Reset admission](https://github.com/DarrylGamroth/PipeWireAO/blob/6221eff3bd9cde0de5a2f77e890afc4a70097043/src/pipewire/ndarray-control.h)
and [FIFO wakeup and input recycling](https://github.com/DarrylGamroth/PipeWireAO/blob/4eff5081c14647ade40d5255a09a6cc05dcdcbec/src/pipewire/ndarray-fifo.h)
between the standalone filter and the filter-chain module. These
changes postdate the published SDK artifact used for the benchmarks.

Keep block height and backend selection in the RTC graph configuration.
The source and graph can agree on block height before publication.
Eight rows reduced the requested rate from 128,000 to 32,000 graph cycles per second
without adding a buffering stage. This workload gives no reason to
add a PipeWireAO module to regroup rows or to impose one block height
on other detectors.

## Workload

This ports the [archived default benchmark](https://github.com/DarrylGamroth/JuliaFilterGraph.jl/tree/416622646fb96f01e6b490a7e3a77b6d37fe7026/benchmark)
and its [native clients and island launcher](https://github.com/DarrylGamroth/JuliaFilterGraph.jl/tree/416622646fb96f01e6b490a7e3a77b6d37fe7026/scripts)
for [PipeWireAO #1](https://github.com/DarrylGamroth/PipeWireAO/issues/1).
It uses the published Julia packages and SDK 5 artifact. Local graph and
PipeWireAO source changes do not enter the benchmark.

The native source schedules 32 calibrated 2 × 64 Float32 row blocks per
64 × 64 pyramid frame. It reserves a whole frame at the first arrival,
bounds pending work to two frames and retries unavailable loans without
moving deadlines. The island uses FIFO input, a 221 × 3,600 deterministic
reconstructor, a leaky integrator and no helper workers. The graph adopts
the matrix before connecting. Its linked parameter source stays silent.
The island uses `prepare!` before publication and reserves one callback
trace entry per offered row. The native sink checks terminal headers,
propagated timestamps, finite values, unique commands and nonzero measured
commands. These checks do not establish numerical equivalence to a reference
controller.

## Run on rtc

Use Julia 1.13, the General and DarrylGamroth registries, a C compiler,
pkg-config and taskset. From this directory, build and test on housekeeping
CPUs. Use a fresh directory for each experiment.

```bash
set -e
out=$(mktemp -d "$HOME/rtc-qualification.XXXXXXXX")
export OPENBLAS_NUM_THREADS=1
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=. test/runtests.jl
sdk=$(julia --startup-file=no --project=. -e 'import PipeWireAO_jll; print(PipeWireAO_jll.artifact_dir)')
export PKG_CONFIG_PATH="$sdk/lib/pkgconfig"
cc -std=gnu11 -O2 -Wall -Wextra -Werror test_source_arrivals.c \
    $(pkg-config --cflags --libs libpipewire-ao-5.0) \
    -Wl,-rpath,"$sdk/lib" -lm -o "$out/test_source"
"$out/test_source"
julia --startup-file=no --project=. run_connected_rtc_latency.jl --build-clients "$out/bin"
```

The C test injects invalid inputs and unexpected errors. Its final line
must report that the source arrival contracts passed. The runner checks
the prebuilt binaries, their source hashes and build commands before use.

Verify that the worker slice is idle and the launcher reports CPUs 1–7.
This taskset version requires a positive PID. Preserve the original
SCHED_OTHER policy for comparability.

```bash
rtc-run sh -c 'taskset -pc $$'
rtc-run env OPENBLAS_NUM_THREADS=1 JULIA_PKG_OFFLINE=true JULIA_RTC_BIN_DIR="$out/bin" \
  taskset -c 7 julia --startup-file=no --project=. run_connected_rtc_latency.jl \
  --workload default --frame-rate 500 --readout-us 500 --warmup-frames 100 \
  --sample-frames 10000 --repetitions 1 --cpu-workers 0 --cpu-matrix-layout shared \
  --island-threads 2 --client-cpus 2 --island-cpus 3,4 --pin-island-threads \
  --daemon-cpus 1 --parameter-cpus 5 --require-success --require-admitted-work \
  --output "$out/strict.json" > "$out/strict.log" 2>&1
```

## Repeat the pressure and recovery cases

Keep the same placement, flags, binary directory, 100 warmup frames
and both gates. Use a fresh output stem and log for every invocation.
Replace only the workload options in the command above.

| Case | Frame rate | Readout | Measured frames | Additional options |
|---|---:|---:|---:|---|
| Near-saturation probes, one run each | 750, 1,000, 1,500 Hz | 500 µs | 1,000 | None |
| Overload and recovery, two separate runs | 500 Hz | 200 µs | 2,000 | `--overload-frame-rate 4000 --overload-frames 1000` |

Each phase run keeps the same graph and links for all 2,101 frames.
The source switches its schedule after warmup and again at sequence 1102.
Keep the exit status of each run. A failed strict gate returns nonzero
even if every published row passed the admitted-work check.

## Interpret the result

Keep the exit status, log, build receipt, source journal, command CSV,
callback trace and result JSON together. A gate failure can leave only
the receipt, log and raw CSVs. The admitted-work check allows explicit
whole-frame rejection. The strict gate additionally requires all offered
work, including priming and warmup, with no rejection or outstanding rows.
A passing run has 323,232 ordered callbacks, 10,101 commands and 10,000
measured samples. Trigger acceptance alone cannot establish delivery.

For a missing sequence, first check `source_rejected` and `publication_ns`
in the arrival journal. Compare published sequence and offset pairs with
the callback CSV, then compare terminal callbacks with command receipts.
The open-loop frame period is 2 ms. A strict pass establishes completeness
for this trial and does not guarantee a worst-case latency.
