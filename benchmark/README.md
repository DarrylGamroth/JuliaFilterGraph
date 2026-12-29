# Connected progressive RTC qualification

See the [SDK 5 qualification results](QUALIFICATION.md) for the isolated target, pressure and recovery trials.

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
