# CPU and CUDA at 4,000 Hz

[JuliaFilterGraph #82](https://github.com/DarrylGamroth/JuliaFilterGraph/issues/82)
on `rtc`, 2026-12-28 Pacific time. With two rows per block,
**CPU delivered the most frames**. Overlapping CUDA work with the
host improved delivery by 36.5% over waiting after every nonempty block.
The asynchronous CUDA path still delivered 13.5% fewer commands than CPU
in the long trials. Every pressure command missed its 250 µs period.
The [subsequent sweep](BLOCK_SIZE_SWEEP.md) varied the block height
and compared the two backends from the same simulated exposure start.

This tests dense reconstruction offload with host input and command
buffers. Pyramid measurement, the leaky integrator, the PipeWire FIFO
and command validation stay on the CPU. A fully device-resident
controller, direct camera input and a different detector layout would
answer different questions.

## Same arrivals, different execution

| Execution | Commands per 1,000, A / B | Commands per 10,000 | Rejected per 10,000 | In 2.5 s window | Median / p99 latency, µs |
|---|---:|---:|---:|---:|---:|
| CPU | 720 / 722 | 7,050 | 2,950 | 7,049 | 601 / 732 |
| CUDA, asynchronous | 596 / 600 | 6,097 | 3,903 | 6,096 | 727 / 901 |
| CUDA, wait after each nonempty block | 441 / 443 | 4,466 | 5,534 | 4,464 | 1,017 / 1,146 |

The last four columns use the longer trial of each mode. All offered
frames were scheduled. All rejections were whole frames at the source.
Every published row reached one callback in FIFO sequence and offset
order and each admitted frame returned one command. The two-frame
reservation bound held and all admitted work drained. All pressure runs
**failed** `--require-success` and passed `--require-admitted-work`.
The [trial CSV](cuda-comparison.csv) includes the window counts, actual
exit status, warmup losses, recovery and raw nearest-rank latency
statistics. Latency starts at the nominal first row and ends at command
receipt. Rejections do not enter the latency distribution.

## How much does overlap save?

Mean µs per admitted pressure frame in the 10,000-offer runs, rounded.
Service spacing measures successive first-row callback starts. Each
frame includes 32 callbacks and the gaps through the next frame start.
The final frame has no successor and is excluded from the spacing.

| Execution | First start to next first start | Inside callbacks | Between callbacks | Terminal callback alone |
|---|---:|---:|---:|---:|
| CPU | 354.6 | 73.7 | 280.9 | 4.8 |
| CUDA, asynchronous | 410.1 | 137.1 | 273.0 | 19.3 |
| CUDA, per-block wait | 559.9 | 266.9 | 293.0 | 15.2 |

- **Wait policy** accounts for 149.9 µs less service time per frame
  on CUDA. About 129.8 µs came from shorter callbacks and 20.0 µs
  from shorter gaps. The terminal callback took longer because it
  waited for outstanding work. The two shorter pairs saved 148.2 and
  147.7 µs of service time.
- **Changing CPU to asynchronous CUDA** added 55.4 µs per frame.
  Callbacks took 63.4 µs more and gaps took 7.9 µs less. In all
  three configurations the gaps alone exceeded the 250 µs budget.
  Altering computation alone cannot recover that budget if the gaps
  stay the same. See the [loop placement experiment](SERVICE_LIMIT.md).
- The per-block CUDA control was 205.3 µs slower than CPU. Removing
  those extra waits recovered about 73% of that difference. The
  remaining 27% includes transfer, launch, kernel, validation and
  scheduling differences. **It is not a pure arithmetic fraction.**

### Isolated computation and synchronization checks

Each frame submits 30 nonempty blocks of 120 indexed measurements.
Offsets 30 and 32 are empty. Each GPU submission stages the packet,
records an input event and launches a captured reduction on the compute
stream after that event. The terminal row also returns 221 Float32
values to the host. All GPU counter deltas matched 30 submissions and
one terminal completion per admitted frame, with zero fallback frames.

On isolated CPU 3, replaying the same packets through the CPU dense
accumulator took 34.2 / 34.6 µs mean per frame in two 1,000-frame
samples. CUDA events bracketing the 30 already-staged graph launches
measured 105.6 / 92.4 µs including launch gaps. Each sample discarded
200 initial frames. Clocks floated. A separate CUPTI capture of 64
warmed graph frames per CUDA mode gave these sums per frame.

| CUPTI mean, µs | Asynchronous | Per-block wait |
|---|---:|---:|
| 30 reduction kernels | 87.5 | 83.1 |
| 30 input copies | 14.6 | 12.2 |
| One output copy | 0.85 | 0.84 |
| Host time in stream synchronization | 11.6 | 150.4 |
| Stream synchronization calls per frame | 1 | 31 |

Device kernels alone used about 49–53 µs more than the CPU accumulation
in these replays. This GPU took longer to execute the 30 small reductions
than the CPU took to accumulate the same packets. The host saved 138.7 µs in synchronization while
running the same kernels. That independently supports the direction
and scale of the live wait-policy result. These intervals overlap,
and profiling changes execution. Adding them or assigning all kernel
time to the live critical path would overstate the evidence.

An independent numerical replay used the source pixels, pupil order,
previous-frame normalization, Float64 dot products rounded at the
Float32 reconstruction output and the Float32 controller recurrence.
Over 64 frames the maximum absolute errors against this reference
were 1.87 × 10⁻⁷ or less on CPU and 9.69 × 10⁻⁸ or less on either
CUDA path. The largest CPU–CUDA difference was 2.31 × 10⁻⁷. This
checks this deterministic input. The live sink checks identity, timing,
finite values and nonzero measured commands.

## Startup, recovery and release check

The unmodified FilterGraphs 0.12.2 CUDA adapter delivered 597 of 1,000
pressure commands. The first terminal callback took 40.91 ms. The source
rejected 19 warmup frames. Similar priming delays occurred in asynchronous
trial B and both longer CUDA runs. In those four cases the slow callback
coincided with the first live CUDA completion wait, at offset 62 in the
asynchronous runs and offset 0 in the per-block wait run. The timestamps
cover the whole callback. They cannot separate driver, compilation and
scheduling time within it. All four runs had zero unpublished backlog at
the pressure boundary. The steady pressure deficit also occurred in runs
without the priming stall.

In the long trials CPU and asynchronous CUDA delivered all 1,000 recovery
commands. The per-block wait trial rejected the first recovery frame.
The shorter runs also had intermittent recovery rejections. Keep this
accounting with [#83](https://github.com/DarrylGamroth/JuliaFilterGraph/issues/83).

Two fresh runs of the **released asynchronous adapter** at 500 Hz with
500 µs readout passed both strict and admitted-work gates. Each delivered
323,232 rows, 10,101 commands and all 10,000 measured commands within
2 ms. Nominal-to-command p99 was 621,727 / 611,139 ns and maxima were
729,273 / 718,174 ns. Neither reproduced the long startup delay. Keep
500 Hz as the qualified point. These runs do not guarantee startup latency.

## STARLITE comparison

The [STARLITE delivery study](https://github.com/DarrylGamroth/adaptive-optics-simulations/blob/ba804df2e7879a4b442ff65c32d255d3c5130b4a/benchmarks/starlite/phase1/delivery/README.md#L141-L156)
reported window rates of **7.96 and 7.92 kHz** on a queued, GPU-buffered
solver replay. Its [mapped service trials](https://github.com/DarrylGamroth/adaptive-optics-simulations/blob/ba804df2e7879a4b442ff65c32d255d3c5130b4a/benchmarks/starlite/phase1/delivery/README.md#L17-L36)
had medians of 192.92 and 187.77 µs and p99 of 209.29 and 218.34 µs.
Those results are consistent with exceeding 5,000 frames/s in some
tests. They do not establish a 200 µs deadline for every frame or
include this benchmark's 32 reliable row handoffs per frame.

## Reproduce

Use the [isolated procedure](README.md#run-on-rtc) at JuliaFilterGraph
`48c25774939258222b1cd152fffe4080e5c061e8` on `main` in
`rtc-main/JuliaFilterGraph`. The prior service study and unrelated
profiling changes were already present. Use the published versions in
[the SDK 5 qualification](QUALIFICATION.md#stack-and-placement) with
Julia 1.13.5, CUDA.jl 6.6.0, RTX 3080 and driver 620.70.10. Controller
and reconstruction parameters, 64 × 64 calibrated pixels, 2 × 64
blocks, 221 × 3,600 matrix, 32 loans, 64 pending rows, FIFO and
both admission gates remain identical. Worker placement and SCHED_OTHER
match the original CPU runs. Use fresh daemons and verify the slice is
empty between runs. Build on housekeeping CPUs.

1. In a private copy of the benchmark project add CUDA.jl 6.6.0.
   Import CUDA in the island. For the CPU arm keep `prepare_graph`.
   For the CUDA arms use `prepare_gpu_progressive_graph(path, CUDA.device();
   algorithms)` with the same algorithm tuple and default 128 lanes.
   Call `replace_parameters!` on that owner with the same matrix,
   pass `owner.graph` into the same `PipeWireNode` and retain the owner
   until after node close. Snapshot `gpu_progressive_counters(owner)`
   after preparation and after processing. Close the owner in `finally`.
2. For the three main arms use a private copy of FilterGraphs 0.12.2.
   In `ext/FilterGraphsCUDAExt/progressive_dense.jl` add
   `const wait_after_block = Ref(false)`. In `_submit_gpu_dense_block!`
   immediately after the existing `CUDA.launch`, conditionally call
   `CUDA.synchronize(executor.context.stream; blocking=true)` when
   `wait_after_block[]` is true. Set this flag only in the synchronous
   arm before graph construction. Retain the normal terminal copy
   and wait. For the separate `stock` check use the released package
   and omit the flag entirely. Rebuild clients in each copy. A stale
   path in the first release build receipt failed validation before
   streaming and was corrected by rebuilding.
3. Use the [same sweep flags](SERVICE_LIMIT.md#reproduction-and-audit)
   with rate 4000, 200 µs readout and 1,000 or 10,000 pressure frames.
   Each run also has one priming, 100 warmup and 1,000 recovery frames
   at 500 Hz. Run the short trials in asynchronous, CPU, synchronous
   order and then reverse it. Run the long trials in synchronous,
   asynchronous, CPU order. Repeat the short asynchronous case and
   the original strict 500 Hz test with the released package.
4. Replay journals against the callback and command CSVs, including
   every rejected sequence. Verify the preceding frame's last offset
   is 62 and the next one's first offset is 0. Keep startup, pressure
   and recovery separate. The CSV prefixes `cpu`, `async`, `sync` and
   `stock` identify the four configurations. Work counts are in frames except for
   `published` and `rows_in_window`, which count rows. Durations
   are labeled in ns or µs.

The 225 MiB evidence directory on `rtc` is
`~/workspaces/codex/reviews/rtc-cuda82.K93QajTU`. Retain it through
issue review. It contains raw data for all 12 connected trials, the
isolated computation replay, both CUPTI summaries, the private controls,
launch scripts and replay checks. See `HOWTO.md`. SHA-256 of
`checksums.sha256` is
`48151d253834a7064b8a056b5f16d2abc3a5e8048d18c390624fbdcf9e76ef5a`.
