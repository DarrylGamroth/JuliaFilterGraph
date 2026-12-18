# FilterGraphs

[![CI](https://github.com/DarrylGamroth/JuliaFilterGraph/actions/workflows/cpu.yml/badge.svg?branch=main)](https://github.com/DarrylGamroth/JuliaFilterGraph/actions/workflows/cpu.yml)
[![Codecov](https://codecov.io/gh/DarrylGamroth/JuliaFilterGraph/branch/main/graph/badge.svg)](https://app.codecov.io/gh/DarrylGamroth/JuliaFilterGraph)
[![Tested with Aqua.jl](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

FilterGraphs prepares scientific Algorithms as Nodes in a typed, configured
Graph and executes the Graph on the CPU or through supported CUDA and AMDGPU
capture adapters. FilterGraphPipeWire exposes a prepared Graph as one PipeWire
ndarray Node. Scientists supply ordinary Julia numerical code. The engine owns
routing, buffers, execution, and transport boundaries.

Choose an algorithm by family or label in the [configuration and port reference](julia/FilterGraphAlgorithms/docs/algorithm-reference.md).
It lists defaults, update rules, metadata sources and conditional outputs.

For device-resident CUDA input and output, see
[PipeWire buffer selection](julia/FilterGraphPipeWire/README.md#device-only-rdma-execution).
This optional path requires the matching PipeWireAO device-loan API.
Ordinary CPU and GPU graphs can continue using host buffers.

| Package | Responsibility |
| --- | --- |
| [FilterGraphAlgorithms](julia/FilterGraphAlgorithms) | Algorithm declarations, scientific implementations, Plans and Workspaces. |
| [FilterGraphs](julia/FilterGraphs) | Graph preparation, routing, CPU execution, joins, and captured execution. |
| [FilterGraphPipeWire](julia/FilterGraphPipeWire) | PipeWire integration, graph preparation, and the standalone CLI. |

Use Julia 1.13 or later. The packages use separate projects inside this
repository. From the repository root, run the CPU suites in their package test
environments.

```sh
for package in FilterGraphAlgorithms FilterGraphs FilterGraphPipeWire; do
    project="julia/$package/test"
    julia --startup-file=no --project="$project" .github/scripts/prepare_cpu_tests.jl
    julia --startup-file=no --threads=3,0 --project="$project" "$project/runtests.jl"
done
```

The environment script uses the General registry and DarrylGamroth's
[PackageRegistry](https://github.com/DarrylGamroth/PackageRegistry). It selects
the three local package sources. FilterGraphAlgorithms requires registered
AdaptiveOpticsCalibration 0.18.x. The script reports the resolved version and
source tree hash.
FilterGraphPipeWire uses [PipeWireAO.jl](https://github.com/DarrylGamroth/PipeWireAO.jl)
for the native host interface.

The complete-frame launcher can expose synchronous mirror commands and separate
sampled or recorded diagnostic ports. See [Commands and diagnostics](julia/FilterGraphPipeWire/README.md#commands-and-diagnostics).

Run `test/diagnostic_publisher_live.jl` with the package test environment to
check the independent stream against a private PipeWire core. Run
`test/diagnostic_capture.jl cuda` or `test/diagnostic_capture.jl amdgpu` with
the corresponding GPU environment to check transfer ordering across frames and resets.

For captured CUDA graphs, `prepare_captured_graph(graph, device;
host_pixel_selection=true, batched_readback=true)` enables two independent
transfer optimizations. A leading UInt16 calibration used only by a whole-image
pyramid pupil Node can gather its four regions on the host. All coordinates,
including masked and overlapping samples, still contribute to the mean.
Device inputs use the full capture with the same gain and feedback state.
An exposed calibration image or another consumer keeps full-image staging.

On supported CUDA 13 drivers, the Graph can submit frame status and selected
host outputs together. A batch covers one frame and can contain several memory
transfers. Unsupported configurations keep separate transfers. PipeWire
publishes from retained staging only after successful completion. The callback
still waits for the GPU, so it has no guaranteed upper bound on that wait.
Run `test/cuda/pyramid_pupil.jl` to check placement, readback and recovery.

For opt-in whole-frame acceptance on CUDA, use `prepare_captured_worker` with
at least two default Julia threads. This path accepts a limited set of adapters.
It records both directions between accepted and candidate state. The single
caller stages host Arrays with `try_submit_captured!` and can then release
the input loan. Set `on_ready` to wake an external loop. Treat the wakeup as
a hint and poll with `try_take_captured!(accept, outputs, worker)`. A successful
frame advances history only if the predicate accepts it. The predicate can
check freshness, previously known supervision state and the remaining
publication budget. It cannot inspect the pending output. Monitor the
accepted command and its feedback together after publication. Use `expire_captured!`
to suppress a late frame. Continue polling until it drains before submitting
again. Bound how long the receiver holds the last accepted command independently.

The worker yields when idle by default. To reserve a Julia runtime thread
for polling, load Agent.jl 0.4.1 or later and pass `agent_thread`. For example,
from thread 1 with `--threads=2,0`, use
`prepare_captured_worker(graph, CUDA.device(); agent_thread=2)` after
`import Agent`. Leave that default-pool thread free for the worker. Its
AgentRunner defaults to CPU pause hints and periodic GC safepoints until
close, using about one logical CPU even between frames. Pass
`idle_strategy=Agent.YieldingIdleStrategy()` to yield on that thread or
`idle_strategy=Agent.BackoffIdleStrategy()` to spin, yield and then sleep.
Use a separate strategy per worker. The default backoff can request sleeps
of up to 1 ms, longer than a 2 kHz frame period. Account for scheduling
delays beyond the requested sleep as well. On Linux, pass `worker_cpu` or set
`FILTERGRAPH_CUDA_WORKER_CPU` to a zero-based CPU ID to pin that Agent
thread. The two settings must agree when both are supplied. The runner
verifies its affinity before returning and restores the previous mask on
close. Leave both unset to inherit the runtime thread's affinity. Pinning
does not change scheduling priority or spin the PipeWire event loop.

CUDA capture can specialize a leading `vdm-shape-offset-f32` with zero
active offset followed by `vdm-to-pdm-f32` with an identity physical map.
For small mirrors in pedantic mode, a host request that excites just one
actuator can send its index and amplitude and read one completion column.
Preparation checks the adopted calibration. Staging checks the request.
The bounds keep every nonzero product in the normal FP32 range. Both
captures use the same command history and publication decision. Dense
requests, signed-zero padding, inputs outside the bounds and direct device
arrays retain the original matrix reduction order. Measure with the
expected request distribution when evaluating control-loop latency.

Close the worker on the control plane before destroying the wakeup target.
For an event-driven PipeWire follower, see the
[worker Node](julia/FilterGraphPipeWire/README.md#deferred-cuda-publication).
Passing the captured graph directly keeps synchronous processing.
It provides no scheduling guarantee. Run the worker tests with
`julia --threads=2,0 --project=<gpu-environment> test/cuda/captured_worker.jl`.

Use a GPU environment with local FilterGraphAlgorithms and FilterGraphs packages,
CUDA and KernelAbstractions. Add Agent.jl to that environment to exercise
the dedicated worker and all three idle strategies.

* Run `julia --threads=2,0 --project=<gpu-environment> test/cuda/controller_graph.jl`
  to check early and complete command publication, feedback on the host and
  device, rejection and recovery after a publisher fault.
* Run `julia --project=<gpu-environment> test/cuda/selected_pixels.jl` to check
  masked host inputs, ordered centroiding and crop normalization.

The CPU test suite also runs the portable kernels on KernelAbstractions.CPU.
It checks numerical results, state, aliasing and rejection. Device-specific
workgroup votes, 128-bit operations and separate address spaces require the
native tests. Use the same control, vector and progressive fixtures on CUDA
with `julia --project=<gpu-environment> test/cuda/control_and_readout.jl`.

For an unobserved UInt16 calibration feeding Shack–Hartmann image centroids,
the serial CPU graph prefix calibrates only the requested windows. Large
windows use the existing strided reduction to preserve its FP32 order.
CUDA and AMDGPU captures calibrate each window pixel as it is read. All
windows still report flux and validity, including inactive subapertures.

Private selection, validity, chopped difference and full-mask SCC subtraction
can also share one traversal. An invalid exposure identity rejects before
history changes. An incomplete pair or too few valid residuals withholds
publication while retaining the admitted exposure for the next pair.
Taps and additional readers keep the values they observe. Graph port storage
can remain reserved even when no intermediate pixels are written.

The native GPU release checks exercise captured service feedback and strict chopped
acquisition continuity on CUDA and AMDGPU, and progressive exposure continuity on
CUDA. Use an environment with the three local packages, PipeWireAO,
KernelAbstractions, and the chosen GPU package. Each command requires a functional
device for its backend.

```sh
julia --startup-file=no --project=<gpu-environment> test/native_gpu_release.jl cuda
julia --startup-file=no --project=<gpu-environment> test/native_gpu_release.jl amdgpu
```

The [combined coverage check](test/coverage/README.md) measures all three
packages, including their extensions, against the project target of over 90%.

The [ML LLOWFS example](examples/ml-llowfs/README.md) fits a synthetic model
and runs it through a prepared Algorithm.

The [multi-rate example](examples/multirate-exposure/README.md) pairs a slow
sensor measurement with the mean applied command during its exposure.

Package tests keep copies of shared numerical and graph fixtures so they can
run from installed package trees. When editing a shared fixture, regenerate
the copies and update their hash receipts.

```sh
julia --startup-file=no test/update_snapshots.jl <source-path>
```

See [LICENSE](LICENSE). The same license accompanies each package directory.
Each Julia dependency is distributed under its own license.
