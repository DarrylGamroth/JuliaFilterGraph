# FilterGraphPipeWire

[![CI](https://github.com/DarrylGamroth/JuliaFilterGraph/actions/workflows/cpu.yml/badge.svg?branch=main)](https://github.com/DarrylGamroth/JuliaFilterGraph/actions/workflows/cpu.yml)
[![Codecov for the FilterGraphPipeWire test suite](https://codecov.io/gh/DarrylGamroth/JuliaFilterGraph/branch/main/graph/badge.svg?flag=FilterGraphPipeWire)](https://app.codecov.io/gh/DarrylGamroth/JuliaFilterGraph/flags)
[![Tested with Aqua.jl](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](test/aqua.jl)

Expose a prepared FilterGraphs graph as one PipeWire ndarray node, or launch it
as a standalone Julia process. The package provides both the library and CLI;
importing it only defines their methods.

## Library preparation

```julia
using FilterGraphAlgorithms, FilterGraphs, FilterGraphPipeWire

graph = FilterGraphPipeWire.prepare_service_graph("graph.conf"; algorithms=FilterGraphAlgorithms.algorithms())
try
    formats = FilterGraphs.input_formats(graph)
    # Construct a PipeWireNode when the application is ready to publish it.
finally
    FilterGraphPipeWire.close_execution(graph)
end
```

`prepare_service_graph` and `close_execution` are public qualified APIs; use
`FilterGraphPipeWire.prepare_service_graph` and
`FilterGraphPipeWire.close_execution` if they are not explicitly imported.
Preparation accepts owned initial Parameter arrays or a callback receiving
parameter formats. Row-block execution and GPU capture are explicit keyword
selections. Validation and parameter adoption precede capture and publication.

## Choosing a live parameter layout

Declare the consumer's exact order once, during graph construction. For
a Julia matrix publisher keep the frame ports row-major and accept
column-major coefficients on the external port named `matrix`.

```julia
node = PipeWireNode(graph; connect=false, boundary_layout=RowMajorLayout(),
    parameter_layouts=(matrix=ColumnMajorLayout(),))
```

The equivalent service options are `--boundary-layout row-major
--parameter-layout matrix column-major`. Repeat the second option once
per override. Use the external port name, including any graph alias.
The remaining ports inherit their normal layout. The shape, schema and
logical coordinates stay the same. Startup files keep their existing
order. Captured services do not accept live layout overrides.

The source must offer the declared order during native format negotiation.
A column-major FP32 matrix can be copied directly from the loan into
inactive Julia storage. Keep row-major for peers that require that order.

## Reusing live parameter storage

A CPU graph with live parameter ports checks the
[algorithm declaration](../FilterGraphAlgorithms/README.md#declaring-reusable-coefficients)
for each external route. This works with renamed ports. Reuse is automatic
for eligible FP32 reconstructor matrices, detector flats and backgrounds,
SCC references, Shack–Hartmann reference slopes and pupil reference
signals. A fixed graph with `parameter_ports=false` reserves nothing.
Joins, deferred input, recovery, progressive execution owners, RDMA and
device execution retain their existing preparation paths.

The serial worker validates the format, fills the inactive array, checks
finiteness and prepares the new plan during the PipeWire loan. The worker
returns the loan after preparation. The frame loop adopts the entire
transaction at a graph boundary. Failure can dirty an inactive array.
The next attempt refills it completely. Flat and background have separate
lifetimes. A row-major pixel plan keeps the canonical and transposed copies
of each plane together through preparation, adoption and rollback.

Budget one spare per eligible port at preparation. The first forward
update from private storage provisions a second spare on demand. Future
updates alternate between those two arrays. Returning repeatedly to the
startup plan requires only the first spare. The caller's startup storage
remains untouched. Account separately for it, packed rows and other
derived data. Retired private arrays may be overwritten on later updates.
Keep a checkpoint when the previous calibration must remain available.

## Retaining a parameter update for rollback

On an ordinary complete-frame CPU node, call
`checkpoint = FilterGraphPipeWire.retain_parameters!(node)` before the next
parameter transaction. Serialize control writers. Keep memory for the old
and new plans until the decision. After the new plan is active,
`FilterGraphPipeWire.rollback_parameters!(node, checkpoint)` stages the
original plans for the affected nodes. Confirm the new active sequences
after the next graph boundary. Workspaces and feedback history continue
from the current frame.

By default, while a checkpoint protects the previous array, an update of that
port reports busy. The native worker can retry. Restore the checkpoint or
call `retain_parameters!` again to make the current plan the new rollback
target before publishing another update.

The owner keeps one checkpoint. Its token is local to that owner and
single-use. A second checkpoint replaces it. An intervening property change
invalidates rollback. A failed preparation leaves the checkpoint available.
This API does not add a remote control command or retain a PipeWire buffer.

### Alternating between two resident plans

To keep both plans selectable, use
`checkpoint = FilterGraphPipeWire.switch_parameters!(node, checkpoint)`.
This stages the saved plan and returns a new token for the other direction.
Keep that token until the next acknowledged selection. For example, with
A active, retain A, then publish and confirm B. Switch to A and confirm,
then use the returned checkpoint to switch to B. Each request consumes
exactly one token. A busy request consumes none.

Read `FilterGraphPipeWire.parameter_status(node, name)` for each affected
algorithm. Confirm that the active sequence has advanced to the expected
requested sequence. After a lost reply, read it again before issuing another
request. Verify delivery of the corresponding command separately. To return
once and release the pair use `rollback_parameters!` with the latest token.

### Retaining A through subsequent uploads

With A active on an ordinary complete-frame CPU graph, call
`checkpoint = FilterGraphPipeWire.retain_parameters!(node; parameter_buffers=3)`.
Publish B, wait for adoption, then publish C while continuing to run B.
A failed preparation leaves B active and A protected. A successful upload
requests C for the next boundary. Wait for the active sequence before
switching or rolling back. The same checkpoint restores A even after
several ordinary replacements, including updates to different nodes.

A reversible switch pins the outgoing plan. Rolling back once releases
the checkpoint. To protect a different plan, retain it while active.
There is still only one control writer and one pending transaction.
Budget up to three reusable arrays per participating parameter, allocated
as needed. A caller-owned startup array is never overwritten. The cache
persists until the graph owner is released.

## Scheduled exposures

Call `service_scheduled_inputs!` on the host that serializes registrations,
sensor arrivals, and driver wakes. It drains due exposures in order, offers
available outputs from the final decision to a synchronous publisher,
and checks the site's actuation policy immediately before that handoff. The
receiver checks the age again when applying the command. PipeWire supplies the
driver clock. The [multi-rate example](../../examples/multirate-exposure/README.md#shutter-deadlines)
shows how to connect the graph and the host.

For allocation-free service, prepare the owner and reusable buffers before
the first exposure. Warm the concrete callbacks and exercise both normal
and expired inputs. The scheduled modal controller test checks zero Julia
heap bytes from registration through synchronous publication, including
mixed input types, prediction, numerical rejection and recovery. The budget
includes the test callbacks and excludes exceptions and native transport.
Applications must verify their own callbacks.

## Standalone process

```sh
julia --startup-file=no --threads=2,0 --project=/path/to/environment \
  -m FilterGraphPipeWire --graph graph.conf --check
```

The installed command remains `filtergraph-island`. Remove `--check` and supply
site-owned connection options to publish the node. A site-managed core owns the
surrounding device nodes and links. PipeWire schedules the exposed node;
FilterGraphs executes its internal graph.

With `--capture-backend cuda` or `--capture-backend amdgpu`, pass
`--feedback INPUT OUTPUT` to feed an output back into the next accepted frame.
Both ports must carry the same FP32 controller constraint feedback vector. The
pair stays on the GPU. PipeWire exposes the remaining ports in graph order.
A public output that inherits sample metadata must trace to a public input.
An expected low-flux rejection before controller state changes withholds
publication and keeps the last feedback. A CPU feedback graph can also
recover from nonfinite data at its first progressive pyramid sensor. Other
feedback failures can require a reset before another command can publish.
An upstream controller may already have advanced when a later node rejects.
A reset clears the retained vector. PipeWireAO propagates callback faults out
of the standalone service loop, so restart the failed service with a fresh
owner. Captured services accept complete frames in the graph's declared layout.

A single captured GPU graph exposes a writable `node:closed` Boolean for each
supported controller. To start open, configure `closed = false` in its
`props`. Send `node:closed = true` to the same PipeWire node to start correcting.
The request takes effect between complete exposures. Open continues to process
detector frames and holds the controller output. Close resumes with the
existing controller state and feedback. Read `node:active-generation` and
`node:requested-generation` to confirm adoption. Reset retains the active
Open/Close setting. A prepared replacement must match the current settings.
The RTC owns the decision to close the loop.

### Commands and diagnostics

A complete-frame service publishes all public outputs synchronously by default.
For example, a launch with the following options keeps the demanded command on
the driver cycle, offers a residual image to a display at up to 20 Hz, and offers
the same command to a recorder with room for 32 pending samples.

```sh
--output demanded --diagnostic residual-image 20 --record-output demanded 32
```

Each diagnostic has a separate PipeWire source named
`<service-name>.diagnostic.<port>` with one output port named `<port>`.
Repeat `--output` to choose the synchronous ports. Without an explicit selection,
the service keeps the other public outputs synchronous. At least one synchronous
output is required. The private feedback pair stays internal.

A linked display receives the latest ready accepted sample at its requested
cadence. A recording source offers accepted samples in order. If its buffer
is full, the new sample is dropped and the overrun counter advances. At shutdown
each source reports offers, publications, overruns, discards, and errors.
For a rate-limited display, several incoming frames can find the queue full
before a slot becomes free. Publication counts describe buffers handed to
PipeWire. A recorder that needs
end-to-end continuity can check source sequences and acquisition identities
on receipt and batch writes on its own thread.

Sampling happens only while the side stream is linked. On a GPU the executor
copies a selected device output to private device storage, then transfers that
snapshot to host memory asynchronously. The command callback can return while
that transfer is pending. Each sample carries its source header and the
acquisition facts available to the graph. Reset and disconnect invalidate
pending samples. A buffer already handed to PipeWire may still arrive at the
reader. Restart the service to replace a captured graph with active
diagnostics. Averaging exposures or changing a control update rate belongs in
the scientific graph.

For acquisition matching, the adapter requests optional identity storage on
each input. An unidentified sample that passes input validation reaches the
matcher and retires pending exposures. Algorithms can require a valid identity,
and deployments can require it during transport validation. On a default output
that inherits its input's metadata, every matched publication carries the
identity. The downstream port must accept storage for that record. If an
Algorithm deliberately replaces the source metadata, declare
`propagation=:replace` on that output. Use `:drop` to discard inherited records.

A synchronized or latest/hold node can inherit metadata from an earlier
arrival. If the current output buffer cannot hold that retained record, the
node leaves that candidate pending and its controller state intact. To retry
it, deliver the completing input or primary frame again with an output buffer
large enough for the record. If every negotiated buffer is too small, the
output needs a larger metadata allocation.

Scientific algorithms remain in FilterGraphAlgorithms. Use PipeWireAO.jl
0.10.x and PipeWireAO_jll 5.x. Rebuild all native plugins for the same SDK.

## Progressive CUDA readout

Prepare `graph = prepare_gpu_readout_graph(path, CUDA.device(); algorithms)`
with a pyramid or Shack–Hartmann readout measurement block followed by
incremental dense reconstruction. Pass that owner to
`PipeWireNode(graph; rate=500//1, connect=false)` for a 500 Hz frame rate.
The node requires FIFO delivery. Set the offset to the zero-based readout
ordinal for calibrated blocks and mark the terminal packet. A camera can
deliver the next block while earlier GPU work is pending. Only a complete
successful exposure publishes outputs. Lost blocks, callback deactivation
and numerical rejection cannot splice two partial exposures together.
Close the PipeWire node before closing the graph.

## Deferred CUDA publication

Use an interactive control thread and at least two default threads
(`julia --threads=2,1`). Both the driver and Node need a Linux PipeWireAO
build supporting deferred ndarray completion and publication windows.
Use an event-driven data loop.
The ordinary captured graph Node remains
synchronous.

```julia
worker = prepare_captured_worker(graph, device; feedback, outputs, readback)
node = PipeWireNode(worker; completion_timeout_ns=budget_ns,
    publication_margin_ns=margin_ns, run_control=true)
try
    run!(node)
finally
    close(node)
end
```

Use a single external input. Include every required command and supervision
output in host readback. The Node owns its worker and completion descriptor.
The data loop stages the input and metadata before returning the input loan.
A readiness notification resumes the same activation. The Node checks the
publication budget after copying the complete set into unavailable output
buffers and before accepting controller history. Rejection or expiry withdraws
the set. While the slot drains, intervening inputs are dropped. Reset requires
an idle slot. Closing can still wait for the CUDA driver.

Choose a positive timeout measured from filter ingress and reserve a margin
for final publication and downstream work. The receiver must independently
check acquisition age, command identity and the maximum hold duration. An
ingress timeout alone cannot guarantee end-to-end delivery.

## Device-only RDMA execution

| Prepared execution | PipeWire option | Boundary behavior |
| --- | --- | --- |
| Ordinary graph or capture | Default | Host buffers, including negotiated MemFd |
| Synchronous graph or capture | `staged_rdma=pool` | Pinned host staging in both directions |
| Supported CUDA capture | `device_rdma=pool` | Device copies to and from fixed capture storage |
| Progressive CUDA readout or reconstructor | `device_rdma=pool` | FIFO blocks, output only on accepted completion |
| Independent CUDA composition | Prepare with `device_io=true`, then pass `device_rdma=pool` | Retain the other camera's correction between arrivals |
| Custom single-input `RDMAExecution` | `pool=pool` | Application submits on the borrowed stream |

The two RDMA modes are synchronous and mutually exclusive. Both require
a capable peer, a GPUDirect-enabled native library and the
[device-loan bindings](https://github.com/DarrylGamroth/PipeWireAO.jl/blob/8be0affb1dd31e326a3acc61e3a4065ea353a27e/README.md#gpudirect-rdma-buffer-loans).
That guide covers setup, slot numbering and teardown. The portable
SDK 5 artifact has GPUDirect disabled. Keep asynchronous host publication and
device-loan execution on separate nodes.

A dedicated PipeWire coordinator can use `RDMAExecution` with the matching
PipeWireAO.jl bindings and GPUDirect-enabled native host. Prepare named
graph boundary formats and a device executor once. For example,

```julia
plan = RDMAExecution((pixels=image_format,), (command=command_format,)) do stream, input, output
    replay_device!(graph, stream, input.pixels, output.command)
end
accepted = plan(pool, (pixels=image_buffer,), (command=command_buffer,);
    peer_complete=completion_observed)
```

Here `replay_device!` is the application's device entry point. It must accept
device addresses under the negotiated formats, stage any state updates and
return a Boolean publication decision. The buffers are exclusive dequeued
`FilterBuffer` loans from the exported pool. Never wrap the addresses as CPU
arrays. A false return suppresses publication. A completion error requires
quarantine. Submit work on the borrowed CUDA stream or join it there before
returning. Finish synchronizes that stream.

For synchronous `PipeWireNode` execution, pass `staged_rdma=pool` to an
ordinary prepared graph with fixed calibration and `parameter_ports=false`,
or to a prepared captured graph. Prepare 2 to 64 repetitions of the ordered
input and output capacities. Export the input slots to the producer before
construction. The filter supplies rotating output DMA-BUFs. Require the
peer to finish DMA before each queue or return. Close the node before the
pool. This mode waits for device-to-host input staging and host-to-device
output publication on the data loop, in addition to graph-internal copies.
Use the direct executor above for a device-only path.

Ordinary graph nodes keep their host callback interface. The coordinator must
arrange peer registration, completion, metadata, deadlines and queueing.
The CPU driver tests include named device handoff in `test/rdma.jl`.

Use `PipeWireNode(captured; device_rdma=pool, rate=(1000, 1))` for synchronous
CUDA capture replay in the pool context. Prepare with `readback=()` when
host outputs are unnecessary. Each input is copied device-to-device to its
fixed capture address. A four-byte status read determines rejection before
copying each published output device-to-device. Metadata remains host-visible.
The pool stream must finish before returning the loans. For a single-source
custom executor, use `PipeWireNode(plan; pool, rate=(1000, 1))` with an
`RDMAExecution` that submits directly against the borrowed addresses.
Keep registrations alive through completion and close the node before the pool.

For CPU-only verification, follow the
[CI setup](../../.github/workflows/cpu.yml) for the native driver double
and matching bindings, then run the focused tests from the repository root.

```sh
julia --startup-file=no --threads=3,1 --project=julia/FilterGraphPipeWire/test \
  julia/FilterGraphPipeWire/test/device_loans.jl
```

The interactive thread also exercises completion signal setup and shutdown on Linux.
Alternatively, set `FILTERGRAPH_TEST_RDMA=1` with that provider to include
the tests in the full package suite. These tests check publication and
recovery with simulated storage. Hardware transfer and timing qualification
remain separate.

### Progressive and independent device inputs

Use the matching PipeWireAO native device callback implementation with FIFO
and independent-input support. Prepare the pool and graph in the same CUDA
primary context. Export producer slots before attaching the pool. Keep the
pool alive until the node has closed. Use column-major payloads in negotiated
port order. External Bool inputs require validation outside this interface
and are rejected. Keep validity production and consumption in the graph.

```julia
# Attach exactly one prepared owner to this pool.
node = if mode === :readout
    PipeWireNode(readout_graph; device_rdma=pool, rate)
elseif mode === :reconstructor
    PipeWireNode(prepared_reconstructor; device, device_rdma=pool, rate)
elseif mode === :composition
    captured = prepare_captured_graph(composition, device; device_io=true)
    PipeWireNode(captured; device_rdma=pool, rate)
else
    throw(ArgumentError("unknown device execution mode"))
end
```

- A GPU readout graph copies each block device-to-device before returning
  its loan. WFS processing and reconstruction may continue on private
  streams. Only an accepted terminal block publishes outputs. Close the
  readout graph after the node.
- A prepared pyramid or Shack–Hartmann row or readout reconstructor uses
  its own eager device workspace. Configure its parameters before binding.
  Each block runs the existing algorithm admission and completion checks.
  Offsets count rows for row reconstructors and blocks for readout reconstructors.
- A device composition captures camera stages and the shared stage without
  camera host uploads or command host readback. A missing camera contributes
  no new correction. One shared update uses the retained corrections after
  fresh inputs arrive. Device captures require device loans for processing.
  Regular host captures and registered host inputs use separate preparation.

These paths retain internal payloads on the device. Fixed addresses require
device copies at graph boundaries. Status, metadata, supervision and changed
controls still involve the host. Preparation may allocate host buffers.
A failed transfer can occur after a controller commits. Stop processing and
discard the affected owner on a device fault. If the borrowed stream cannot
drain, restart the process before reuse.

## Live host and CUDA stage timing

Set `PIPEWIREAO_PROFILE_STAGES=1` before constructing a CPU graph node
to collect controller and algorithm HdrHistograms. Build the matching
PipeWireAO library with `hdr_histogram` available to Meson. The CPU executor
uses its injected clock and supplies elapsed nanoseconds to the filter at
callback return. Successful fused stages contribute one duration for the
whole group. A worker merges intervals and publishes cumulative statistics
through the PipeWire profiler. Open **Distributions** in either client.
This works without cycle profiling or frame tracing.

Set `PIPEWIREAO_TRACE_STAGES=1` in the Julia host before creating its
`PipeWireNode`. Use matching PipeWireAO.jl, native library and profiler module
builds. Choose **Profile** in the GUI graph or **P** on the TUI Graph page.
The core supplies node identity through the same subscription as cycle timing.

The trace uses the matching FilterGraphs CPU executor. Calls for one candidate
share a local invocation number. `trace_timestamp_ns` reads the trace's
`Clocks.SystemNanoClock()` by default. The trace accepts an injected
`Clocks.AbstractNanoClock` for deterministic tests. `record_stage_span!`
records the algorithm name by index, the two timestamps and completion
status. Dispatch timestamps exclude routing and final
output publication. Fused prefixes are grouped. A deferred candidate, skip,
rejection or aborted invocation has a separate status. Progressive worker schedules are outside this trace.

The disabled path is specialized for `nothing`. Enabling the setting creates
a fixed-size ring for up to 64 stages with names shorter than 128 UTF-8 bytes.
The main loop pauses detailed records when there is no detailed subscriber.
With a matching PipeWireAO runtime, the first two words after the ring carry
the callback's signal and wake-up times. For a single identified input,
the invocation records its acquisition generation, sequence and Header PTS
so a viewer can join it to the WFS frame. The GPU reader uses a copy made
at submission, even when the next callback has already started.
Unset the variable before constructing nodes to disable stage timing.

For a synchronous captured `PipeWireNode`, the same setting enables one
host interval called `Captured graph`. Set `PIPEWIREAO_TRACE_GPU=1` before
construction for a child `GPU replay` interval in pipewireao-gui. The CUDA
extension prepares two private timing events, records them around the
captured launch and reads elapsed time after the existing host readback
synchronization. This includes all work inside the replay and excludes
separate input staging and readback. No individual kernel times are inferred.
Failed and rejected calls, missing event pairs, device loans and asynchronous
worker paths do not provide replay durations. Replacement reuses the node's
trace and prepares fresh events for the replacement context.

To see individual algorithms, set `PIPEWIREAO_TRACE_GPU=algorithms`
before `prepare_captured_graph` and node construction.
Recreate the capture to change modes. Expand the GPU row in the waterfall.
On supported CUDA versions, external event nodes mark algorithm boundaries
inside the replay. The reader uses offsets from the replay start after the
usual synchronization. A fused group shares a measurement. Independent
branches can overlap. Status work and transfers can leave gaps, and
host-only selection has no GPU interval. These intervals measure enqueued
work including scheduling delays. They do not isolate individual kernels.
By default the extra event nodes execute even without a viewer. Prefer `1` for routine
replay measurements and enable individual timings for short investigations.

For either CUDA timing mode, set `PIPEWIREAO_TRACE_GPU_EVERY=N` before
capture to sample the first invocation and every Nth thereafter (positive
integer, default 1). The host span for the captured dispatch is sampled
with its device intervals. PipeWire cycle profiling remains independent.
For algorithm timing with sampling, preparation records two executables
over the same storage. Only the sampled one has external event nodes.
Recreate the graph and node when changing these options.

Set `PIPEWIREAO_TRACE_GPU_ASYNC=1` to read elapsed times and publish the
trace from the second default Julia thread. Use `--threads=2,0` or more
default threads and reserve a monitor CPU. The synchronous output barrier
remains in the callback. There is one outstanding measurement at most.
When the reader still owns the events, the callback increments
`stage_trace.dropped` and runs the ordinary executable. Invocation numbers
include unsampled and dropped frames. Periodic sampling can miss periodic
features and a saturated reader can underrepresent slow frames. Profiling
adds no PipeWire data port.

The trace dictionary stores configured node names and algorithm labels
during setup. A captured dispatch lists up to 63 logical nodes in execution
order under one replay. If the name list exceeds the dictionary,
the dispatch still reports timing. The observer displays a name without
its label if both do not fit in a 128-byte slot. A hot replacement with
different node names reports an anonymous group until the PipeWire Node
is recreated, preserving the original trace dictionary for older samples.
