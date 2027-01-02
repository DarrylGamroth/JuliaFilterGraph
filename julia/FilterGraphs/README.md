# FilterGraphs

[![CI](https://github.com/DarrylGamroth/JuliaFilterGraph/actions/workflows/cpu.yml/badge.svg?branch=main)](https://github.com/DarrylGamroth/JuliaFilterGraph/actions/workflows/cpu.yml)
[![Codecov for the FilterGraphs test suite](https://codecov.io/gh/DarrylGamroth/JuliaFilterGraph/branch/main/graph/badge.svg?flag=FilterGraphs)](https://app.codecov.io/gh/DarrylGamroth/JuliaFilterGraph/flags)
[![Tested with Aqua.jl](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](test/aqua.jl)

`FilterGraphs` prepares and processes Julia-native Filter Graph Ndarray
DAGs. Scientists define Algorithms in ordinary Julia with `@algorithm`; a
PipeWire `filter.graph` SPA-JSON configuration instantiates them as Nodes and
connects their typed Ports.

```julia
using FilterGraphAlgorithms
using FilterGraphs

import FilterGraphAlgorithms: process!

graph = prepare_graph(
    "filter-chain.conf";
    algorithms=(LeakyIntegratorF32, MyAlgorithms.algorithms()...),
)

inputs = (input=input_buffer,)
outputs = (output=output_buffer,)
result = process!(outputs, graph, inputs)
```

In-memory applications may pass the graph dictionary to
`prepare_graph(document; algorithms)`. The dictionary uses the same Node,
Link and external Port fields as the parsed configuration file.

Choose the storage strategy at preparation. `FilterGraphs.Auto` is the
default and permits fusion and storage reuse for private intermediates.
For an ordinary buffered reference on the same graph use
`prepare_graph(document; algorithms, strategy=FilterGraphs.Materialized)`.
The same keyword works with `prepare_composition`. Device capture inherits
the choice, including when host pixel selection was requested. Both paths
use the same numerical settings, public ports, rejection rules and feedback.
Inspect `FilterGraphs.execution_plan(owner)` outside the frame loop for
the strategy and the names selected by the primary fusion pass. Optional
host input replays and buffer aliases are separate from that list.

For a native captured graph with a device-resident consumer, call
`process_device!(consume, captured, inputs[, input_metadata])`. After
completion, a successful frame gives the consumer read-only access to the
selected device arrays for the duration of the callback. The consumer
finishes all work on those arrays before returning. The captured owner
stays busy during that borrow. Expected rejections suppress the callback. Use
`FilterGraphs.with_device_outputs(consume, captured)` for a read-only borrow
after the latest frame has completed, without running another frame.

For a parent CUDA graph with exclusive access to a qualified child, call
`FilterGraphs.prepare_captured_replay(captured)` once and record the parent with
`FilterGraphs.replay_bindings(replay)`. The bindings describe the retained CUDA
child, its fixed device input and output arrays, its status word, and its normal
replay stream. The parent supplies the inputs, checks the child's status before
using results, and guards every remaining stage and later frame after failure.
Keep the parent and its arrays rooted and order any cross-stream accesses to
child buffers.

Call `FilterGraphs.with_captured_replay!(replay, stream, roots) do ... end` to
run the parent and complete its child from a single status boundary. The callback
waits for completion and returns the child's signed `Int32` status, with zero
for success. Only the final completed frame is published to the host. A rejection
or exception faults the child until a joint reset. The caller must finish any
outstanding snapshots and previous work before switching to a different stream.
Advance model time and publish application results according to the parent's
completion receipt. This interface is available in-process without a PipeWire
connection.

For the closed-loop physical-mirror controller chain, use
`prepare_controller_graph(graph, publisher)` on a prepared CPU Graph or CUDA
captured Graph. Its default publishes the validated limited command at command
readiness, through `publisher(command, metadata)`. Ordinary
`process!(outputs, controller, inputs, metadata)` still completes feedback before
returning or accepting another frame. Generic Graph processing is unchanged.

For a progressive projection, connect a Shack–Hartmann or pyramid measurement
block's `measurements` to `ordered-input` on `dense-vector-reconstructor-f32`.
Keep the full measurement column count and the corresponding measurement
and calibration schemas. Read `output`. The examples in
[shack-hartmann](../../examples/shack-hartmann/readout.conf) and
[pyramid](../../examples/pyramid/readout.conf) name this export `reconstructed`.

`prepare_graph` binds the producer's columns, count and rate. `FilterGraphs.Auto`
may combine adjacent private nodes for fixed FP32 coefficients. Taps, fan-out,
weights and replaceable parameters keep separate nodes. For pyramid sensing,
fusion also requires at most 2²⁰ columns and a sum of absolute coefficients
≤ 7/8 in each row. This protects the gain update if projection could overflow.
`FilterGraphs.Materialized` keeps the counted measurement block explicit.
Use `incremental-dense-reconstructor-f32` directly for external indexed inputs.

For a Graph fed by detector row or region blocks, choose the CPU execution
layout at the Graph level. The Algorithm `config` objects continue to describe
scientific preparation; `execution.cpu` belongs to deployment:

```text
filter.graph = {
    execution = {
        cpu = {
            row_workers = 4
            worker_thread_ids = [3 4 5 6]
            matrix_layout = sharded
        }
    }
    nodes = [ ... ]
    links = [ ... ]
    inputs = [ ... ]
    outputs = [ ... ]
}
```

Use `prepare_cpu_progressive_graph(path; algorithms)` to apply that layout.
Its worker adapter currently targets `incremental-dense-reconstructor-f32`;
upstream row or region WFS Nodes process newly ready measurements in their
ordinary Graph order. `row_workers = 0` selects the serial progressive path
and needs no extra Julia threads. Explicit preparation keywords override the
file. If both execution settings and preparation keywords are omitted, the
existing default of `max(1, Threads.nthreads() - 1)` workers applies. Worker
IDs are Julia default-pool thread IDs, not physical CPU IDs;
deployment owns physical affinity and reserves a coordinator thread. `sharded`
packs each worker's matrix rows into a private column-major matrix at Graph
preparation and Parameter replacement; `shared` retains the single prepared
matrix. The executor keeps the scientific column order in either layout.
`prepare_graph` rejects a configuration requesting workers so a deployment
cannot silently ignore the layout.

Run the pixel-pyramid example with an environment containing the packages.

```sh
julia --project=/path/to/environment --startup-file=no examples/pixel-pyramid-row/run.jl
```

The region-block examples are
[`pyramid/readout.conf`](../../examples/pyramid/readout.conf)
and
[`shack-hartmann/readout.conf`](../../examples/shack-hartmann/readout.conf).
They publish newly complete WFS measurements to the incremental reconstructor
on each detector block while retaining one terminal reconstructed output.
Captured backends use fixed storage and publish outputs atomically. Borrowed
external measurement inputs use a bounded copy.

The opt-in GPU progressive experiment offloads
only incremental reconstruction to CUDA while retaining the checked CPU WFS and
controller. `prepare_gpu_readout_graph` additionally prepares GPU pyramid or
Shack–Hartmann WFS, incremental reconstruction and a captured controller,
projection and command suffix. Intermediate data stays on-device, with one
terminal wait and final output transfer. The readout owner can be wrapped in a
[PipeWire node](../FilterGraphPipeWire/README.md#progressive-cuda-readout).
It uses bounded host staging and one exposure at a time.

CUDA capture can schedule one independent pair of contiguous branches in
the ordinary graph or in the suffix after progressive reconstruction.
Each branch needs at least two supported nodes and disjoint output storage.
The branches can reconverge at a node or finish on separate output ports.
Capture keeps separate failure status and workspace for the second branch.
The join preserves graph-order rejection and staged mirror state. A sensor
failure also blocks both branches. Unqualified topologies, state transitions,
drivers or devices use serial capture. A dependency graph permits overlap.
Actual concurrency depends on available GPU resources.

An acquisition path can supply standard FGN sample identity without exposing
PipeWire types to an Algorithm.

```julia
metadata = (
    input=SampleMetadata(41, 0; timestamp_nanoseconds=100, terminal=true),
)
result = process!(outputs, graph, inputs, metadata)
published_metadata = FilterGraphs.output_metadata(graph)
```

The prepared Graph owns fixed routes, internal buffers, and each Node's Plan and
Workspace. Each Algorithm/Node owns its candidate-state commit boundary.
Repeated processing does not parse configuration or resolve Algorithm labels.
On success, `result` is a Boolean `NamedTuple` keyed by external output Port.
Read a buffer only when its Port is `true`. A `false` Port leaves its buffer
unchanged and unpublished.

### When a Node rejects a frame

For ordinary CPU and captured GPU graph execution, `process!` returns the
rejecting Algorithm's declared failure enum. Every caller-supplied output
buffer keeps its contents from entry, even if it was a fresh buffer.
`FilterGraphs.output_metadata(graph)` retains the last published metadata.
`FilterGraphs.rejection_context(graph)` identifies the rejecting Node, its
reason and the admitted input metadata. Read this diagnostic before the next
admitted call.

The rejecting Node discards its candidate numerical update. Earlier Nodes
keep updates they already committed. For example, a dither generator can
advance even if the downstream gain estimator rejects its measurement. Submit
the next frame according to the Algorithm's sequencing rules. Replaying a
rejected frame can advance an upstream Node again. An unexpected GPU execution
error raises a `CapturedGraphFault` and requires a successful reset or a new owner.

These publication guarantees apply to the ordinary graph's external outputs.
[Direct Algorithm calls](../FilterGraphAlgorithms/README.md#when-an-algorithm-rejects-a-frame)
can write their buffers before detecting a failure. The specialized controller
graph with `publication=:early` can already have sent the mirror command when
feedback rejects. In that case the command and its metadata stand, the other
outputs stay unpublished, and the owner faults until `reset!`.

### Ports and parameters

The first slice supports complete and conditional column-major Frame Data
Ports, reduced exact Port-rate ratios, optional FGN-compatible sample metadata,
and metadata propagation in one serial execution domain. A required consumer
of an absent Port is skipped while independent ready Nodes continue. Parameter
Ports named in `filter.graph.inputs` are excluded from per-sample routing and
are updated as one checked transaction:

```julia
replace_parameters!(
    graph,
    "flat" => flat_calibration,
    "background" => background_calibration,
)
```

External `inputs` and `outputs` entries can be endpoint strings or objects with
`name` and `endpoint` fields. A string retains the Algorithm Port name. An
object assigns a unique external name when several Nodes use the same Port
name:

```text
inputs = [
    { name = woofer-input endpoint = "woofer:ordered-input" }
    { name = tweeter-input endpoint = "tweeter:ordered-input" }
    { name = woofer-matrix endpoint = "woofer:reconstructor" }
    { name = tweeter-matrix endpoint = "tweeter:reconstructor" }
]
outputs = [
    { name = woofer endpoint = "woofer:output" }
    { name = tweeter endpoint = "tweeter:output" }
]
```

The external name keys the input/output `NamedTuple`, reported formats, metadata,
and Parameter replacement calls such as `replace_parameters!(graph,
"woofer-matrix" => matrix)`. It preserves the selected Port's shape, schema,
and numerical meaning. Links continue to use endpoint strings and Algorithm
Port names. External names must be unique within inputs (including Parameters)
and within outputs.

Every replacement Plan is prepared before active state changes. Parameter and
Property replacement is a separate control-plane transaction. This control call
on a bare Graph is serialized with `process!`. `FilterGraphPipeWire` owns
the concurrent deployment handoff: it prepares away from the data loop and
adopts one pending typed transaction at the next Graph callback boundary.

A capacity-one captured Graph can update qualified `node:closed` Properties
on supported controllers. `FilterGraphs.captured_loop_properties(graph)` lists
the available names and their current Boolean values. Use
`replace_properties!(graph, "controller:closed" => false)` between frames. An
accepted update preserves controller history and resident feedback. `reset!`
clears that history and feedback and keeps the last accepted loop settings.
Captured pipelines keep their authored settings for the lifetime of the owner.

The row-block Algorithms `PixelCalibrationRowU16F32` and
`PyramidPixelRowF32` consume the established FGN metadata and block conventions.
The repository Graph fixture links calibrated rows directly into pyramid
measurement and checks numerical results, metadata propagation, multi-Node
Parameter Port replacement, recovery without mixed generations, and warmed
allocation. `FilterGraphPipeWire` exercises the fixture through its borrowed
buffer callback.

`prepare_latest_hold` retains one slower input for an admitted integer number of
faster primary cycles. `prepare_synchronized_inputs` processes only after every
equal-rate Port supplies a matching sample. The default sequence mode owns one
pending window and matches by publication sequence. A discontinuity flag is propagated on
an accepted exposure. A flagged replay of a closed exposure is dropped. When
the producer restarts its counter, drain old arrivals and call `reset!` on the
synchronized owner before admitting the new stream.

Set `match=:acquisition` to match the acquisition domain, generation, and
physical exposure sequence. Publication sequences and Header timestamps can
differ. A delivered sample without an identity retires pending exposures. A
newer generation resets Graph state once and permits a sequence restart. A
producer-domain change closes admission permanently and requires reconstruction
of the owner. `reset!` preserves that domain pin, generation, and sequence watermark.
`incoherent_arrivals` and `domain_changes` expose rejected metadata and domain
replacement.

Use `metadata_mode="source-exposure"` on `frame-delay-f32` when a delayed
sample feeds this matcher. For a two-frame delay, tick 103 can carry the value
and acquisition identity from exposure 101 while retaining tick 103's
publication sequence and timestamp. The default `"tick-aligned"` mode uses
the current input's metadata. Initial values after preparation or reset have
no source acquisition in source-exposure mode. Submit the output to the
matcher once it carries an identity, so startup values leave other sensors'
pending exposures available for pairing.

Set `buffer_depth` above one in acquisition mode to retain more than one pending
physical exposure. Supply increasing acquisition sequences on each Port. When a
Port advances, an older window expires if it still needs that Port. Opening a
feasible window at capacity evicts the oldest window. `expire!` abandons the
oldest pending window, and `synchronized_input_counters` reports capacity
evictions as `overflow_windows`, also included in `expired_windows`. A late or
retired acquisition counts as a `stale_arrivals` event. Preparation allocates
payload and metadata storage for every configured Port at every depth slot.

`FilterGraphPipeWire.PipeWireNode(synchronized; fifo_inputs=true)` also enables
FIFO dequeue in the PipeWire transport. The join's depth applies after delivery
to the callback. An acquisition callback orders its arrivals by generation and
physical sequence, and each retained exposure carries its own metadata records.

Use `prepare_scheduled_inputs` for a host-owned shutter schedule. Register a
logical acquisition with `schedule!`, including the expected physical identity
of every required Port and the shutter-close and deadline times. The Port
identities can belong to different camera domains. `accept!` copies arrivals
without stepping the Graph. The host calls `poll!` with the current monotonic
time on arrivals and when an exposure is due, including during input silence.
`next_poll_ns` gives the next due time for the oldest pending exposure. In a
live deployment, use a PipeWire driver cycle if it can service that time within
the control budget. Otherwise the host can arrange a one-shot wake. A simulation
can advance its model clock directly. A complete set can run from shutter close
up to the exclusive deadline. At or after the deadline the owner retires that exposure,
even if all inputs were staged. The default holds the last command without
changing Graph state. For a Graph whose sole output is a single terminal
`ModalLqgF32` command, `:predict_only` runs just that controller on expiry.
The full measurement front end runs for complete sets. The decision reports
`:predict_only` whenever that controller steps with validity false. A trusted
schedule in a newer logical
generation cancels pending older exposures and resets the Graph once. An
explicit `reset!` also cancels pending exposures and resets the Graph, retaining
its logical and clock fences. Configure one owner per independently timed
group. See the serialized host calls in the [multi-rate example](../../examples/multirate-exposure/README.md).

### Independent graph composition

`filter.composition` describes a **graph composition**: independent input
**branches** followed by one **shared graph**. `PreparedComposition` is its
serialized CPU execution owner. A branch is an ordinary complete-frame graph
with one camera input, one private controller-feedback input, and one vector
correction output. The shared graph combines retained branch corrections and
produces the common command plus separate controller-feedback vectors. This
execution boundary is distinct from deployment calibration or offset composition.

A descriptor references ordinary SPA-JSON graphs relative to its own directory:

```json
{"filter.composition":{"branches":[
  {"name":"a","graph":"a.conf","input":"a-image",
   "correction":"a-correction","feedback":"a-feedback",
   "shared-input":"a-command","shared-feedback":"a-returned"}
],"shared":"shared.conf"}}
```

Names of nodes, parameter ports, and external outputs are globally unique;
ordinary `node:property` names remain intact. Camera inputs and branch telemetry
are public. Delayed feedback inputs and shared feedback outputs are private.
All declared graph files remain source inputs; exporters must copy, resolve and
hash those files alongside the descriptor.

An optional branch `rate: [numerator, denominator]` declares that camera's native
port rate in Hz. It must contain positive UInt32 integers. The independent
arrival path imposes no rate-ratio constraint. Without this declaration the
owner's base rate supplies the camera port rate. The shared command port retains
the owner's nominal rate; command publications follow accepted input events and
do not define a new periodic clock or alter the camera exposure clock.

By default, `prepare_composition` publishes all outputs except private feedback.
Pass `outputs=(:command,)` to expose just the port named `command`, or select
several public ports in the order the caller needs. Select ports before
capture. A CPU branch that starts with pixel selection and has no other
camera consumer reads a dense Float32 image or a borrowed PipeWire image
directly. The branch owns the packed pixels and retains no camera pointer.
By default a captured stage uses its fixed input buffer for replay.
With CUDA, `prepare_captured_graph(composition, device; registered_inputs=true)`
uploads contiguous registered camera buffers directly before replay. The owner
must keep the entire input stable and registered until the call returns.
The transfer finishes before graph launch, so a failed graph fence cannot
extend the camera loan. This works with rotating buffers of any declared
shape. Non-native layouts and ordinary host arrays keep the staging fallback.
For PipeWireAO, configure `pipewireao.cuda-input-device` on the filter to
register its input pools. Each stage reads back its status and selected outputs. Intermediate
corrections and delayed feedback stay on the device. CUDA captures the pinned
camera transfers and readbacks in the stage replay. Runtime property updates
still take effect before that stage runs.

If the application explicitly calls `GC.gc()` while replacing a CUDA
composition, follow it with `CUDA.synchronize(; blocking=true)` on the setup
thread before connecting the new node. Otherwise the first synchronization
in the real-time callback may release resources from the previous graph
and compile cleanup methods. Keep collection and graph teardown outside
the frame loop.

An idle GPU can also delay the first transfer or replay. Before enabling
a deadline-sensitive loop, check a small round trip on the selected device
using separate buffers. This wakes the device without advancing controller
state. Repeat the check after a long idle interval. Synchronization alone
can drain pending work without submitting any new work.

`process!(outputs, composition, arrivals, metadata)` accepts a partial NamedTuple
of camera arrivals with matching metadata keys. A missing camera contributes
its retained correction, initially zero. Each arrived branch executes once in
descriptor order, then the shared graph executes once. SCC incomplete-pair
priming suppresses only that branch. Other rejection or exceptions latch failure
until reset, because earlier branch state may already have advanced.

After publication, the separate feedback vectors replace their branch slots.
Each branch consumes its latest slot on its next update, followed immediately
by a new shared publication. Feedback is never applied merely because another
camera arrived. Open controls retain their Algorithms' ordinary hold semantics.
Global `reset!` clears all graphs, retained corrections and feedback together.

Combined command metadata has its own UUID domain, reset generation and
publication sequence in an independent acquisition identity record when that
capability is declared and negotiated. It carries no invented exposure interval
or camera trigger annotation. A derived PipeWire publication can carry its own
absolute production event, REALTIME by default or explicit TAI with a validated
host offset. Neither the label nor offset establishes clock accuracy or physical
synchronization.
`composition_observation` exposes reset generation,
publication sequence, triggering branches and each retained camera contributor.
This CPU data-plane contract provides no physical-device or deadline qualification.
Header publication counters remain independent of retained camera acquisition
identities. Every data Port requires Header; other independent records are
explicit cold capabilities selected by its role.

The public naming authority for this boundary is this section. `filter.composition`
and `PreparedComposition` name the graph execution composition; `branch` and
`shared` retain their graph meanings. `input`, `correction`, and `feedback` refer
to existing named Algorithm ports. `domain`, `generation`, and `sequence` preserve
the adopted `SampleAcquisitionIdentity` vocabulary at the native boundary.
No instrument controller, deployment calibration, or wire protocol is defined here.

Warmed composition processing uses prepared stage and port tuples. Native
callbacks use one fixed tuple of camera wrappers plus a presence mask, so new
arrival combinations do not create new tuple types. Trigger snapshots are
constructed only by `composition_observation`.

Historical native 2.x / BufferProperties allocation evidence on Julia 1.13.3
with one default thread used two one-dimensional branches and preallocated arrays, metadata, and native buffers:

| Warmed call | Before (bytes) | After (bytes) | After median (ns) |
| --- | ---: | ---: | ---: |
| Checked FG, one camera | 34,080 | 0 | 831 |
| Checked FG, both cameras | 43,616 | 0 | 1,092 |
| Actual FGPW callback, one camera | 39,600 | 0 | 1,142 |
| Actual FGPW callback, both cameras | 49,504 | 0 | 1,423 |

Measurements use a function barrier for `@allocated` and BenchmarkTools with
100 samples and one evaluation per sample. Caller setup, compilation,
exceptions, and diagnostic snapshots are excluded. Native timing inputs carry
the former Header and BufferProperties layout. These timings have not been
remeasured for the native 3.x independent-record cohort. Current allocation
regressions retain complete physical identities independently of publication
counters and cover each camera alone and simultaneous arrivals. The historical
synthetic timings provide no physical-device or deadline qualification.
