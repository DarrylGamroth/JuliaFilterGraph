# FilterGraphPipeWire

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

## Scheduled exposures

Call `service_scheduled_inputs!` on the host that serializes registrations,
sensor arrivals, and driver wakes. It drains due exposures in order, offers
available outputs from the final decision to a synchronous publisher,
and checks the site's actuation policy immediately before that handoff. The
receiver checks the age again when applying the command. PipeWire supplies the
driver clock. The [multi-rate example](../../examples/multirate-exposure/README.md#shutter-deadlines)
shows how to connect the graph and the host.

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
On both CPU and GPU, a declared rejection in this service holds the last
published command and requires reset before another command can publish.
An upstream controller may already have advanced when a later node rejects.
A reset clears the retained vector. PipeWireAO propagates callback faults out
of the standalone service loop, so restart the failed service with a fresh
owner. Captured services accept complete frames in the graph's declared layout.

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

Scientific algorithms remain in FilterGraphAlgorithms. The native SDK requires
PipeWireAO 0.9.7 / PipeWireAO_jll 4.0.2+0 or newer within the supported majors.
Owner-loop command endpoints additionally require a native SDK exporting
`pw_ndarray_filter_get_loop`.
