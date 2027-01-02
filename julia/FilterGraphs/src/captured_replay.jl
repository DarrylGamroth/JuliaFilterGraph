function _captured_replay_bindings end
function _check_captured_replay_stream end
function _drain_captured_replay_stream! end

struct _CapturedReplay{G,E,I,O}
    graph::G
    executable::E
    inputs::I
    outputs::O
end

"""
    device_output_bindings(graph::PreparedCapturedGraph)

Return the graph-owned device output bindings for recording a dependent device
operation. Array identities remain fixed across a successful `reset!`. The
bindings alone convey addresses, without establishing that a frame succeeded.
Execute operations that read these arrays within a successful
[`process_device!`](@ref) borrow or the ordered parent of a composed replay.
Treat the arrays as read-only and serialize recording with the graph owner.
"""
device_output_bindings(graph::PreparedCapturedGraph) = graph.device_outputs

"""
    with_device_outputs(f, graph::PreparedCapturedGraph)

Call `f(outputs)` with read-only device arrays from the latest successful
completed frame. The graph stays busy during the callback. The caller must
serialize this borrow with all graph and snapshot operations and finish any
outstanding device work before borrowing the arrays on another stream. The
callback must finish all use of these arrays before returning or throwing.
Throw `ArgumentError` if reset or rejection has left no completed frame.
Return the callback's result.
"""
function with_device_outputs(f::F, graph::PreparedCapturedGraph) where {F}
    _throw_unavailable_captured_graph(graph)
    graph.snapshot_available || throw(ArgumentError("no completed captured output is available"))
    graph.state = CapturedGraphRunning
    try
        return f(graph.device_outputs)
    finally
        graph.state = CapturedGraphReady
    end
end

"""
    prepare_captured_replay(graph::PreparedCapturedGraph)

Prepare a retained binding to the graph's fixed addresses and native CUDA child
graph for composition. Only device-only execution profiles qualified for
deferred completion are admitted. The graph must be ready, with no required
sample metadata, camera metadata updates, or internal feedback bindings.
Use [`replay_bindings`](@ref) to record the parent and
[`with_captured_replay!`](@ref) to execute it.
"""
function prepare_captured_replay(graph::PreparedCapturedGraph)
    _throw_unavailable_captured_graph(graph)
    return _prepare_captured_replay(graph.context, graph)
end

_prepare_captured_replay(context, graph) =
    throw(ArgumentError("captured replay composition requires a supported CUDA graph"))

"""
    replay_bindings(replay)

Return the named tuple `(; inputs, outputs, status, child, stream)` for recording
a parent CUDA graph. Fill the fixed input arrays before each child execution.
Read outputs only after the child succeeds. The one-element device `Int32`
status array is read-only, with zero indicating success. Copy its exact signed
value for the first rejected child before another child can overwrite it.
`child` is the CUDA recording, and `stream` is the graph's ordinary replay stream.
Keep the replay binding alive for the lifetime of the parent and serialize use
of the bound graph.
"""
function replay_bindings(replay::_CapturedReplay)
    return _captured_replay_bindings(replay.graph.context, replay)
end

"""
    with_captured_replay!(f, replay, stream, roots)

Run `f()` with exclusive use of the child graph. The callback runs the parent on
`stream` in the child's CUDA context. It must guard all later work after the
first rejection, wait for all submitted work, then return the final `Int32`
status. Return zero only when the last child execution and its consumers
succeeded. For a downstream rejection, throw after reconciling the accepted
prefix of the parent. The caller serializes graph and parent operations and
must finish earlier work, including output snapshots, before changing streams.

A successful replay publishes availability and metadata for its final frame.
A child rejection retains the graph's rejection diagnostic and throws
`ArgumentError`. An exception faults the child graph and preserves the
original error. `roots` must retain the entire parent and all storage it may
still access. If draining the parent stream fails during recovery, the child
retains these resources and prevents reset. The caller must preserve their
contents, addresses and external ownership while this work is undrained.
"""
function with_captured_replay!(f::F, replay::_CapturedReplay, stream, roots::R) where {F,R}
    graph = replay.graph
    _throw_unavailable_captured_graph(graph)
    graph.executable === replay.executable && graph.device_inputs === replay.inputs &&
        graph.device_outputs === replay.outputs ||
        throw(ArgumentError("captured replay bindings changed"))
    _check_captured_replay_stream(graph.context, stream)
    graph.snapshot_available = false
    _clear_rejection!(graph.rejection)
    graph.state = CapturedGraphRunning
    try
        preflight = _preflight_captured_nodes(graph.nodes, graph.rejection)
        isnothing(preflight) || _reject_captured_replay!(graph, preflight)
        status = GC.@preserve replay roots begin
            try
                f()::Int32
            catch
                _drain_captured_replay_stream!(graph.context, stream, replay, roots)
                rethrow()
            end
        end
        result = _complete_captured_nodes!(graph.nodes, status, graph.rejection)
        isnothing(result) || _reject_captured_replay!(graph, result)
        iszero(status) || error("unhandled captured replay status $status")
        _publish_captured_metadata!(
            values(graph.published_metadata), graph.output_metadata_sources,
            graph.default_input_metadata,
        )
        graph.snapshot_available = true
        graph.state = CapturedGraphReady
        return graph.availability
    catch error
        _fault_captured_graph!(graph, :execution, error)
        rethrow()
    end
end

@noinline function _reject_captured_replay!(graph, result)
    _rejection_inputs!(graph.rejection, graph.default_input_metadata)
    error = ArgumentError("captured replay rejected: $result")
    _fault_captured_graph!(graph, :rejection, error)
    throw(error)
end
