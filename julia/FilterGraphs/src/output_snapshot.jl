@enum OutputSnapshotState::UInt8 begin
    SnapshotIdle
    SnapshotEnqueuing
    SnapshotPending
    SnapshotReady
    SnapshotFailed
    SnapshotClosed
end

"""One reusable destination and its native transfer resources. Release it with `close`."""
mutable struct OutputSnapshot{G,A,S,T}
    const graph::G
    const destination::A
    const source::S
    const transfer::T
    @atomic state::OutputSnapshotState
end

function _prepare_output_snapshot_transfer(context, source)
    throw(ArgumentError("output snapshots require a native CUDA or AMDGPU captured Graph"))
end

function _pin_output_snapshot_destination! end
function _unpin_output_snapshot_destination! end
function _with_output_snapshot_device end
function _enqueue_output_snapshot! end
function _output_snapshot_complete end
function _drain_output_snapshot! end

# Raw-pointer copies can outlive their submitting task and even a throwing
# native call. Retain every registration and its buffers until explicit close.
# Registration and release happen outside the frame callback.
const _live_output_snapshots = IdDict{OutputSnapshot,Nothing}()
const _live_output_snapshots_lock = ReentrantLock()

"""
    prepare_output_snapshot(graph::PreparedCapturedGraph, name::Symbol, destination::Array)

Prepare a reusable snapshot of a selected device output on CUDA or AMDGPU.
`destination` must have the Port's shape and element type and belong exclusively
to this snapshot while registered. Use ordinary, unregistered Julia Array
storage that is disjoint from other live snapshots and keep its backing address
fixed. Port eligibility is independent of ordinary host `readback`.

Prepare and `close` at serialized lifecycle boundaries. The owner must call
`close` before resizing, unpinning, or releasing the destination. A pending or
failed transfer can require a blocking drain during `close`. If cleanup fails,
the registration and all transfer storage stay retained and `close` can be retried.
"""
function prepare_output_snapshot(graph::PreparedCapturedGraph, name::Symbol, destination::Array)
    _throw_unavailable_captured_graph(graph)
    haskey(graph.output_formats, name) ||
        throw(ArgumentError("output snapshot requires a selected output Port: $name"))
    format = graph.output_formats[name]
    eltype(destination) === format.element_type && isbitstype(eltype(destination)) ||
        throw(ArgumentError("output snapshot destination must match the Port's bits element type"))
    size(destination) == format.shape ||
        throw(DimensionMismatch("output snapshot destination must match the Port's shape"))

    context = graph.context
    prepared = nothing
    try
        return _with_captured_context(context) do
            lock(_live_output_snapshots_lock) do
                # HIP can accept a repeated registration without taking another
                # reference. Keep overlapping destinations under one owner.
                overlaps = any(keys(_live_output_snapshots)) do live
                    live.destination === destination ||
                        _external_output_overlap(live.destination, destination)
                end
                overlaps && throw(ArgumentError("output snapshot destination overlaps a live snapshot"))
                source = graph.device_outputs[name]
                transfer = _prepare_output_snapshot_transfer(context, source)
                snapshot = OutputSnapshot(graph, destination, source, transfer, SnapshotIdle)
                _live_output_snapshots[snapshot] = nothing
                try
                    _pin_output_snapshot_destination!(context, destination)
                catch
                    delete!(_live_output_snapshots, snapshot)
                    rethrow()
                end
                prepared = snapshot
                return snapshot
            end
        end
    catch error
        # Context restoration can fail after registration, before the caller
        # receives a handle. Use the transfer's device scope to release it.
        if prepared !== nothing
            try
                close(prepared)
            catch cleanup
                throw(CompositeException(Any[error, cleanup]))
            end
        end
        rethrow()
    end
end

"""
    try_snapshot!(snapshot::OutputSnapshot) -> Bool

After successful `process!` or `process_device!`, enqueue a snapshot of that
frame before allowing the owner to process another frame. The graph owner calls
this while serialized with processing, reset, and close. Return `false` when no
successful frame is available or the transfer slot is unavailable. An accepted
request copies to private device staging on the graph stream, then to the host
destination on a separate stream. Submission performs no completion wait.
Native submission errors leave the slot unavailable and propagate to the caller.
"""
function try_snapshot!(snapshot::OutputSnapshot)
    graph = snapshot.graph
    graph.state === CapturedGraphReady && graph.snapshot_available || return false
    state = @atomic :acquire snapshot.state
    (state === SnapshotIdle || state === SnapshotReady) || return false
    @atomic :release snapshot.state = SnapshotEnqueuing
    context = graph.context
    try
        _with_output_snapshot_device(context) do
            _enqueue_output_snapshot!(context, snapshot.transfer, snapshot.destination, snapshot.source)
        end
    catch
        @atomic :release snapshot.state = SnapshotFailed
        rethrow()
    end
    @atomic :release snapshot.state = SnapshotPending
    return true
end

"""
    snapshot_ready(snapshot::OutputSnapshot) -> Bool

Poll for completion without waiting. A single polling task may call this away
from the graph owner. Once ready, the destination contains the submitted frame
and can be read until the next successful `try_snapshot!`. Keep the slot owned
by the consumer until that read is finished. A completion error leaves the slot
unavailable and propagates to the caller.
"""
function snapshot_ready(snapshot::OutputSnapshot)
    state = @atomic :acquire snapshot.state
    state === SnapshotReady && return true
    state === SnapshotPending || return false
    context = snapshot.graph.context
    ready = try
        _with_output_snapshot_device(context) do
            _output_snapshot_complete(snapshot.transfer)
        end
    catch
        @atomic :release snapshot.state = SnapshotFailed
        rethrow()
    end
    ready && (@atomic :release snapshot.state = SnapshotReady)
    return ready
end

"""Drain and release a snapshot after its graph owner and polling task have stopped using it."""
function Base.close(snapshot::OutputSnapshot)
    state = @atomic :acquire snapshot.state
    state === SnapshotClosed && return nothing
    @atomic :release snapshot.state = SnapshotFailed
    context = snapshot.graph.context
    _with_output_snapshot_device(context) do
        if state === SnapshotPending || state === SnapshotFailed
            _drain_output_snapshot!(context, snapshot.transfer)
        end
        lock(_live_output_snapshots_lock) do
            _unpin_output_snapshot_destination!(context, snapshot.destination)
            delete!(_live_output_snapshots, snapshot)
            @atomic :release snapshot.state = SnapshotClosed
        end
    end
    return nothing
end
