# Build both readbacks on the control thread. The process thread only uploads
# the prepared Bool values and publishes the already allocated active snapshot.
mutable struct CapturedPropertySnapshot{N}
    const closed::NTuple{N,Bool}
    const requested::NTuple{N,Int64}
    const active::NTuple{N,Int64}
end

mutable struct CapturedLoopControl{N}
    const names::NTuple{N,String}
    @atomic snapshot::CapturedPropertySnapshot{N}
    @atomic pending::Union{Nothing,CapturedPropertySnapshot{N}}
end

_captured_loop_control(::Tuple{}) = nothing
function _captured_loop_control(properties::Tuple)
    values = map(last, properties)
    generations = map(_ -> Int64(0), values)
    snapshot = CapturedPropertySnapshot(values, generations, generations)
    return CapturedLoopControl(map(first, properties), snapshot, nothing)
end

_has_property_handoff(owner) = false
_has_property_handoff(::PreparedGraphOwner) = true
_has_property_handoff(slot::PreparedCapturedGraphSlot) = slot.controls !== nothing

function _graph_property_info(slot::PreparedCapturedGraphSlot)
    result = PipeWireAO.SPA.PropInfo[]
    controls = slot.controls
    controls === nothing && return result
    snapshot = @atomic :acquire controls.snapshot
    for (i, name) in pairs(controls.names)
        node, _ = _qualified_property(name)
        push!(result, PipeWireAO.SPA.PropInfo(name, PipeWireAO.Pod(snapshot.closed[i]);
            description="Enable closed-loop correction", display_name="closed",
            group="$node/Controls", params=true))
        for (suffix, description) in (("requested-generation", "Latest accepted Property generation"),
                                      ("active-generation", "Property generation used by processing"))
            push!(result, PipeWireAO.SPA.PropInfo("$node:$suffix", PipeWireAO.Pod(Int64(0));
                description, display_name=suffix, group="$node/Status",
                flags=PipeWireAO.SPA.PROPERTY_READONLY, params=true))
        end
    end
    return result
end

function _captured_props(controls, snapshot)
    props = PipeWireAO.SPA.Props()
    for (i, name) in pairs(controls.names)
        node, _ = _qualified_property(name)
        push!(props.values, name => PipeWireAO.Pod(snapshot.closed[i]),
              "$node:requested-generation" => PipeWireAO.Pod(snapshot.requested[i]),
              "$node:active-generation" => PipeWireAO.Pod(snapshot.active[i]))
    end
    return props
end

function _graph_properties(slot::PreparedCapturedGraphSlot)
    controls = slot.controls
    controls === nothing && return PipeWireAO.SPA.Props()
    return _captured_props(controls, @atomic(:acquire, controls.snapshot))
end

function _stage_property_transaction!(slot::PreparedCapturedGraphSlot, props::PipeWireAO.SPA.Props,
                                      ::UInt64, observer)
    controls = slot.controls
    controls === nothing && throw(ArgumentError("captured Graph has no writable scalar Properties"))
    isempty(props.values) && throw(ArgumentError("Property transaction must not be empty"))
    observed, requested = lock(slot.control_lock) do
        (@atomic :acquire controls.pending) === nothing || throw(FilterGraphAlgorithms.PropertyUpdateBusy())
        current = @atomic :acquire controls.snapshot
        closed, generations = current.closed, current.requested
        for (name, pod) in props.values
            i = findfirst(==(name), controls.names)
            i === nothing && throw(ArgumentError("unsupported captured Graph Property '$name'"))
            generations[i] == current.requested[i] || throw(ArgumentError("duplicate Property '$name'"))
            generations[i] == typemax(Int64) && throw(FilterGraphAlgorithms.PropertyGenerationExhausted())
            closed = Base.setindex(closed, _property_value(pod, Bool), i)
            generations = Base.setindex(generations, generations[i] + 1, i)
        end
        desired = CapturedPropertySnapshot(closed, generations, current.active)
        events = observer === nothing ? (nothing, nothing) :
            (_captured_props(controls, current), _captured_props(controls, desired))
        active = map(generations, current.requested, current.active) do generation, previous, effective
            generation == previous ? effective : generation
        end
        requested_snapshot = CapturedPropertySnapshot(current.closed, generations, current.active)
        pending_snapshot = CapturedPropertySnapshot(closed, generations, active)
        @atomic :release controls.snapshot = requested_snapshot
        @atomic :release controls.pending = pending_snapshot
        events
    end
    _notify_property_observer!(observer, Val(:observed), observed)
    _notify_property_observer!(observer, Val(:requested), requested)
    return nothing
end

@inline _adopt_frame_properties!(owner, control) = _adopt_pending_properties!(control)
@inline _adopt_pending_properties!(slot::PreparedCapturedGraphSlot) =
    _adopt_frame_properties!(_active_captured_owner(slot), slot)

@inline function _adopt_frame_properties!(owner, slot::PreparedCapturedGraphSlot)
    controls = slot.controls
    controls === nothing && return false
    candidate = @atomic :acquire controls.pending
    candidate === nothing && return false
    # A callback can already own the preceding graph when a replacement is
    # published. A request staged after that swap belongs to the new owner.
    # Staging and swapping share a lock, and a pending request prevents a swap.
    owner === _active_captured_owner(slot) || return false
    try
        FilterGraphs._set_captured_loop_values!(owner.graph, candidate.closed)
        @atomic :release controls.snapshot = candidate
    finally
        # Failed transfers fault the graph. Active values and generations
        # still describe the last successful transaction when reset restores it.
        @atomic :release controls.pending = nothing
    end
    return true
end

function _check_replacement_loop_properties(slot::PreparedCapturedGraphSlot, graph)
    properties = FilterGraphs.captured_loop_properties(graph)
    controls = slot.controls
    if controls === nothing
        isempty(properties) && return nothing
    else
        (@atomic :acquire controls.pending) === nothing || throw(FilterGraphAlgorithms.PropertyUpdateBusy())
        snapshot = @atomic :acquire controls.snapshot
        map(first, properties) == controls.names && map(last, properties) == snapshot.closed && return nothing
    end
    throw(ArgumentError("replacement must preserve the active loop Properties and Open/Close values"))
end

# Warm the control transfer before exposing the node, using its configured
# value. The captured graph does not process a frame during this transfer.
function _warm_property_preparation!(slot::PreparedCapturedGraphSlot)
    controls = slot.controls
    controls === nothing && return nothing
    graph = _active_captured_owner(slot).graph
    closed = (@atomic :acquire controls.snapshot).closed
    FilterGraphs._set_captured_loop_values!(graph, closed, true)
    return nothing
end
