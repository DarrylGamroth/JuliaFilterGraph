import FilterGraphAlgorithms: SampleAcquisitionIdentity, SampleMetadata, sample_acquisition_identity

mutable struct ScheduledInputWindow{N,B,M}
    identity::SampleAcquisitionIdentity
    expected::NTuple{N,SampleAcquisitionIdentity}
    close_ns::UInt64
    deadline_ns::UInt64
    inputs::B
    metadata::M
end

function ScheduledInputWindow(formats::NamedTuple)
    empty = FilterGraphAlgorithms._EMPTY_SAMPLE_ACQUISITION_IDENTITY
    return ScheduledInputWindow(empty, map(_ -> empty, values(formats)), UInt64(0), UInt64(0),
        _external_buffers(formats), _external_output_metadata(formats))
end

"""
    PreparedScheduledInputs

A serialized Graph owner for exposures registered by a trusted shutter
schedule. Call [`schedule!`](@ref), [`accept!`](@ref), and [`poll!`](@ref)
from one writer. Use the underlying Graph through this owner while it is in use.
"""
mutable struct PreparedScheduledInputs{G,W,V,P}
    graph::G
    windows::Vector{W}
    validity_route::V
    prediction::P
    head::Int
    pending::Int
    last_schedule::Union{Nothing,SampleAcquisitionIdentity}
    last_now_ns::UInt64
    discontinuity_pending::Bool
end

_is_scheduled_lqg(::PreparedNode) = false
_is_scheduled_lqg(::PreparedNode{FilterGraphAlgorithms.ModalLqgF32}) = true
_uses_scheduled_node(route, ::Val) = false
_uses_scheduled_node(::NodeOutput{I}, ::Val{I}) where {I} = true

function _scheduled_controller(graph, ::NodeOutput{I,1}) where {I}
    node = graph.nodes[I]
    _is_scheduled_lqg(node) && count(_is_scheduled_lqg, graph.nodes) == 1 || return nothing
    any(routes -> any(route -> _uses_scheduled_node(route, Val(I)), routes), graph.input_routes) &&
        return nothing
    validity = findfirst(f -> f.schema == FilterGraphAlgorithms.MODAL_MEASUREMENT_VALID_V1, node.input_formats)
    return (; index=I, validity, validity_route=graph.input_routes[I][validity])
end

_scheduled_controller(graph, route) = nothing

_scheduled_prediction(graph, controller, ::Val{:hold_last}) = nothing

function _scheduled_prediction(graph, controller, ::Val{:predict_only})
    controller === nothing && throw(ArgumentError(
        "predict-only deadlines require a single terminal ModalLqgF32 command as the only Graph output"))
    index = controller.index
    node = graph.nodes[index]
    inputs = _external_buffers(NamedTuple{node.input_names}(node.input_formats))
    fill!(inputs[controller.validity], false)
    # Rebind only this node to synthetic complete inputs for the invalid path.
    routes = ntuple(i -> ExternalInput{i}(), length(inputs))
    segment = merge(_controller_segment(graph, index:index), (; routes=(routes,)))
    return (; inputs, segment, index)
end

_scheduled_prediction(graph, controller, ::Val) =
    throw(ArgumentError("deadline_policy must be :hold_last or :predict_only"))

"""
    prepare_scheduled_inputs(graph; buffer_depth=1, deadline_policy=:hold_last)

Prepare bounded storage for registered exposures with every external Graph data
Port required. The Graph must have at least one input and use terminal
Algorithms. Each depth slot owns the configured payload and metadata storage
for every Port. All times passed to this owner are nondecreasing integer
nanoseconds from one host monotonic clock.

`:hold_last` retires each expired exposure while retaining the Graph state,
command buffer and publication metadata. `:predict_only` runs the calibrated
prediction step of a single terminal `ModalLqgF32` node with its validity input
false. Its command must be the only Graph output. The Graph may include a
measurement front end. A deadline prediction skips every other node and works
even when all sensor inputs are missing.
"""
function prepare_scheduled_inputs(graph::PreparedGraph;
        buffer_depth::Integer=1, deadline_policy::Symbol=:hold_last)
    formats = graph.input_formats
    isempty(formats) && throw(ArgumentError("scheduled inputs require at least one Graph input Port"))
    _has_conditional_node_output(graph.nodes) && throw(
        ArgumentError("scheduled inputs require terminal Algorithm outputs"),
    )
    depth = _prepared_input_buffer_depth(buffer_depth, formats,
        sizeof(SampleMetadata) + sizeof(SampleAcquisitionIdentity), "scheduled input")
    controller = length(graph.output_routes) == 1 ? _scheduled_controller(graph, only(graph.output_routes)) : nothing
    validity_route = controller === nothing ? nothing : controller.validity_route
    prediction = _scheduled_prediction(graph, controller, Val(deadline_policy))
    first_window = ScheduledInputWindow(formats)
    windows = Vector{typeof(first_window)}(undef, depth)
    windows[1] = first_window
    for slot in 2:depth
        windows[slot] = ScheduledInputWindow(formats)
    end
    return PreparedScheduledInputs(graph, windows, validity_route, prediction, 1, 0, nothing, UInt64(0), false)
end

@inline function _scheduled_nanoseconds(value::Integer)
    0 <= value <= typemax(UInt64) || throw(ArgumentError("nanoseconds must fit UInt64"))
    return UInt64(value)
end

@inline function _scheduled_now!(owner, now_ns)
    now = _scheduled_nanoseconds(now_ns)
    now >= owner.last_now_ns || throw(ArgumentError("scheduled input clock moved backward"))
    owner.last_now_ns = now
    return now
end

@inline function _scheduled_slot(owner, offset)
    slot = owner.head + offset
    depth = length(owner.windows)
    return slot > depth ? slot - depth : slot
end

"""
    schedule!(owner, logical, expected, close_ns, deadline_ns, now_ns)

Register `logical::SampleAcquisitionIdentity` before delivering any inputs for
that exposure. `expected` supplies one physical `SampleAcquisitionIdentity` per
required Port, using the Graph's external Port names. Different Ports may use
different camera domains, generations and physical sequences. The host supplies
absolute shutter-close and exclusive-deadline times on the same clock as `now_ns`.

Returns `:scheduled`, `:full`, `:stale`, `:domain_mismatch`, or `:expired`.
Full current-generation schedules leave all pending exposures in place and
can be retried. The first accepted schedule pins the logical domain. Registering
a newer generation cancels the old generation's windows and resets the Graph.
Logical sequences can restart in the new generation.
"""
function schedule!(owner::PreparedScheduledInputs, logical::SampleAcquisitionIdentity,
        expected::NamedTuple, close_ns::Integer, deadline_ns::Integer, now_ns::Integer)
    ordered = FilterGraphAlgorithms._order_port_values("scheduled input identity",
        Val(keys(owner.graph.input_formats)), expected)
    all(id -> id isa SampleAcquisitionIdentity, ordered) ||
        throw(ArgumentError("each scheduled input requires a SampleAcquisitionIdentity"))
    close = _scheduled_nanoseconds(close_ns)
    deadline = _scheduled_nanoseconds(deadline_ns)
    close < deadline || throw(ArgumentError("shutter close must precede the deadline"))
    now = _scheduled_now!(owner, now_ns)
    now < deadline || return :expired

    last = owner.last_schedule
    if last !== nothing
        logical.domain == last.domain || return :domain_mismatch
        logical.generation < last.generation && return :stale
        if logical.generation == last.generation
            logical.sequence > last.sequence || return :stale
        else
            reset!(owner)
        end
    end
    owner.pending < length(owner.windows) || return :full

    window = owner.windows[_scheduled_slot(owner, owner.pending)]
    window.identity = logical
    window.expected = values(ordered)
    window.close_ns = close
    window.deadline_ns = deadline
    _clear_metadata!(values(window.metadata))
    owner.pending += 1
    owner.last_schedule = logical
    return :scheduled
end

@inline function _scheduled_arrival_window(owner, logical, now)
    last = owner.last_schedule
    if last === nothing || logical.domain != last.domain || logical.generation > last.generation
        return :unplanned
    end
    logical.generation < last.generation && return :late
    for offset in 0:(owner.pending - 1)
        window = owner.windows[_scheduled_slot(owner, offset)]
        window.identity.sequence > logical.sequence && break
        if window.identity.sequence == logical.sequence
            return now < window.deadline_ns ? window : :late
        end
    end
    return logical.sequence > last.sequence ? :unplanned : :late
end

"""
    accept!(owner, port, logical, input, metadata, now_ns)

Copy a complete input only when its registered logical exposure is pending,
its physical acquisition identity matches the one registered for `port`, and
the monotonic arrival time is strictly before the deadline. The owner keeps
the original physical metadata for Graph execution. `accept!` never runs the
Graph or changes its generation. Returns `:accepted`, `:late`, `:duplicate`,
`:wrong_identity`, `:corrupted`, or `:unplanned`.
"""
@inline function accept!(owner::PreparedScheduledInputs, port::Symbol, logical::SampleAcquisitionIdentity,
        input::AbstractArray, metadata::SampleMetadata, now_ns::Integer)
    # Resolve the runtime name to a constant tuple index for mixed element types.
    return _accept_scheduled_named!(owner, port, logical, input, metadata, now_ns,
        keys(owner.graph.input_formats), Val(1))
end

@inline function _accept_scheduled_named!(owner, port, logical, input, metadata, now_ns,
        ::Tuple{}, ::Val)
    throw(ArgumentError("unknown scheduled Graph input Port '$port'"))
end

@inline function _accept_scheduled_named!(owner, port, logical, input, metadata, now_ns,
        names::Tuple, ::Val{Index}) where {Index}
    if port !== first(names)
        return _accept_scheduled_named!(owner, port, logical, input, metadata, now_ns,
            Base.tail(names), Val(Index + 1))
    end
    now = _scheduled_now!(owner, now_ns)
    window = _scheduled_arrival_window(owner, logical, now)
    window isa Symbol && return window

    sample_acquisition_identity(metadata) == window.expected[Index] || return :wrong_identity
    slot = getfield(window.metadata, Index)
    slot.present && return :duplicate
    metadata.corrupted && return :corrupted
    format = getfield(owner.graph.input_formats, Index)
    FilterGraphAlgorithms._validate_declared_array(format, input, ("Graph input", port))
    copyto!(getfield(window.inputs, Index), input)
    _store_metadata!(slot, metadata)
    return :accepted
end

"""
    next_poll_ns(owner::PreparedScheduledInputs)

Return the oldest pending exposure's shutter-close time if its inputs are
complete, or its deadline if it still lacks inputs. Returns `nothing` for an
empty queue. Times use the owner's monotonic clock and can already be due.
Recheck after arrivals because completing the inputs can move the wake earlier.
"""
function next_poll_ns(owner::PreparedScheduledInputs)
    iszero(owner.pending) && return nothing
    window = owner.windows[owner.head]
    return all(slot -> slot.present, values(window.metadata)) ? window.close_ns : window.deadline_ns
end

"""
    reset!(owner::PreparedScheduledInputs)

Cancel pending exposures and reset the Graph. Keep the logical domain,
generation, last accepted sequence, and monotonic clock fence. The last command
and its publication metadata stay available to the host. Mark the next newly
published output discontinuous. Serialize this call with schedule, arrival and
poll handling.
"""
function reset!(owner::PreparedScheduledInputs)
    reset!(owner.graph)
    owner.head = 1
    owner.pending = 0
    owner.discontinuity_pending = true
    return owner
end

@inline function _retire_scheduled_exposure!(owner)
    owner.head = _scheduled_slot(owner, 1)
    owner.pending -= 1
    return nothing
end

@inline function _scheduled_output_metadata!(graph, availability, identity, discontinuity_pending)
    for (slot, present) in zip(values(graph.published_metadata), values(availability))
        present || continue
        metadata = if slot.present
            SampleMetadata(slot.value; acquisition_identity=identity, terminal=true,
                discontinuity=(slot.value.discontinuity || discontinuity_pending))
        else
            SampleMetadata(identity.sequence; acquisition_identity=identity, terminal=true,
                discontinuity=discontinuity_pending)
        end
        _store_metadata!(slot, metadata)
    end
    return nothing
end

@inline function _scheduled_decision(
        ::GraphResultTypes{Availability,Failure}, window, decision_ns, outcome,
        missing_ports::MissingPorts, availability, failure) where {Availability,Failure,MissingPorts}
    # A Graph can reject with any of its Algorithms' declared failure types.
    # Keep those alternatives in one field so callers can service every decision
    # with the same representation.
    Decision = NamedTuple{
        (:identity, :close_ns, :deadline_ns, :decision_ns, :outcome,
            :missing_ports, :availability, :failure),
        Tuple{SampleAcquisitionIdentity,UInt64,UInt64,UInt64,Symbol,
            MissingPorts,Availability,Union{Nothing,Failure}},
    }
    return Decision((window.identity, window.close_ns, window.deadline_ns, decision_ns,
        outcome, missing_ports, availability, failure))
end

@inline _scheduled_input_metadata(window) =
    NamedTuple{keys(window.metadata)}(_admitted_metadata_values(values(window.metadata)))

@inline function _process_scheduled_prediction!(outputs, graph, identity, prediction, input_metadata)
    sample = SampleMetadata(identity.sequence; terminal=true, acquisition_identity=identity)
    metadata = map(_ -> sample, prediction.inputs)
    return _process_graph_candidate!(outputs, graph, prediction.inputs, metadata, graph.result_types,
        prediction.segment, graph.node_outputs, prediction.index, input_metadata)
end

@inline _scheduled_measurement_outcome(::Nothing, inputs, outputs) = :measurement

@inline function _scheduled_measurement_outcome(validity_route, inputs, outputs)
    valid = _route_value(validity_route, values(inputs), outputs)
    return only(valid) ? :measurement : :predict_only
end

"""
    poll!(outputs, owner, now_ns)

Decide at most one exposure in logical schedule order. Returns `nothing` if
the queue is empty, the oldest shutter has yet to close, or its inputs are
still incomplete and time remains. A complete input set can run only from
shutter close up to the exclusive deadline. At the deadline, including when
polled late with a complete set, perform the selected expiry action.

Each decision returns `identity`, `close_ns`, `deadline_ns`, `decision_ns`,
`outcome`, `missing_ports`, `availability`, and `failure`. `outcome` is
`:measurement`, `:hold_last`, `:predict_only`, or
`:rejected` for a declared Graph failure. `missing_ports` and `availability`
are Boolean NamedTuples. Publish only available outputs; their metadata is
tagged with the scheduled logical identity. A complete set that runs a
qualified LQG Graph with validity false is also `:predict_only`. Its decision
time precedes the deadline. Invalid output buffers leave the exposure pending.
A Graph execution attempt consumes the exposure, including when the Graph
rejects its inputs.
"""
@inline function poll!(outputs::NamedTuple, owner::PreparedScheduledInputs, now_ns::Integer)
    now = _scheduled_now!(owner, now_ns)
    iszero(owner.pending) && return nothing
    window = owner.windows[owner.head]
    now < window.close_ns && return nothing
    missing_ports = map(slot -> !slot.present, window.metadata)
    expired = now >= window.deadline_ns
    !expired && any(values(missing_ports)) && return nothing

    identity = window.identity
    graph = owner.graph
    if expired && owner.prediction === nothing
        _retire_scheduled_exposure!(owner)
        return _scheduled_decision(graph.result_types, window, now, :hold_last, missing_ports,
            _unavailable_result(graph).availability, nothing)
    end

    outputs = _validate_external_arrays(:output, graph.output_formats, outputs)
    _validate_external_output_aliases!(keys(graph.output_formats), values(outputs))
    # Even an unexpected Graph exception can happen after earlier Nodes have
    # committed. Retire before execution so a retry cannot step this exposure.
    _retire_scheduled_exposure!(owner)
    metadata = _scheduled_input_metadata(window)
    result = expired ? _process_scheduled_prediction!(outputs, graph, identity, owner.prediction, metadata) :
        _process_candidate_admitted!(outputs, graph, window.inputs, metadata)
    if !(result isa NamedTuple)
        return _scheduled_decision(graph.result_types, window, now, :rejected, missing_ports,
            _unavailable_result(graph).availability, result)
    end
    result.terminal || error("a scheduled Graph produced deferred outputs")
    availability = result.availability
    _scheduled_output_metadata!(graph, availability, identity, owner.discontinuity_pending)
    any(values(availability)) && (owner.discontinuity_pending = false)
    outcome = expired ? :predict_only :
        _scheduled_measurement_outcome(owner.validity_route, window.inputs, graph.node_outputs)
    return _scheduled_decision(graph.result_types, window, now, outcome, missing_ports,
        availability, nothing)
end

output_metadata(owner::PreparedScheduledInputs) = output_metadata(owner.graph)
