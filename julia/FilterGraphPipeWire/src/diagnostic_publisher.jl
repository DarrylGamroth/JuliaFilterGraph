# The command callback is the only producer. The publisher loop is the only
# consumer. Published and retired positions transfer ownership of whole slots.
mutable struct DiagnosticSlot{A,T}
    const payload::A
    const transfer::T
    const snapshot::RetainedMetadata
    generation::UInt64
    header::Union{Nothing,BufferHeader}
    valid::Bool
    drained::Bool
end

mutable struct DiagnosticTransport
    const loop::PipeWireAO.ThreadLoop
    context::Union{Nothing,PipeWireAO.Context}
    core::Union{Nothing,PipeWireAO.CoreConnection}
    filter::Union{Nothing,PipeWireAO.Filter}
    timer::Union{Nothing,PipeWireAO.TimerSource}
end

mutable struct DiagnosticPublisher{S,F,R,D}
    const name::String
    const port::Symbol
    const remote::Union{Nothing,String}
    const format::F
    const schema::String
    const channels::Union{Nothing,PipeWireAO.Pod}
    const metadata::Vector{PipeWireAO.MetadataRequirement}
    const slots::Vector{S}
    const ready::R
    const drain::D
    const interval_ns::UInt64
    const subscribed::Threads.Atomic{Bool}
    const failed::Threads.Atomic{Bool}
    const stopping::Threads.Atomic{Bool}
    const generation::Threads.Atomic{UInt64}
    const offered::Threads.Atomic{UInt64}
    const retired::Threads.Atomic{UInt64}
    const published::Threads.Atomic{UInt64}
    const overruns::Threads.Atomic{UInt64}
    const discarded::Threads.Atomic{UInt64}
    const errors::Threads.Atomic{UInt64}
    acquiring::Bool
    last_generation::UInt64
    last_capture_ns::UInt64
    transport::Union{Nothing,DiagnosticTransport}
    closed::Bool
end

const _DIAGNOSTIC_FACTS = (
    SPA.META_ACQUISITION_IDENTITY,
    SPA.META_EXPOSURE_TIMING,
    SPA.META_REFERENCE_TIMESTAMP,
    SPA.META_OPTICAL_CHOPPING,
    SPA.META_ELECTRICAL_TRIGGER,
)

function _diagnostic_metadata(metadata)
    result = PipeWireAO.MetadataRequirement[metadata...]
    for type in _DIAGNOSTIC_FACTS
        any(record -> record.type == type, result) ||
            push!(result, PipeWireAO.MetadataRequirement(type))
    end
    PipeWireAO.validate_metadata_requirements(result)
    return result
end

function _diagnostic_format(format, hz, base_rate, boundary_layout)
    hz === nothing && return _ndarray_format(format, base_rate; boundary_layout)
    isfinite(hz) && 0 < hz <= 1_000_000_000 ||
        throw(ArgumentError("diagnostic cadence must be finite and positive"))
    rate = hz isa Rational ? hz : rationalize(Int64, Float64(hz))
    numerator, denominator = _rate_terms(rate)
    return NdArrayFormat(_element_type(format.element_type), format.shape;
        layout=_boundary_layout(format, boundary_layout), rate=SPA.Fraction(numerator, denominator))
end

"""
Prepare a bounded publisher for a selected Graph output. A finite `hz` caps
capture cadence and publishes the latest ready sample. `hz=nothing` publishes
captured samples in order and counts overruns when all slots are occupied.

Preparation owns host buffers and optional transfer plans. `start!` opens the
independent PipeWire source. Stop the Graph callback before closing the publisher
so its owned transfers can drain safely.
"""
function DiagnosticPublisher(name::AbstractString, port::Symbol, format::AlgorithmFormat,
        hz::Union{Nothing,Real}; remote=nothing, base_rate=nothing, boundary_layout=nothing,
        metadata=(), capacity::Integer=2, channel_units=NamedTuple(), prepare_transfer=(_ -> nothing),
        ready=(_ -> true), drain=close)
    Base.ENDIAN_BOM == 0x04030201 || throw(ArgumentError("ndarray diagnostic output requires a little-endian host"))
    capacity > 0 || throw(ArgumentError("diagnostic capacity must be positive"))
    wire_format = _diagnostic_format(format, hz, base_rate, boundary_layout)
    payload_size(wire_format) <= typemax(Int32) ||
        throw(ArgumentError("diagnostic payload exceeds the SPA buffer-size range"))
    requirements = _diagnostic_metadata(metadata)
    channels = _source_channels((NdArrayFilterPort(String(port), PipeWireAO.DIRECTION_OUTPUT,
        wire_format; schema=format.schema),), channel_units)
    interval = hz === nothing ? UInt64(0) : ceil(UInt64, 1e9 / hz)
    remote_name = remote === nothing ? nothing : String(remote)
    function make_slot()
        payload = Array{format.element_type}(undef, format.shape)
        snapshot = RetainedMetadata()
        transfer = prepare_transfer(payload)
        return DiagnosticSlot(payload, transfer, snapshot, UInt64(0), nothing, false, false)
    end
    slots = [make_slot()]
    try
        for _ in 2:capacity
            push!(slots, make_slot())
        end
        counter() = Threads.Atomic{UInt64}(0)
        return DiagnosticPublisher(String(name), port, remote_name, wire_format,
            format.schema, channels, requirements, slots, ready, drain, interval,
            Threads.Atomic{Bool}(false), Threads.Atomic{Bool}(false), Threads.Atomic{Bool}(false),
            counter(), counter(), counter(), counter(), counter(), counter(), counter(),
            false, UInt64(0), UInt64(0), nothing, false)
    catch error
        errors = Exception[error]
        for slot in slots
            try
                _drain_diagnostic!(drain, slot.transfer)
            catch cleanup_error
                push!(errors, cleanup_error)
            end
        end
        length(errors) == 1 ? rethrow() : throw(CompositeException(errors))
    end
end

_drain_diagnostic!(drain, ::Nothing) = nothing
_drain_diagnostic!(drain, transfer) = drain(transfer)
_diagnostic_ready(ready, ::Nothing) = true
_diagnostic_ready(ready, transfer) = ready(transfer)

@inline function _diagnostic_slot(publisher, position::UInt64)
    index = Int(rem(position, UInt64(length(publisher.slots)))) + 1
    return @inbounds publisher.slots[index]
end

@inline function _acquire_diagnostic!(publisher::DiagnosticPublisher)
    (!publisher.subscribed[] || publisher.stopping[] || publisher.failed[] ||
        publisher.acquiring) && return nothing
    generation = publisher.generation[]
    if !iszero(publisher.interval_ns)
        now = time_ns()
        if publisher.last_generation == generation &&
                now - publisher.last_capture_ns < publisher.interval_ns
            return nothing
        end
    end
    offered = publisher.offered[]
    if offered - publisher.retired[] == length(publisher.slots)
        Threads.atomic_add!(publisher.overruns, UInt64(1))
        return nothing
    end
    slot = _diagnostic_slot(publisher, offered)
    publisher.acquiring = true
    slot.generation = generation
    return slot
end

@inline function _offer_diagnostic_slot!(publisher, slot, valid)
    slot.valid = valid
    if !iszero(publisher.interval_ns)
        publisher.last_generation = slot.generation
        publisher.last_capture_ns = time_ns()
    end
    publisher.offered[] += UInt64(1)
    publisher.acquiring = false
    return nothing
end

@inline function _cancel_diagnostic!(publisher::DiagnosticPublisher, slot::DiagnosticSlot; failed::Bool=false)
    publisher.acquiring = false
    if failed
        # A failed enqueue may still have touched this transfer. Close it only
        # after the command node has stopped.
        publisher.failed[] = true
        publisher.subscribed[] = false
        _reset_diagnostic!(publisher)
        Threads.atomic_add!(publisher.errors, UInt64(1))
    end
    return nothing
end

@inline function _complete_diagnostic!(publisher::DiagnosticPublisher, slot::DiagnosticSlot)
    sample = slot.snapshot.metadata
    slot.header = sample.present ? _buffer_header(sample.value) : nothing
    return _offer_diagnostic_slot!(publisher, slot, true)
end

@inline function _complete_diagnostic!(publisher::DiagnosticPublisher, slot::DiagnosticSlot,
        snapshot::RetainedMetadata)
    slot.header = snapshot.metadata.present ? _buffer_header(snapshot.metadata.value) : nothing
    slot.snapshot.metadata = snapshot.metadata
    slot.snapshot.present = snapshot.present
    slot.snapshot.augment = snapshot.augment
    return _complete_diagnostic_records!(publisher, slot, snapshot.present ? snapshot.records : nothing)
end

@inline function _complete_diagnostic!(publisher::DiagnosticPublisher, slot::DiagnosticSlot,
        header::Union{Nothing,BufferHeader}, records=nothing)
    slot.header = header
    slot.snapshot.metadata = FilterGraphAlgorithms._NO_SAMPLE_METADATA
    slot.snapshot.present = records !== nothing
    slot.snapshot.augment = false
    return _complete_diagnostic_records!(publisher, slot,
        records isa RetainedMetadata ? records.records : records)
end

function _complete_diagnostic_records!(publisher, slot, records)
    valid = true
    try
        records === nothing || PipeWireAO.capture_metadata!(slot.snapshot.records, records)
    catch
        # The transfer may already be in flight. Keep ownership with the
        # publisher until the transfer completes, even for unusable metadata.
        Threads.atomic_add!(publisher.errors, UInt64(1))
        valid = false
    end
    return _offer_diagnostic_slot!(publisher, slot, valid)
end

@inline function _reset_diagnostic!(publisher::DiagnosticPublisher)
    Threads.atomic_add!(publisher.generation, UInt64(1))
    return nothing
end

function _diagnostic_status(publisher::DiagnosticPublisher)
    return (; subscribed=publisher.subscribed[], offered=publisher.offered[], published=publisher.published[],
        overruns=publisher.overruns[], discarded=publisher.discarded[], errors=publisher.errors[],
        failed=publisher.failed[])
end

function _diagnostic_buffer_parameters(publisher)
    return (
        PipeWireAO.Pod(PipeWireAO.buffers_param(;
            buffers=SPA.Choice(SPA.CHOICE_RANGE, Int32[2, 2, 64]),
            blocks=1, size=payload_size(publisher.format),
            metadata_types=Int32(1 << SPA.META_HEADER))),
        PipeWireAO.Pod(PipeWireAO.header_metadata_param()),
        (PipeWireAO.Pod(PipeWireAO.metadata_param(requirement)) for requirement in publisher.metadata)...,
    )
end

function _diagnostic_link_state!(publisher, streaming)
    streaming = streaming && !publisher.stopping[] && !publisher.failed[]
    if publisher.subscribed[] != streaming
        publisher.subscribed[] = false
        _reset_diagnostic!(publisher)
        publisher.subscribed[] = streaming
    end
    return nothing
end

function _diagnostic_failed!(publisher, error)
    publisher.failed[] = true
    publisher.subscribed[] = false
    _reset_diagnostic!(publisher)
    Threads.atomic_add!(publisher.errors, UInt64(1))
    @warn "Diagnostic publisher failed" node=publisher.name port=publisher.port exception=error
    return nothing
end

_admitted_diagnostic(publisher, slot) =
    slot.valid && publisher.subscribed[] && slot.generation == publisher.generation[]

function _diagnostic_candidate!(publisher)
    (publisher.failed[] || publisher.stopping[]) && return nothing
    retired = publisher.retired[]
    offered = publisher.offered[]
    while retired != offered
        slot = _diagnostic_slot(publisher, retired)
        _diagnostic_ready(publisher.ready, slot.transfer) || return nothing
        if _admitted_diagnostic(publisher, slot)
            iszero(publisher.interval_ns) && return slot
            retired + UInt64(1) == offered && return slot
            next = _diagnostic_slot(publisher, retired + UInt64(1))
            _admitted_diagnostic(publisher, next) &&
                _diagnostic_ready(publisher.ready, next.transfer) || return slot
        end
        retired += UInt64(1)
        publisher.retired[] = retired
        Threads.atomic_add!(publisher.discarded, UInt64(1))
    end
    return nothing
end

function _diagnostic_buffer_header(publisher, slot)
    slot.header === nothing || return slot.header
    return BufferHeader(0, 0, _SPA_TIME_INVALID, 0, publisher.published[] + UInt64(1))
end

function _write_diagnostic_metadata!(publisher, buffer, slot)
    snapshot = slot.snapshot
    if snapshot.metadata.present
        _set_output_records!(buffer, snapshot.metadata.value, snapshot)
        # _set_output_records! also serves ordinary optional ports. Here the
        # selected sample must retain every fact the graph provided.
        header = _diagnostic_buffer_header(publisher, slot)
        records = PipeWireAO.metadata_records(buffer)
        transmitted = _buffer_metadata(header, records)
        _same_acquisition_facts(snapshot.metadata.value, transmitted.value) ||
            throw(InvalidStateException("diagnostic output cannot preserve all sample facts", :metadata))
    elseif snapshot.present
        _publish_metadata!(buffer, snapshot)
    else
        PipeWireAO.initialize_metadata!(buffer)
    end
    PipeWireAO.set_buffer_header!(buffer, _diagnostic_buffer_header(publisher, slot))
    PipeWireAO.metadata_records_valid(PipeWireAO.metadata_records(buffer), publisher.metadata) ||
        throw(InvalidStateException("diagnostic output lacks required metadata facts", :metadata))
    return nothing
end

function _write_diagnostic_payload!(data, source::Array{T}, format) where {T}
    memory = PipeWireAO.buffer_memory(data, payload_size(format))
    if format.layout == NdArray.COLUMN_MAJOR
        copyto!(reinterpret(T, memory), vec(source))
    else
        destination = RowMajorBorrowedArray{T,ndims(source),true}(
            Ptr{T}(pointer(memory)), size(source), length(source))
        GC.@preserve memory copyto!(destination, source)
    end
    PipeWireAO.set_chunk!(data; size=payload_size(format), stride=sizeof(T))
    return nothing
end

function _queue_diagnostic!(publisher, port, buffer, slot)
    published = false
    try
        try
            data = PipeWireAO.buffer_data(buffer)
            _write_diagnostic_metadata!(publisher, buffer, slot)
            _write_diagnostic_payload!(data, slot.payload, publisher.format)
            if !publisher.stopping[] && _admitted_diagnostic(publisher, slot)
                PipeWireAO.set_buffer_size!(buffer, element_count(publisher.format))
                published = true
            end
        catch error
            Threads.atomic_add!(publisher.errors, UInt64(1))
            @warn "Diagnostic sample could not be published" node=publisher.name port=publisher.port exception=error maxlog=1
        end
        if !published
            PipeWireAO.initialize_metadata!(buffer)
            PipeWireAO.set_buffer_header!(buffer, BufferHeader(SPA.META_HEADER_FLAG_GAP,
                0, _SPA_TIME_INVALID, 0, 0))
            PipeWireAO.set_chunk!(PipeWireAO.buffer_data(buffer); size=0, stride=0)
            PipeWireAO.set_buffer_size!(buffer, 0)
        end
    finally
        PipeWireAO.queue_buffer!(buffer, port)
    end
    return published
end

function _publish_diagnostic!(publisher, port, buffer)
    try
        slot = _diagnostic_candidate!(publisher)
        slot === nothing && return nothing
        PipeWireAO.dequeue_buffer!(buffer, port) || return nothing
        if _queue_diagnostic!(publisher, port, buffer, slot)
            Threads.atomic_add!(publisher.published, UInt64(1))
        else
            Threads.atomic_add!(publisher.discarded, UInt64(1))
        end
        publisher.retired[] += UInt64(1)
    catch error
        _diagnostic_failed!(publisher, error)
    end
    return nothing
end

function _trigger_diagnostic!(publisher, filter)
    (!publisher.subscribed[] || publisher.stopping[] || publisher.failed[]) && return nothing
    # A reliable native filter can retain a queued buffer across cycles.
    # Keep the recording link draining after retiring the final host slot.
    if !iszero(publisher.interval_ns) && publisher.offered[] == publisher.retired[]
        return nothing
    end
    try
        PipeWireAO.is_driving(filter) && PipeWireAO.trigger_process!(filter)
    catch error
        error isa PipeWireAO.PipeWireError && error.code in (-Base.Libc.EIO, -Base.Libc.EAGAIN) ||
            _diagnostic_failed!(publisher, error)
    end
    return nothing
end

function _diagnostic_poll_seconds(publisher)
    if !iszero(publisher.interval_ns)
        return clamp(publisher.interval_ns / 1e9, 0.0001, 0.005)
    end
    rate = publisher.format.rate
    return rate === nothing ? 0.001 : clamp(0.5 * rate.denom / rate.num, 0.0001, 0.005)
end

function PipeWireAO.start!(publisher::DiagnosticPublisher)
    publisher.stopping[] &&
        throw(InvalidStateException("the diagnostic publisher is stopping or closed", :closed))
    publisher.transport === nothing || return publisher
    loop = PipeWireAO.ThreadLoop("filtergraph-diagnostic")
    transport = DiagnosticTransport(loop, nothing, nothing, nothing, nothing)
    publisher.transport = transport
    try
        PipeWireAO.with_thread_loop_lock(loop) do _
            context = PipeWireAO.Context(loop)
            transport.context = context
            properties = publisher.remote === nothing ? nothing : ("remote.name" => publisher.remote,)
            core = PipeWireAO.CoreConnection(context; properties)
            transport.core = core
            parameters = _diagnostic_buffer_parameters(publisher)
            port = Ref{PipeWireAO.FilterPort}()
            buffer = PipeWireAO.FilterBuffer()
            function param_changed(filter, target, id, parameter)
                id == SPA.PARAM_FORMAT && parameter !== nothing && target === port[] || return nothing
                actual = NdArrayFormat(parameter; expected_rank=length(publisher.format.shape))
                if actual != publisher.format || PipeWireAO.ndarray_schema(parameter) != publisher.schema
                    _diagnostic_failed!(publisher, ArgumentError("negotiated diagnostic format differs from its declaration"))
                else
                    PipeWireAO.update_params!(filter, parameters; port=target)
                end
                return nothing
            end
            function state_changed(_, _, state, message)
                _diagnostic_link_state!(publisher, state == PipeWireAO.LibPipeWire.PW_FILTER_STATE_STREAMING)
                if state == PipeWireAO.LibPipeWire.PW_FILTER_STATE_ERROR
                    _diagnostic_failed!(publisher, InvalidStateException(
                        something(message, "diagnostic filter entered error state"), :filter))
                end
                return nothing
            end
            filter = PipeWireAO.Filter(core, publisher.name;
                properties=("node.name" => publisher.name, "media.name" => String(publisher.port),
                    "media.type" => "Application", "media.class" => "Data/Source",
                    "node.want-driver" => "true", "priority.driver" => "100",
                    "node.reliable" => string(iszero(publisher.interval_ns))),
                on_param_changed=param_changed, on_state_changed=state_changed,
                on_process=(_, _) -> _publish_diagnostic!(publisher, port[], buffer))
            transport.filter = filter
            port[] = PipeWireAO.add_port!(filter, :output; flags=PipeWireAO.FILTER_PORT_MAP_BUFFERS,
                properties=("port.name" => String(publisher.port),),
                params=(PipeWireAO.ndarray_format(publisher.format; schema=publisher.schema), parameters...))
            precompile(_publish_diagnostic!, (typeof(publisher), typeof(port[]), typeof(buffer)))
            channels = publisher.channels
            params = if channels === nothing
                ()
            else
                (PipeWireAO.Pod(PipeWireAO.prop_info_param(_source_channel_info(channels))),
                    PipeWireAO.Pod(PipeWireAO.props_param(SPA.Props(_CHANNELS_PROPERTY => channels))))
            end
            PipeWireAO.connect!(filter; flags=PipeWireAO.FILTER_ASYNC | PipeWireAO.FILTER_DRIVER, params)
            poll = _diagnostic_poll_seconds(publisher)
            transport.timer = PipeWireAO.TimerSource(loop, (_, _) -> _trigger_diagnostic!(publisher, filter);
                delay=poll, interval=poll)
            nothing
        end
        PipeWireAO.start!(loop)
    catch error
        try
            _close_diagnostic_transport!(transport)
            publisher.transport = nothing
        catch cleanup_error
            publisher.stopping[] = true
            throw(CompositeException([error, cleanup_error]))
        end
        rethrow()
    end
    return publisher
end

function _close_diagnostic_transport!(transport)
    loop = transport.loop
    # A failing stop has not proved the callbacks quiescent. Keep the native
    # handles and the transferred storage rooted for a later shutdown attempt.
    PipeWireAO.isrunning(loop) && PipeWireAO.stop!(loop)
    PipeWireAO.with_thread_loop_lock(loop) do _
        for field in (:timer, :filter, :core, :context)
            resource = getfield(transport, field)
            resource === nothing && continue
            close(resource)
            setfield!(transport, field, nothing)
        end
    end
    close(loop)
    return nothing
end

function Base.close(publisher::DiagnosticPublisher)
    publisher.closed && return nothing
    publisher.stopping[] = true
    publisher.subscribed[] = false
    _reset_diagnostic!(publisher)
    if publisher.transport !== nothing
        _close_diagnostic_transport!(publisher.transport)
        publisher.transport = nothing
    end
    offered = publisher.offered[]
    Threads.atomic_add!(publisher.discarded, offered - publisher.retired[])
    publisher.retired[] = offered
    errors = Exception[]
    for slot in publisher.slots
        slot.drained && continue
        try
            _drain_diagnostic!(publisher.drain, slot.transfer)
            slot.drained = true
        catch error
            push!(errors, error)
        end
    end
    isempty(errors) || throw(CompositeException(errors))
    publisher.closed = true
    status = _diagnostic_status(publisher)
    @info "Diagnostic publication totals" node=publisher.name port=publisher.port offered=Int128(status.offered) published=Int128(status.published) overruns=Int128(status.overruns) discarded=Int128(status.discarded) errors=Int128(status.errors)
    return nothing
end
