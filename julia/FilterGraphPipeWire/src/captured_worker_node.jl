struct CapturedCompletionSignal
    fd::Cint
end

function (signal::CapturedCompletionSignal)()
    # Retry an interrupted write. The native loop drains the previous wakeup
    # before admitting a new frame, so this nonblocking counter cannot fill.
    while (@ccall eventfd_write(signal.fd::Cint, UInt64(1)::UInt64)::Cint) < 0
        Base.Libc.errno() == Base.Libc.EINTR || break
    end
    return nothing
end

mutable struct CapturedWorkerOwner{W,IB,OB,PI,PO,MS}
    worker::W
    input_bindings::IB
    output_bindings::OB
    input_records::PI
    output_records::PO
    output_metadata_source_inputs::MS
    const require_reset_on_rejection::Bool
    fd::Cint
    @atomic active::Bool
    pending::Bool
    rejected::Bool
end

_metadata_sources(owner::CapturedWorkerOwner) = owner.output_metadata_source_inputs

function _prepare_owner(owner::CapturedWorkerOwner)
    @atomic :release owner.active = true
    return nothing
end

function _deactivate_owner(owner::CapturedWorkerOwner)
    @atomic :release owner.active = false
    return nothing
end

function _reset_owner!(owner::CapturedWorkerOwner)
    owner.pending && throw(FilterGraphs.CapturedGraphBusy())
    reset!(owner.worker)
    _clear_metadata_snapshots!(owner.input_records)
    _clear_metadata_snapshots!(owner.output_records)
    owner.rejected = false
    return nothing
end

function _submit_worker_frame!(owner, filter, inputs, outputs)
    length(inputs) == length(owner.input_bindings) &&
        length(outputs) == length(owner.output_bindings) ||
        throw(DimensionMismatch("PipeWire callback buffer count differs from the declared Ports"))
    !owner.pending || throw(FilterGraphs.CapturedGraphBusy())
    (@atomic :acquire owner.active) && !owner.rejected || return nothing
    _all_inputs_available(values(owner.input_bindings), inputs, 1) || return nothing
    input_arrays = _borrow_buffers(owner.input_bindings, inputs)
    metadata = _input_metadata(owner.input_bindings, inputs)
    _check_input_facts!(values(owner.input_records), values(metadata))
    _retain_input_metadata!(values(owner.input_records), inputs, values(metadata), 1)

    reserve = function ()
        result = @ccall PipeWireAO.LibPipeWire.libpipewire_ao.pw_ndarray_filter_defer(
            filter.handle::Ptr{Cvoid},
        )::Cint
        PipeWireAO._check_result(:pw_ndarray_filter_defer, result)
        return nothing
    end
    # The worker can start as soon as staging and the native reservation
    # succeed. The data loop serializes this callback with completion.
    FilterGraphs._submit_captured_admitted!(reserve, _copy_captured_staging!,
        owner.worker, input_arrays, metadata) || throw(FilterGraphs.CapturedGraphBusy())
    owner.pending = true
    return nothing
end

function _complete_worker_frame!(owner, filter, outputs)
    owner.pending || throw(InvalidStateException("unexpected worker completion", :idle))
    worker = owner.worker
    graph = worker.graph
    records = values(owner.output_records)
    names = keys(owner.output_bindings)
    try
        if length(outputs) != length(names) || !(@atomic :acquire owner.active)
            expire_captured!(worker)
        end
        decide = function (_)
            # Copy metadata and payload while the fresh loans are unavailable.
            # Only the final lease check can allow the controller to advance.
            arrays = _borrow_buffers(owner.output_bindings, outputs)
            FilterGraphs._validate_external_output_aliases!(names, values(arrays))
            _preflight_output_slots!(records, map(_ -> 0, records), nothing, outputs, 1)
            metadata = FilterGraphs._captured_output_metadata_admitted(graph, worker.metadata)
            _cache_output_metadata!(records, values(owner.input_records),
                owner.output_metadata_source_inputs, values(NamedTuple{names}(metadata)))
            _reserve_captured_output_metadata!(records, outputs, 1)
            for (record, output) in zip(records, outputs)
                PipeWireAO.metadata_records_valid(PipeWireAO.metadata_records(output),
                    record.requirements) || throw(InvalidStateException(
                    "output lacks required metadata facts", :metadata))
            end
            _copy_captured_staging!(values(arrays), values(graph.host_outputs))
            (@atomic :acquire owner.active) || return false
            return (@ccall PipeWireAO.LibPipeWire.libpipewire_ao.pw_ndarray_filter_can_publish(
                filter.handle::Ptr{Cvoid},
            )::Cint) == 1
        end
        result = FilterGraphs._take_captured_admitted!(decide, worker)
        if result isa NamedTuple
            available = values(NamedTuple{names}(result))
            _finalize_output_times!(available, records, outputs, 1)
            _publish_captured_outputs!(available, outputs, 1)
        elseif result isa Enum
            owner.rejected = owner.require_reset_on_rejection &&
                !_recoverable_pupil_flux_rejection(graph, result)
        elseif result === nothing
            throw(InvalidStateException("worker completion arrived before readiness", :busy))
        end
    finally
        owner.pending = false
    end
    return nothing
end

function (callback::GraphProcessCallback{<:CapturedWorkerOwner})(
        filter::NdArrayFilter, inputs::NdArrayFilterBuffers{false},
        outputs::NdArrayFilterBuffers{true})
    owner = callback.owner
    if !isempty(outputs)
        _set_outputs_unavailable!(values(owner.output_bindings), outputs, 1)
    end
    if isempty(inputs)
        _complete_worker_frame!(owner, filter, outputs)
    else
        _submit_worker_frame!(owner, filter, inputs, outputs)
    end
    return nothing
end

function _warm_worker_node!(owner)
    worker = owner.worker
    inputs = _warm_buffers(owner.input_bindings)
    metadata = map(_ -> FilterGraphAlgorithms._NO_SAMPLE_METADATA, inputs)
    GC.@preserve inputs begin
        arrays = _borrow_warm_buffers(owner.input_bindings, inputs, Val(false))
        FilterGraphs._submit_captured_admitted!(Returns(nothing), _copy_captured_staging!,
            worker, arrays, metadata) || throw(FilterGraphs.CapturedGraphBusy())
    end
    while FilterGraphs._take_captured_admitted!(Returns(false), worker) === nothing
        yield()
    end
    reset!(worker)
    return nothing
end

"""
    PipeWireNode(worker::FilterGraphs.CapturedWorker; completion_timeout_ns,
        publication_margin_ns, name, remote=nothing, rate=nothing, connect=true,
        run_control=false, require_reset_on_rejection=false, published_outputs, ...)

Connect a captured CUDA worker to the stock ndarray Node's capacity-one
completion path. Use a Linux PipeWireAO build with ndarray completion support
and an interactive Julia thread for the owning control loop (for example,
`julia --threads=2,1`). Prepare the worker with no `on_ready` callback. The
Node takes exclusive ownership of the worker and stops it on `close`.

The data loop retains input data and metadata before returning PipeWire's
loans. The worker signals completion without entering the data loop. The
data loop publishes all captured host readback Ports together and accepts
their controller state only while the native lease has the specified margin.
Expired, cancelled and rejected frames leave the previous accepted state
intact. A stopped Node can still drain a cancelled result before close. With `require_reset_on_rejection=true`, a declared rejection holds
further admission until reset. Recoverable low pupil flux skips one sample.
"""
function PipeWireNode(worker::FilterGraphs.CapturedWorker;
        completion_timeout_ns::Integer,
        publication_margin_ns::Integer,
        name::AbstractString="julia.filter-graph-island",
        remote::Union{Nothing,AbstractString}=nothing,
        rate=nothing,
        connect::Bool=true,
        run_control::Bool=false,
        require_reset_on_rejection::Bool=false,
        published_outputs=keys(worker.graph.host_outputs),
        channel_units=NamedTuple(),
        input_metadata::NamedTuple=NamedTuple(),
        output_metadata::NamedTuple=NamedTuple(),
        reference_clock::PipeWireAO.MetadataClock=PipeWireAO.METADATA_CLOCK_REALTIME)
    Sys.islinux() || throw(ArgumentError("captured worker PipeWire Nodes require Linux"))
    Threads.threadpool() === :interactive || throw(ArgumentError(
        "captured worker PipeWire Nodes require an interactive control thread"))
    0 <= publication_margin_ns < completion_timeout_ns <= typemax(UInt64) ||
        throw(ArgumentError("publication margin must be smaller than the positive completion timeout"))
    FilterGraphs._check_worker(worker) === FilterGraphs._Idle ||
        throw(FilterGraphs.CapturedGraphBusy())
    worker.on_ready === nothing ||
        throw(ArgumentError("captured worker already has a completion listener"))
    graph = worker.graph
    keys(graph.host_outputs) == published_outputs && !isempty(published_outputs) ||
        throw(ArgumentError("captured worker Nodes require every host readback Port in order"))
    length(graph.input_formats) == 1 ||
        throw(ArgumentError("captured worker Nodes require one frame input"))
    _require_supported_graph(graph)
    output_formats = NamedTuple{published_outputs}(graph.output_formats)
    input_bindings = _port_bindings(graph.input_formats)
    output_bindings = _port_bindings(output_formats)
    sources = NamedTuple{keys(graph.output_formats)}(graph.output_metadata_sources)
    owner = CapturedWorkerOwner(worker, input_bindings, output_bindings,
        _metadata_snapshots(input_bindings), _metadata_snapshots(output_bindings),
        values(NamedTuple{published_outputs}(sources)), require_reset_on_rejection,
        Cint(-1), false, false, false)
    _warm_worker_node!(owner)

    ports = _metadata_ports(_captured_graph_ports(graph, rate, output_formats),
        input_metadata, output_metadata)
    node = _pipewire_owned_graph_node(owner; ports, name, remote, connect=false,
        run_control, channel_units, reference_clock)
    try
        fd = @ccall PipeWireAO.LibPipeWire.libpipewire_ao.pw_ndarray_filter_enable_completion(
            node.filter.handle::Ptr{Cvoid},
            UInt64(completion_timeout_ns)::UInt64,
            UInt64(publication_margin_ns)::UInt64,
        )::Cint
        owner.fd = PipeWireAO._check_result(:pw_ndarray_filter_enable_completion, fd)
        signal = CapturedCompletionSignal(owner.fd)
        precompile(signal, ())
        worker.on_ready = signal
        connect && connect!(node)
        return node
    catch
        close(node)
        rethrow()
    end
end

function Base.close(node::PipeWireNode{<:NdArrayFilter,<:CapturedWorkerOwner})
    # Destroying the native loop first prevents new admissions and retires
    # any callback loans. The worker owns a separate descriptor until joined.
    close(node.filter)
    owner = node.owner
    try
        close(owner.worker)
    finally
        if owner.fd >= 0
            @ccall close(owner.fd::Cint)::Cint
            owner.fd = Cint(-1)
        end
    end
    return nothing
end
