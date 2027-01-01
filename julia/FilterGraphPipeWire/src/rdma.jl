"""
    RDMAExecution(execute, input_formats, output_formats)

Prepare an FD-only device execution from named tuples of negotiated graph
formats. Call the result with a PipeWireAO RDMA pool and named input and output
FilterBuffers after peer completion. The prepared callable receives a
borrowed CUDA stream handle followed by device addresses under the same names and must return a publication decision. Bind
only device implementations that support these shapes, layouts and schemas.
"""
struct RDMAExecution{I,O,F,S,A,In,Out}
    execute::F
    sizes::S
    alignments::A
    inputs::In
    outputs::Out
end

function RDMAExecution(execute, inputs::NamedTuple, outputs::NamedTuple)
    isempty(inputs) && throw(ArgumentError("RDMA requires inputs"))
    isempty(outputs) && throw(ArgumentError("RDMA requires outputs"))
    formats = (values(inputs)..., values(outputs)...)
    sizes = map(format -> PortBinding(format).bytes, formats)
    alignments = map(format -> Base.datatype_alignment(format.element_type), formats)
    return RDMAExecution{keys(inputs),keys(outputs),typeof(execute),typeof(sizes),
        typeof(alignments),typeof(inputs),typeof(outputs)}(execute, sizes, alignments, inputs, outputs)
end

function (plan::RDMAExecution{I,O})(pool, inputs::NamedTuple{I}, outputs::NamedTuple{O};
        peer_complete::Bool) where {I,O}
    return PipeWireAO.with_rdma_frame(pool, values(inputs), values(outputs),
            plan.sizes, plan.alignments; peer_complete) do stream, sources, targets
        plan.execute(stream, NamedTuple{I}(sources), NamedTuple{O}(targets))
    end
end

function (plan::RDMAExecution{I,O})(stream::UInt64, inputs::NdArrayFilterBuffers{false},
        outputs::NdArrayFilterBuffers{true}) where {I,O}
    length(inputs) == length(I) && length(outputs) == length(O) ||
        throw(DimensionMismatch("unexpected RDMA port count"))
    sources = ntuple(length(I)) do i
        _device_address(inputs[i], plan.sizes[i], plan.alignments[i])
    end
    targets = ntuple(length(O)) do i
        index = length(I) + i
        _device_address(outputs[i], plan.sizes[index], plan.alignments[index])
    end
    for output in outputs
        propagate_metadata!(output, inputs[1])
    end
    publish = plan.execute(stream, NamedTuple{I}(sources), NamedTuple{O}(targets))::Bool
    for output in outputs
        set_output_available!(output, publish)
    end
    return nothing
end

function _device_address(buffer, bytes, alignment)
    address = UInt64(data_pointer(buffer))
    PipeWireAO.payload_size(buffer) == bytes && !iszero(address) && iszero(address % alignment) ||
        throw(ArgumentError("invalid device payload"))
    return address
end

"""
    PipeWireNode(plan::RDMAExecution; pool, name, rate, connect=true)

Run a prepared single-source device executor over borrowed device addresses.
All outputs inherit the input metadata. Return false to retain all outputs.
Keep the pool alive until the node closes and the peer deregisters.
"""
function PipeWireNode(plan::RDMAExecution; pool, name::AbstractString="julia.device-graph",
        rate=nothing, remote=nothing, connect::Bool=true)
    pool isa PipeWireAO.RDMAPool || throw(ArgumentError("device nodes require an RDMA pool"))
    length(plan.inputs) == 1 || throw(ArgumentError("device nodes require one metadata source"))
    ports = _graph_ports(plan.inputs, NamedTuple(), plan.outputs, rate)
    filter = NdArrayFilter(name, ports; remote, on_process=plan, device_rdma=pool)
    node = PipeWireNode(filter, (; plan, pool))
    if connect
        try
            connect!(node)
        catch
            close(node)
            rethrow()
        end
    end
    return node
end

struct DeviceGraphProcess{O}
    owner::O
end

function _require_device_io(backend, formats, layout)
    FilterGraphs._supports_device_frame(backend) ||
        throw(ArgumentError("backend lacks device port execution"))
    layout isa Union{Nothing,ColumnMajorLayout} ||
        throw(ArgumentError("device loans require column-major layout"))
    any(format -> format.element_type === Bool, formats) &&
        throw(ArgumentError("unchecked external Bool inputs are unsupported"))
end

function _device_inputs(stream, bindings, buffers)
    length(bindings) == length(buffers) || throw(DimensionMismatch("device input count"))
    return NamedTuple{keys(bindings)}(ntuple(length(bindings)) do i
        binding = bindings[i]
        address = PipeWireAO.input_available(buffers[i]) ?
            _device_address(buffers[i], binding.bytes, _device_alignment(binding)) : UInt64(0)
        FilterGraphs._DeviceInput(stream, address)
    end)
end

function _device_ports(bindings::NamedTuple, buffers)
    length(bindings) == length(buffers) || throw(DimensionMismatch("device port count"))
    return NamedTuple{keys(bindings)}(ntuple(length(bindings)) do i
        binding = bindings[i]
        _device_address(buffers[i], binding.bytes, _device_alignment(binding))
    end)
end

_device_alignment(::PortBinding{T}) where {T} = Base.datatype_alignment(T)

function (callback::DeviceGraphProcess)(stream::UInt64, inputs, outputs)
    owner = callback.owner
    owner.active || throw(InvalidStateException("inactive device graph", :inactive))
    _set_outputs_unavailable!(values(owner.output_bindings), outputs, 1)
    _preflight_input_facts!(owner, inputs)
    _preflight_callback_outputs!(owner, inputs, outputs)
    sources = _device_ports(owner.input_bindings, inputs)
    targets = _device_ports(owner.output_bindings, outputs)
    frame = FilterGraphs._DeviceFrame(stream, targets)
    FilterGraphs._with_device_loan(owner.graph.context) do
        _submit_captured_frame!(owner, inputs, outputs, sources, frame, nothing)
    end
    owner.process_count += UInt64(1)
    return nothing
end

function _device_graph_node(graph, pool; name, remote, rate, connect, run_control,
        require_reset_on_rejection, published_outputs, input_metadata, output_metadata,
        reference_clock)
    _require_device_io(graph.context, graph.input_formats, nothing)
    FilterGraphs._throw_unavailable_captured_graph(graph)
    formats = NamedTuple{published_outputs}(graph.output_formats)
    inputs = _port_bindings(graph.input_formats)
    outputs = _port_bindings(formats)
    sources = NamedTuple{keys(graph.output_formats)}(graph.output_metadata_sources)
    # Direct device loans use the caller's stream without a host replay timer.
    owner = PreparedCapturedGraphOwner(nothing, nothing, 1,
        graph, nothing, _metadata_snapshots(inputs),
        _metadata_snapshots(outputs), inputs, outputs, nothing, nothing,
        values(NamedTuple{published_outputs}(sources)), (), require_reset_on_rejection,
        true, false, UInt64(0))
    ports = _metadata_ports(_captured_graph_ports(graph, rate, formats),
        input_metadata, output_metadata)
    ports = _prepare_metadata_ports(ports, owner, reference_clock)
    filter = NdArrayFilter(name, ports; remote, run_control, device_rdma=pool,
        reset_control=run_control, on_reset=run_control ? GraphResetCallback(owner) : nothing,
        on_prepare=GraphPrepareCallback(owner), on_process=DeviceGraphProcess(owner),
        on_deactivate=GraphDeactivateCallback(owner))
    node = PipeWireNode(filter, owner)
    if connect
        try
            connect!(node)
        catch
            close(node)
            rethrow()
        end
    end
    return node
end
