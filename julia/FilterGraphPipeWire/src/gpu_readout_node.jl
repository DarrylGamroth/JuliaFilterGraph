mutable struct GpuReadoutOwner{G,I,O,IR,OR}
    graph::G
    input_bindings::I
    output_bindings::O
    input_records::IR
    output_records::OR
    join::Nothing
    metadata_fault::Union{Nothing,MetadataPublicationError}
    active::Bool
    process_count::UInt64
end

_public_input_bindings(owner::GpuReadoutOwner) = owner.input_bindings
_metadata_sources(owner::GpuReadoutOwner) = owner.graph.output_metadata_sources
_graph_callback_trace(::GpuReadoutOwner) = nothing
_graph_callback_metrics(::GpuReadoutOwner) = nothing
_preflight_callback_outputs!(::GpuReadoutOwner, inputs, outputs) = nothing
_parameter_adoption_count(::GpuReadoutOwner) = UInt64(0)
_adopt_pending_properties!(::GpuReadoutOwner) = false
_adopt_pending_recovery!(::GpuReadoutOwner) = false
function _prepare_owner(owner::GpuReadoutOwner)
    isnothing(owner.metadata_fault) || throw(owner.metadata_fault)
    FilterGraphs._assert_gpu_readout_open(owner.graph)
    owner.active = true
    return nothing
end
function _latch_metadata_fault!(owner::GpuReadoutOwner, error::MetadataPublicationError)
    owner.active = false
    owner.metadata_fault = error
    return nothing
end
_readout_active(graph) = graph.frame.active
_readout_active(graph::FilterGraphs._DeviceReconstructor) = graph.algorithm.workspace.frame.active

function _deactivate_owner(owner::GpuReadoutOwner)
    owner.active = false
    # A later activation must never complete a frame from an earlier session.
    _readout_active(owner.graph) && FilterGraphs._abandon_gpu_readout!(owner.graph)
    return nothing
end
function _reset_owner!(owner::GpuReadoutOwner)
    FilterGraphs.reset!(owner.graph)
    _clear_metadata_snapshots!(owner.input_records)
    _clear_metadata_snapshots!(owner.output_records)
    owner.metadata_fault = nothing
    return nothing
end

function _process_graph_buffers!(
    owner::GpuReadoutOwner, ::Nothing, inputs::NdArrayFilterBuffers{false},
    outputs::NdArrayFilterBuffers{true}, stream=nothing,
)
    _set_outputs_unavailable!(values(owner.output_bindings), outputs, 1)
    if !_all_inputs_available(values(owner.input_bindings), inputs, 1)
        FilterGraphs._abandon_gpu_readout!(owner.graph)
        return nothing
    end
    input_arrays = isnothing(stream) ? _borrow_buffers(owner.input_bindings, inputs) :
        _device_inputs(stream, owner.input_bindings, inputs)
    metadata = _input_metadata(owner.input_bindings, inputs)
    graph = owner.graph
    sample = only(metadata)
    output_arrays = if sample.present && sample.value.terminal
        _preflight_output_slots!(values(owner.output_records), _metadata_sources(owner), inputs, outputs, 1)
        arrays = isnothing(stream) ? _borrow_buffers(owner.output_bindings, outputs) :
            FilterGraphs._DeviceFrame(stream, _device_ports(owner.output_bindings, outputs))
        _retain_input_metadata!(values(owner.input_records), inputs, values(metadata), 1)
        terminal = FilterGraphAlgorithms._admitted_sample_metadata(
            FilterGraphAlgorithms.SampleMetadata(sample.value; offset=0))
        anticipated = map(index -> iszero(index) ? FilterGraphAlgorithms._NO_SAMPLE_METADATA : terminal,
            _metadata_sources(owner))
        _cache_output_metadata!(values(owner.output_records), values(owner.input_records),
            _metadata_sources(owner), anticipated)
        _reserve_captured_output_metadata!(values(owner.output_records), outputs, 1)
        arrays
    end
    publication = _submit_readout!(graph, output_arrays, input_arrays, metadata)
    isnothing(publication) && return nothing
    try
        result, admitted = _readout_publication(graph, publication)
        _cache_output_metadata!(values(owner.output_records), values(owner.input_records),
            _metadata_sources(owner), admitted)
        _finalize_outputs!(values(result), admitted, outputs, 1, values(owner.output_records))
    catch error
        # Terminal CUDA work may have committed feedback. A restart must
        # reset that state before it can accept another camera frame.
        throw(error isa MetadataPublicationError ? error : MetadataPublicationError(error))
    end
    return nothing
end

function _submit_readout!(graph, outputs, inputs, metadata)
    FilterGraphs._assert_gpu_readout_open(graph)
    FilterGraphs._clear_rejection!(graph.rejection)
    result = FilterGraphs._process_gpu_readout!(
        outputs, graph, inputs, metadata, graph.result_types)
    result isa NamedTuple && any(values(result)) || return nothing
    return result
end

function _readout_publication(graph, result)
    admitted = map(FilterGraphAlgorithms._admitted_sample_metadata,
        values(FilterGraphs.output_metadata(graph)))
    return result, admitted
end

function _submit_readout!(graph::FilterGraphs._DeviceReconstructor, outputs, inputs, metadata)
    return FilterGraphs._reconstruct_device_block!(graph, only(inputs), only(metadata), outputs)
end

function _readout_publication(graph::FilterGraphs._DeviceReconstructor, sample)
    admitted = FilterGraphAlgorithms._admitted_sample_metadata(sample)
    return map(_ -> true, graph.output_formats), map(_ -> admitted, values(graph.output_formats))
end

"""
    PipeWireNode(graph::FilterGraphs.PreparedGpuReadoutGraph; name, rate, kwargs...)

Expose one prepared CUDA row-block owner through PipeWire. Apply calibration
and prepare retained feedback before creating the Node. The caller closes the
Graph after the PipeWire Node has stopped.
"""
PipeWireNode(graph::FilterGraphs.PreparedGpuReadoutGraph; kwargs...) =
    _readout_node(graph; kwargs...)

"""
    PipeWireNode(prepared; device, device_rdma, rate, kwargs...)

Bind a prepared pyramid or Shack–Hartmann row or readout reconstructor to a
device pool. A private device workspace owns the frame and calibration state.
"""
function PipeWireNode(prepared::FilterGraphAlgorithms.PreparedAlgorithm{D};
        device, device_rdma, kwargs...) where {D<:FilterGraphs._ProgressiveReconstructor}
    isnothing(device_rdma) && throw(ArgumentError("device pool required"))
    graph = FilterGraphs._prepare_device_reconstructor(prepared, device)
    return _readout_node(graph; device_rdma, kwargs...)
end

_device_backend(owner::GpuReadoutOwner) = _readout_backend(owner.graph)
_readout_backend(graph) = graph.backend
_readout_backend(graph::FilterGraphs._DeviceReconstructor) = graph.context

function _readout_node(graph;
    rate=nothing, boundary_layout::Union{Nothing,ArrayLayout}=nothing,
    input_metadata::NamedTuple=NamedTuple(), output_metadata::NamedTuple=NamedTuple(),
    fifo_inputs::Bool=true, device_rdma=nothing, kwargs...)
    FilterGraphs._assert_gpu_readout_open(graph)
    fifo_inputs || throw(ArgumentError("GPU readout requires FIFO input delivery"))
    if !isnothing(device_rdma)
        _require_device_io(_readout_backend(graph), graph.input_formats, boundary_layout)
    end
    inputs = _port_bindings(graph.input_formats, boundary_layout)
    outputs = _port_bindings(graph.output_formats, boundary_layout)
    owner = GpuReadoutOwner(graph, inputs, outputs, _metadata_snapshots(inputs),
        _metadata_snapshots(outputs), nothing, nothing, false, UInt64(0))
    ports = _graph_ports(graph.input_formats, NamedTuple(), graph.output_formats, rate;
        boundary_layout)
    return _pipewire_owned_graph_node(owner; fifo_inputs, device_rdma,
        ports=_metadata_ports(ports, input_metadata, output_metadata), kwargs...)
end

function _process_device_buffers!(owner::GpuReadoutOwner, ::Nothing, inputs, outputs,
        facts, stream)
    return _process_graph_buffers!(owner, nothing, inputs, outputs, stream)
end
