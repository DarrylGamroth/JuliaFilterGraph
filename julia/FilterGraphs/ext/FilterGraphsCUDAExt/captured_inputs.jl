import FilterGraphAlgorithms

function FilterGraphs._prepare_captured_inputs(
    context::CUDACapturedContext, captured::CUDACapturedExecutable, device_inputs,
)
    names = keys(device_inputs)
    staging = map(names) do name
        _compact_image_port(captured.host_selection) === name && return nothing
        device = device_inputs[name]
        _allocate_captured_host_buffer(
            context, (element_type=eltype(device), shape=size(device)),
        )
    end
    return CUDACapturedExecutable(
        captured.graph, captured.executable, captured.frame_status, NamedTuple{names}(staging),
        captured.feedback, captured.host_selection,
    )
end

# CPU views need packing; GPU views retain their existing device copy protocol.
_captured_host_parent(::AbstractArray) = false
_captured_host_parent(::Array) = true
_captured_host_parent(input::SubArray) = _captured_host_parent(parent(input))

@inline _copy_to_captured!(context::CUDACapturedContext, device, input, staging) =
    _copy_to_captured!(context, device, input)

@inline function _copy_to_captured!(
    context::CUDACapturedContext, device, input::SubArray, staging,
)
    if _captured_host_parent(input)
        copyto!(staging, input)
        _copy_to_captured!(context, device, staging)
    else
        _copy_to_captured!(context, device, input)
    end
    return nothing
end

@inline FilterGraphs._copy_to_captured_inputs!(
    ::CUDACapturedContext, ::Tuple{}, ::Tuple{}, ::Tuple{},
) = nothing

@inline function FilterGraphs._copy_to_captured_inputs!(
    context::CUDACapturedContext, device::Tuple, inputs::Tuple, staging::Tuple,
)
    destination, input = first(device), first(inputs)
    destination === input || _copy_to_captured!(context, destination, input, first(staging))
    return FilterGraphs._copy_to_captured_inputs!(
        context, Base.tail(device), Base.tail(inputs), Base.tail(staging),
    )
end

@noinline function FilterGraphs._transfer_captured_inputs!(
    context::CUDACapturedContext, device_inputs, inputs, host_inputs,
)
    FilterGraphs._copy_to_captured_inputs!(
        context, values(device_inputs), values(inputs), values(host_inputs),
    )
    return nothing
end

struct HostPixelSelection{Port,P,H,D,E}
    selector::P
    host_pixels::H
    device_pixels::D
    executable::E
end

_compact_image_port(::Nothing) = nothing
_compact_image_port(::HostPixelSelection{Port}) where {Port} = Port

struct UploadedPixels end
FilterGraphAlgorithms.preflight(::UploadedPixels) = nothing
FilterGraphAlgorithms.enqueue!(::UploadedPixels) = nothing
FilterGraphAlgorithms.complete!(::UploadedPixels, ::Int32) = nothing
FilterGraphAlgorithms.reset!(adapter::UploadedPixels) = adapter

function _prepare_host_pixel_selection(
    node::FilterGraphs.PreparedNode{FilterGraphAlgorithms.PixelSelectionF32},
    context, captured, graph, nodes, status, feedback, inputs, outputs,
)
    routes = first(graph.input_routes)
    length(routes) == 1 || return captured
    return _prepare_host_pixel_selection(only(routes), node, context, captured,
        graph, nodes, status, feedback, inputs, outputs)
end

_prepare_host_pixel_selection(node, context, captured, graph, nodes, status, feedback, inputs, outputs) =
    captured
_prepare_host_pixel_selection(route, node, context, captured, graph, nodes, status, feedback, inputs, outputs) =
    captured

function _prepare_host_pixel_selection(
    source::FilterGraphs.ExternalInput{Index}, node, context, captured,
    graph, nodes, status, feedback, inputs, outputs,
) where {Index}
    name = keys(graph.input_formats)[Index]
    haskey(inputs, name) || return captured
    any(routes -> source in routes, Base.tail(graph.input_routes)) && return captured
    device_pixels = only(first(outputs))
    length(device_pixels) < length(inputs[name]) || return captured

    # The GPU retains its own gather path. Both captures use the same storage
    # for selected pixels, validity, chop history and every downstream Node.
    uploaded = FilterGraphs._captured_node_with_adapter(first(nodes), UploadedPixels())
    compact_nodes = (uploaded, Base.tail(nodes)...)
    selector = deepcopy(node.prepared)
    staging = _allocate_captured_host_buffer(context, only(node.output_formats))
    compact = FilterGraphs._capture_warm_and_record(context, status, compact_nodes, feedback)
    selection = HostPixelSelection{name,typeof(selector),typeof(staging),typeof(device_pixels),typeof(compact)}(
        selector, staging, device_pixels, compact,
    )
    return CUDACapturedExecutable(captured.graph, captured.executable, captured.frame_status,
        captured.host_inputs, captured.feedback, selection)
end

function FilterGraphs._prepare_captured_host_selection(
    context::CUDACapturedContext, captured, graph, nodes, status, feedback, inputs, outputs,
)
    isempty(nodes) && return captured
    return _prepare_host_pixel_selection(first(graph.nodes), context, captured,
        graph, nodes, status, feedback, inputs, outputs)
end

@inline function _stage_captured_frame!(graph, inputs, ::Nothing)
    captured = graph.executable
    FilterGraphs._transfer_captured_inputs!(graph.context, graph.device_inputs, inputs, captured.host_inputs)
    return captured
end

@inline function _stage_captured_frame!(graph, inputs, selection::HostPixelSelection{Port}) where {Port}
    image = getfield(inputs, Port)
    _captured_host_parent(image) || return _stage_captured_frame!(graph, inputs, nothing)

    FilterGraphAlgorithms.process!(selection.host_pixels, selection.selector, image)
    context = graph.context
    _copy_to_captured!(context, selection.device_pixels, selection.host_pixels)
    omitted = NamedTuple{(Port,)}
    FilterGraphs._transfer_captured_inputs!(context,
        Base.structdiff(graph.device_inputs, omitted),
        Base.structdiff(inputs, omitted),
        Base.structdiff(graph.executable.host_inputs, omitted),
    )
    return selection.executable
end

@inline function FilterGraphs._execute_captured_frame!(
    graph::FilterGraphs.PreparedCapturedGraph{<:CUDACapturedContext}, inputs, host_outputs,
)
    GC.@preserve graph inputs begin
        captured = _stage_captured_frame!(graph, inputs, graph.executable.host_selection)
        status = FilterGraphs._launch_and_complete_captured_frame!(
            graph.context, captured, host_outputs, graph.device_outputs,
        )
        return FilterGraphs._complete_captured_nodes!(graph.nodes, status, graph.rejection)
    end
end
