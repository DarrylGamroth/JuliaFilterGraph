# Device consumers only need a status word. Keep the atomic updates in
# device memory, then publish the final value with one ordered store.
function _publish_frame_status!(mapped, status)
    @inbounds mapped[1] = status[1]
    return nothing
end

function _cuda_frame_outcome(status)
    mapped = CUDA.CuArray{Int32,1,CUDA.HostMemory}(undef, 1)
    publish! = CUDA.@cuda launch=false _publish_frame_status!(mapped, status.value)
    return (; status.value, status.host, mapped, publish!)
end

function FilterGraphs._launch_and_complete_captured_frame!(
    context::CUDACapturedContext, captured::CUDACapturedExecutable, ::Nothing, device_outputs,
)
    status = captured.frame_status
    _launch_captured_graph!(context, captured)
    status.publish!(status.mapped, status.value; threads=1, stream=context.stream)
    _synchronize_captured_graph!(context)
    return status.mapped[1]
end

struct BatchedReadback{A}
    destinations::Vector{CUDA.CuPtr{Cvoid}}
    sources::Vector{CUDA.CuPtr{Cvoid}}
    sizes::Vector{Csize_t}
    attributes::Vector{A}
    attribute_indices::Vector{Csize_t}
end

function _supports_batched_readback()
    return CUDA.driver_version() >= v"13.0" &&
        isdefined(CUDA.CUDACore, :cuMemcpyBatchAsync_v2)
end

function FilterGraphs._prepare_captured_readback(
    context::CUDACapturedContext, captured::CUDACapturedExecutable, host_outputs, device_outputs,
)
    isempty(host_outputs) && return captured
    _supports_batched_readback() || return captured
    status = captured.frame_status
    if captured.host_selection !== nothing
        selected_status = captured.host_selection.executable.frame_status
        selected_status.value === status.value && selected_status.host === status.host ||
            return captured
    end

    # Preparation allocated and pinned the host arrays independently. Device
    # aliases are read-only during the batch, whose destinations are disjoint.
    host = (status.host, values(host_outputs)...)
    device = (status.value,
        values(FilterGraphs._select_captured_ports(device_outputs, keys(host_outputs)))...)
    destinations = CUDA.CuPtr{Cvoid}[]
    sources = CUDA.CuPtr{Cvoid}[]
    sizes = Csize_t[]
    for (destination, source) in zip(host, device)
        destination isa Array && source isa CUDA.CuArray{<:Any,<:Any,CUDA.DeviceMemory} ||
            return captured
        isbitstype(eltype(destination)) && eltype(destination) === eltype(source) &&
            length(destination) == length(source) && CUDA.context(source) == context.runtime_context ||
            return captured
        isempty(destination) && continue
        push!(destinations, reinterpret(CUDA.CuPtr{Cvoid}, pointer(destination)))
        push!(sources, reinterpret(CUDA.CuPtr{Cvoid}, pointer(source)))
        push!(sizes, sizeof(destination))
    end
    length(sizes) > 1 || return captured
    driver = CUDA.CUDACore
    unspecified = driver.CUmemLocation(ntuple(_ -> 0x00, sizeof(driver.CUmemLocation)))
    attributes = [driver.CUmemcpyAttributes(
        driver.CU_MEMCPY_SRC_ACCESS_ORDER_STREAM, unspecified, unspecified, 0,
    )]
    readback = BatchedReadback(destinations, sources, sizes, attributes, Csize_t[0])
    return CUDACapturedExecutable(captured.graph, captured.executable, status,
        captured.host_inputs, captured.feedback, captured.host_selection, readback, captured.timeline)
end

@noinline function _launch_and_complete_batched_frame!(
    context::CUDACapturedContext, captured::CUDACapturedExecutable, readback::BatchedReadback,
    timer=nothing,
)
    # The enclosing replay preserves the graph, which owns the pinned host
    # arrays, device arrays and descriptors until synchronization or drain.
    _launch_captured_graph!(context, captured, timer)
    CUDA.CUDACore.cuMemcpyBatchAsync_v2(
        readback.destinations, readback.sources, readback.sizes, length(readback.sizes),
        readback.attributes, readback.attribute_indices, length(readback.attributes), context.stream,
    )
    _synchronize_captured_graph!(context)
    return FilterGraphs._read_captured_frame_status(captured.frame_status)
end
