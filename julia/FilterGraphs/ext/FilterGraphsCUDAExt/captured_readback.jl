# Device consumers only need a status word. Keep the atomic updates in
# device memory, then publish the final value with one ordered store.
function _publish_frame_status!(mapped, status)
    @inbounds mapped[1] = status[1]
    return nothing
end

# The host executable was instantiated before this append. It retains the
# original nodes and batches status with outputs. The device variant needs
# the final outcome of every branch, including branches without a suffix.
function _capture_status_write(context, graph, publish!, mapped, value)
    driver = CUDA.CUDACore
    leaves = filter(driver.nodes(graph)) do node
        count = Ref{Csize_t}(0)
        driver.cuGraphNodeGetDependentNodes_v2(node, C_NULL, C_NULL, count)
        return iszero(count[])
    end
    frontier = CUDA.capture!(graph; after=leaves, stream=context.stream) do
        publish!(mapped, value; threads=1, stream=context.stream)
    end
    device = _instantiate_cuda_graph(context, graph)
    # Instantiation snapshots the nodes. Restore the source topology for
    # callers inspecting the original graph before exposing either replay.
    driver.cuGraphDestroyNode(only(frontier))
    return device
end

function _prepare_cuda_executable(context, graph, executable, status, feedback, timeline)
    mapped = CUDA.CuArray{Int32,1,CUDA.HostMemory}(undef, 1)
    publish! = CUDA.@cuda launch=false _publish_frame_status!(mapped, status.value)
    if _CUDA_CAN_CAPTURE_DEPENDENCIES && CUDA.driver_version() >= v"12.3"
        device = _capture_status_write(context, graph, publish!, mapped, status.value)
        marked = if !isnothing(timeline) && !isnothing(timeline.sampled)
            _capture_status_write(context, first(timeline.sampled), publish!, mapped, status.value)
        end
        outcome = (; status.value, status.host, mapped, device, marked)
    else
        outcome = (; status.value, status.host, mapped, publish!)
    end
    return CUDACapturedExecutable(
        graph, executable, outcome, nothing, feedback, nothing, nothing, timeline,
    )
end

function FilterGraphs._launch_and_complete_captured_frame!(
    context::CUDACapturedContext, captured::CUDACapturedExecutable, ::Nothing, device_outputs,
    timer=nothing,
)
    status = captured.frame_status
    if hasproperty(status, :device)
        _launch_replay!(context, status.device, status.marked, timer)
    else
        _launch_captured_graph!(context, captured, timer)
        status.publish!(status.mapped, status.value; threads=1, stream=context.stream)
    end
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
