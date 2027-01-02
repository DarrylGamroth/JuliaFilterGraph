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
        captured.feedback, captured.host_selection, nothing, captured.timeline,
    )
end

FilterGraphs._captured_input_staging(executable::CUDACapturedExecutable, name) =
    executable.host_inputs[name]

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

struct HostPixelSelection{Port,P,H,D,E,N}
    selector::P
    host_pixels::H
    device_pixels::D
    executable::E
    nodes::N
end

function _host_selection(port, selector, host, device, executable, nodes)
    return HostPixelSelection{port,typeof(selector),typeof(host),typeof(device),
        typeof(executable),typeof(nodes)}(selector, host, device, executable, nodes)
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
    compact = FilterGraphs._capture_warm_and_record(context, status, compact_nodes, feedback;
        enqueue_frame! = _timed_frame(compact_nodes, nothing))
    selection = _host_selection(name, selector, staging, device_pixels, compact, compact_nodes)
    return CUDACapturedExecutable(captured.graph, captured.executable, captured.frame_status,
        captured.host_inputs, captured.feedback, selection, nothing, captured.timeline)
end

struct HostPupilRegions
    indices::Vector{Int}
    shape::Tuple{Int,Int}
end

function FilterGraphAlgorithms.process!(
    output::Vector{UInt16}, regions::HostPupilRegions, image::AbstractMatrix{UInt16},
)
    Base.require_one_based_indexing(image)
    size(image) == regions.shape || throw(DimensionMismatch("wrong detector shape"))
    length(output) == length(regions.indices) || throw(DimensionMismatch("wrong pupil extent"))
    @inbounds for i in eachindex(output)
        output[i] = image[regions.indices[i]]
    end
    return nothing
end

function _prepare_host_pixel_selection(
    node::FilterGraphs.PreparedNode{FilterGraphAlgorithms.PixelCalibrationU16F32},
    context, captured, graph, nodes, status, feedback, inputs, outputs,
)
    length(nodes) >= 2 || return captured
    graph.nodes[2] isa FilterGraphs.PreparedNode{FilterGraphAlgorithms.PyramidPupilImageF32} ||
        return captured
    length(first(graph.input_routes)) == 1 || return captured
    source = only(first(graph.input_routes))
    source isa FilterGraphs.ExternalInput || return captured
    return _prepare_host_pupil_selection(source, context, captured, graph, nodes, status,
        feedback, inputs, outputs)
end

function _prepare_host_pupil_selection(
    source::FilterGraphs.ExternalInput{Index}, context, captured, graph, nodes, status,
    feedback, inputs, outputs,
) where {Index}
    name = keys(graph.input_formats)[Index]
    haskey(inputs, name) || return captured
    calibrated = FilterGraphs.NodeOutput{1,1}()
    graph.input_routes[2] == (calibrated,) || return captured
    any(routes -> source in routes, Base.tail(graph.input_routes)) && return captured
    any(routes -> calibrated in routes, graph.input_routes[3:end]) && return captured
    any(route -> route == source || route == calibrated, graph.output_routes) && return captured
    ext = Base.get_extension(FilterGraphAlgorithms, :FilterGraphAlgorithmsCUDAExt)
    ext !== nothing && isdefined(ext, :_compact_pupil_input) || return captured
    calibration, pupil = nodes[1].adapter, nodes[2].adapter
    calibration isa ext.PixelCalibration && pupil isa ext.PyramidPupilImage || return captured
    packed = ext._compact_pupil_input(calibration, pupil, graph.nodes[1].prepared.plan,
        graph.nodes[2].prepared.plan)
    packed === nothing && return captured
    selector = HostPupilRegions(packed.indices, size(inputs[name]))
    staging = _allocate_captured_host_buffer(context,
        (element_type=UInt16, shape=(length(packed.indices),)))
    compact_nodes = (
        FilterGraphs._captured_node_with_adapter(nodes[1], packed.compact),
        FilterGraphs._captured_node_with_adapter(nodes[2], packed.reader),
        Base.tail(Base.tail(nodes))...,
    )
    compact_outputs = Base.setindex(outputs, (packed.compact.output,), 1)
    compact = FilterGraphs._prepare_captured_executable(context, status, compact_nodes,
        feedback, graph.input_routes, inputs, compact_outputs)
    selection = _host_selection(name, selector, staging, packed.compact.input, compact, compact_nodes)
    return CUDACapturedExecutable(captured.graph, captured.executable, captured.frame_status,
        captured.host_inputs, captured.feedback, selection, nothing, captured.timeline)
end

function FilterGraphs._prepare_captured_host_selection(
    context::CUDACapturedContext, captured, graph, nodes, status, feedback, inputs, outputs, pixels,
)
    isempty(nodes) && return captured
    pixels || return _prepare_mirror_column(context, captured, graph, nodes, status, feedback, inputs)
    return _prepare_host_pixel_selection(first(graph.nodes), context, captured,
        graph, nodes, status, feedback, inputs, outputs)
end

FilterGraphs._worker_inputs(executable::CUDACapturedExecutable) =
    _worker_inputs(executable.host_selection, executable.host_inputs)
_worker_inputs(::Nothing, staging) = staging
_worker_inputs(selection::HostPixelSelection{Port}, staging) where {Port} =
    merge(staging, NamedTuple{(Port,)}((selection.host_pixels,)))

# Finish the CPU gather while the callback still owns the loan. Only retained
# arrays can reach asynchronous transfers or a fault quarantine.
@inline function FilterGraphs._stage_callback_inputs!(
    copy_inputs!, executable::CUDACapturedExecutable, staging, inputs,
)
    return _stage_callback_inputs!(copy_inputs!, executable.host_selection, staging, inputs)
end

@inline function _stage_callback_inputs!(copy_inputs!, ::Nothing, staging, inputs)
    copy_inputs!(values(staging), values(inputs))
    return staging
end

@inline function _stage_callback_inputs!(
    copy_inputs!, selection::HostPixelSelection{Port}, staging, inputs,
) where {Port}
    FilterGraphAlgorithms.process!(selection.host_pixels, selection.selector, inputs[Port])
    omitted = NamedTuple{(Port,)}
    copy_inputs!(values(Base.structdiff(staging, omitted)), values(Base.structdiff(inputs, omitted)))
    return _worker_inputs(selection, staging)
end

@inline function _stage_captured_frame!(graph, inputs, ::Nothing)
    captured = graph.executable
    FilterGraphs._transfer_captured_inputs!(graph.context, graph.device_inputs, inputs, captured.host_inputs)
    return captured
end

@inline function _stage_captured_frame!(graph, inputs, selection::HostPixelSelection{Port}) where {Port}
    image = getfield(inputs, Port)
    _captured_host_parent(image) || return _stage_captured_frame!(graph, inputs, nothing)

    if image !== selection.host_pixels
        FilterGraphAlgorithms.process!(selection.host_pixels, selection.selector, image)
    end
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

mutable struct ReplayTimer
    events::Union{Nothing,Tuple{CUDA.CuEvent,CUDA.CuEvent}}
    elapsed_ns::Union{Nothing,UInt64}
    recorded::Bool
    deferred::Bool
    timeline::Union{Nothing,AlgorithmTimeline}
end

function FilterGraphs._prepare_replay_timer(context::CUDACapturedContext)
    return FilterGraphs._with_captured_context(context) do
        try
            ReplayTimer((CUDA.CuEvent(), CUDA.CuEvent()), nothing, false, false, nothing)
        catch err
            err isa CUDA.CuError || rethrow()
            @warn "CUDA replay timing unavailable" exception=err
            ReplayTimer(nothing, nothing, false, false, nothing)
        end
    end
end

@inline function _launch_captured_graph!(
    context::CUDACapturedContext, captured::CUDACapturedExecutable, timer::ReplayTimer,
)
    timeline = captured.timeline
    sampled = isnothing(timeline) ? nothing : timeline.sampled
    marked = isnothing(sampled) ? nothing : last(sampled)
    return _launch_replay!(context, captured.executable, marked, timer)
end

@inline _launch_replay!(context, executable, marked, ::Nothing) =
    CUDA.launch(executable, context.stream)

@inline function _launch_replay!(context, executable, marked, timer::ReplayTimer)
    driver = CUDA.CUDACore
    timer.elapsed_ns = nothing
    timer.recorded = false
    timer.timeline = nothing
    events = timer.events
    isnothing(events) && return CUDA.launch(executable, context.stream)
    started = driver.unchecked_cuEventRecord(first(events), context.stream)
    CUDA.launch(something(marked, executable), context.stream)
    timer.recorded = started == driver.CUDA_SUCCESS &&
        driver.unchecked_cuEventRecord(last(events), context.stream) == driver.CUDA_SUCCESS
    return nothing
end

@inline function _read_replay!(timer::ReplayTimer)
    start, stop = timer.events
    elapsed = _event_ns(start, stop)
    timer.elapsed_ns = elapsed
    timeline = timer.timeline
    if isnothing(elapsed) || (!isnothing(timeline) && !_read_timeline!(timeline, start, elapsed))
        timer.timeline = nothing
    end
    return nothing
end

function FilterGraphs._collect_replay!(timer::ReplayTimer)
    timer.recorded || return nothing
    CUDA.context!(first(timer.events).ctx)
    return _read_replay!(timer)
end

@inline function FilterGraphs._execute_captured_frame!(
    graph::FilterGraphs.PreparedCapturedGraph{<:CUDACapturedContext}, inputs, host_outputs,
    timer::Union{Nothing,ReplayTimer}=nothing,
)
    GC.@preserve graph inputs begin
        captured = _stage_captured_frame!(graph, inputs, graph.executable.host_selection)
        readback = graph.executable.readback
        status = if readback === nothing || host_outputs === nothing
            FilterGraphs._launch_and_complete_captured_frame!(
                graph.context, captured, host_outputs, graph.device_outputs, timer,
            )
        else
            _launch_and_complete_batched_frame!(graph.context, captured, readback, timer)
        end
        # Both paths have already synchronized the stream for host publication.
        if !isnothing(timer) && timer.recorded
            timeline = captured.timeline
            # A legacy capture with markers on every frame cannot lend its
            # internal events to a concurrent reader.
            if !timer.deferred || (!isnothing(timeline) && !isnothing(timeline.sampled))
                timer.timeline = timeline
            end
            timer.deferred || _read_replay!(timer)
        end
        return FilterGraphs._complete_captured_nodes!(graph.nodes, status, graph.rejection)
    end
end

# Keep the original capture for arbitrary or device-resident requests.
# A single-actuator excitation instead transports its column and amplitude.
struct HostMirrorColumn{E,H,D}
    executable::E
    host::H
    device::D
end

_compact_image_port(::HostMirrorColumn) = nothing
_worker_inputs(::HostMirrorColumn, staging) = staging
_stage_callback_inputs!(copy_inputs!, ::HostMirrorColumn, staging, inputs) =
    _stage_callback_inputs!(copy_inputs!, nothing, staging, inputs)

function _pack_mirror_column!(packed, request::Vector{Float32})
    column = 0
    for i in eachindex(request)
        x = @inbounds request[i]
        iszero(reinterpret(UInt32, x)) && continue
        # Exclude negative zero, subnormals, nonfinites and extreme values.
        iszero(column) && 0x1p-40 <= abs(x) <= 0x1p40 || return false
        column = i
    end
    iszero(column) && return false
    packed[1] = Float32(column - 1)
    packed[2] = request[column]
    return true
end

@inline function _stage_captured_frame!(graph, inputs, selection::HostMirrorColumn)
    x = only(values(inputs))
    if x isa Vector{Float32} && _pack_mirror_column!(selection.host, x)
        _copy_to_captured!(graph.context, selection.device, selection.host)
        return selection.executable
    end
    return _stage_captured_frame!(graph, inputs, nothing)
end

function _prepare_mirror_column(context, captured, graph, nodes, status, feedback, inputs)
    isempty(feedback) && length(inputs) == 1 && length(nodes) >= 2 || return captured
    nodes[1] isa FG.CapturedNode{FilterGraphAlgorithms.VdmShapeOffsetF32} &&
        nodes[2] isa FG.CapturedNode{FilterGraphAlgorithms.VdmToPdmF32} || return captured
    source = only(first(graph.input_routes))
    source isa FG.ExternalInput && !(source in graph.output_routes) &&
        !any(routes -> source in routes, Base.tail(graph.input_routes)) || return captured
    ext = Base.get_extension(FilterGraphAlgorithms, :FilterGraphAlgorithmsCUDAExt)
    isnothing(ext) && return captured
    isdefined(ext, :_enqueue_shape_column!) || return captured
    shape, mirror = nodes[1].adapter, nodes[2].adapter
    shape isa ext.VdmShapeOffset && mirror isa ext.VdmToPdm &&
        shape.zero_active && shape.publish! === nothing &&
        FilterGraphAlgorithms.preserves_inputs(shape) &&
        length(shape.candidate_output) >= 2 && shape.requested === only(values(inputs)) &&
        shape.frame_status === status.value && mirror.frame_status === status.value &&
        mirror.input === shape.output && mirror.full_vdm === mirror.output &&
        mirror.complete_vdm isa ext.CUBLASProjection &&
        mirror.project_pdm isa ext.IdentityProjection{Nothing} &&
        max(length(shape.output), length(shape.current_offset), length(mirror.output)) <= 512 &&
        CUDA.CUDACore.math_mode() === CUDA.PEDANTIC_MATH || return captured
    # With the staging bound the exact nonzero products are within
    # [2^-120, 2^120]. Check the adopted coefficients, including subnormals.
    weights = graph.nodes[2].prepared.plan.active_to_full
    all(reinterpret(UInt32, weights)) do bits
        mag = bits & 0x7fffffff
        iszero(mag) || reinterpret(UInt32, 2f0^-80) <= mag <= reinterpret(UInt32, 2f0^80)
    end || return captured
    host = _allocate_captured_host_buffer(context, (element_type=Float32, shape=(2,)))
    # The zero-offset kernel has no need of the private candidate. Reuse
    # its first two words. The node already retains this allocation through
    # a failed preparation drain. Zeroed warmup data selects column one.
    device = @view shape.candidate_output[1:2]
    function enqueue_frame!(_, scheduled)
        ext._enqueue_shape_column!(shape, mirror, device)
        return FG._enqueue_captured_nodes!(Base.tail(Base.tail(scheduled)))
    end
    alternate = FG._capture_warm_and_record(context, status, nodes, feedback;
        enqueue_frame! = _timed_frame(nodes, enqueue_frame!; width=2))
    selection = HostMirrorColumn(alternate, host, device)
    return CUDACapturedExecutable(captured.graph, captured.executable, captured.frame_status,
        captured.host_inputs, captured.feedback, selection, nothing, captured.timeline)
end

FilterGraphs._supports_device_frame(::CUDACapturedContext) = true

function FilterGraphs._with_device_loan(f, context::CUDACapturedContext)
    # The native caller pushed the pool context. Julia task-local state can
    # refer to another device, so check before any context-activating CUDA call
    # and restore the native top of stack even when a replay fails.
    driver = CUDA.CUDACore
    current = Ref{driver.CUcontext}()
    driver.unchecked_cuCtxGetCurrent(current) == driver.CUDA_SUCCESS ||
        error("cannot read the native CUDA context")
    current[] == Base.unsafe_convert(driver.CUcontext, context.runtime_context) ||
        throw(ArgumentError("RDMA pool and capture use different CUDA contexts"))
    try
        return f()
    finally
        driver.unchecked_cuCtxSetCurrent(current[]) == driver.CUDA_SUCCESS ||
            error("cannot restore the native CUDA context")
    end
end

function _loan_stream(context, handle)
    iszero(handle) && throw(ArgumentError("missing RDMA stream"))
    driver = CUDA.CUDACore
    stream = driver.CUstream(handle)
    actual = Ref{driver.CUcontext}()
    driver.cuStreamGetCtx(stream, actual)
    actual[] == Base.unsafe_convert(driver.CUcontext, context.runtime_context) ||
        throw(ArgumentError("RDMA pool and captured graph use different CUDA contexts"))
    return stream
end

function _drain_loan!(context, frame, owner)
    # A later private-stream drain must never release the borrowed stream's
    # quarantine. An indeterminate transfer also forbids resetting this owner.
    if !FilterGraphs._drain_device_loan!(frame, owner)
        context.loan_fault = true
    end
    return nothing
end

# Join all published ports once before the next stage can overwrite them.
function _loan_transfer!(enqueue, context, owner, handle)
    stream = _loan_stream(context, handle)
    GC.@preserve owner try
        enqueue(stream)
        CUDA.CUDACore.cuStreamSynchronize(stream)
    catch
        _drain_loan!(context, FilterGraphs._DeviceFrame(handle, ()), owner)
        rethrow()
    end
    return nothing
end

function _loan_copy!(context, owner, handle, dest, src, bytes)
    _loan_transfer!(context, owner, handle) do stream
        CUDA.CUDACore.cuMemcpyDtoDAsync_v2(dest, src, bytes, stream)
    end
end

function _loan_outputs!(context, owner, frame, buffers, present=nothing)
    _loan_transfer!(context, owner, frame.stream) do stream
        for (name, src) in pairs(buffers)
            if !isnothing(present)
                index = findfirst(==(name), keys(frame.outputs))
                present[index] || continue
            end
            CUDA.CUDACore.cuMemcpyDtoDAsync_v2(_device_pointer(frame.outputs[name]),
                pointer(src), sizeof(src), stream)
        end
    end
end

_device_pointer(address::UInt64) = reinterpret(CUDA.CuPtr{Cvoid}, address)

# Replay the original capture with its fixed addresses. The borrowed stream
# keeps boundary copies ordered without creating an owning CuStream wrapper.
function FilterGraphs._execute_captured_frame!(
        graph::FilterGraphs.PreparedCapturedGraph{<:CUDACapturedContext}, inputs,
        frame::FilterGraphs._DeviceFrame)
    driver = CUDA.CUDACore
    stream = _loan_stream(graph.context, frame.stream)
    # Camera metadata is uploaded by the normal admission path on the owner stream.
    isnothing(graph.camera_metadata) || _synchronize_captured_graph!(graph.context)
    captured = graph.executable
    status = captured.frame_status
    GC.@preserve graph begin
        try
            for name in keys(graph.device_inputs)
                dest = graph.device_inputs[name]
                driver.cuMemcpyDtoDAsync_v2(pointer(dest), reinterpret(CUDA.CuPtr{Cvoid}, inputs[name]),
                    sizeof(dest), stream)
            end
            driver.cuGraphLaunch(captured.executable, stream)
            driver.cuMemcpyDtoHAsync_v2(pointer(status.host), pointer(status.value),
                sizeof(Int32), stream)
            driver.cuStreamSynchronize(stream)
            failure = FilterGraphs._complete_captured_nodes!(graph.nodes, status.host[1], graph.rejection)
            isnothing(failure) || return failure
            for name in keys(frame.outputs)
                src = graph.device_outputs[name]
                driver.cuMemcpyDtoDAsync_v2(reinterpret(CUDA.CuPtr{Cvoid}, frame.outputs[name]),
                    pointer(src), sizeof(src), stream)
            end
            # Finish all reads of graph-owned outputs before releasing the owner.
            driver.cuStreamSynchronize(stream)
        catch
            # The owner stream cannot drain the pool's borrowed stream.
            _drain_loan!(graph.context, frame, graph)
            rethrow()
        end
    end
    return nothing
end

function FilterGraphs._synchronize_captured_graph!(frame::FilterGraphs._DeviceFrame)
    CUDA.CUDACore.cuStreamSynchronize(CUDA.CUDACore.CUstream(frame.stream))
end
