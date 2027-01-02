# CUDA stream capture ordinarily consumes events as dependency edges. External
# event nodes instead refresh their timestamps on every graph launch.
mutable struct AlgorithmTimeline
    sampled::Union{Nothing,Tuple{CUDA.CuGraph,CUDA.CuGraphExec}}
    events::Vector{CUDA.CuEvent}
    offsets::Vector{UInt64}
    spans::Vector{NamedTuple{(:first, :last, :start, :stop),NTuple{4,Int}}}
end

function _algorithm_timeline(nodes)
    get(ENV, "PIPEWIREAO_TRACE_GPU", "") == "algorithms" || return nothing
    1 <= length(nodes) <= 63 || return nothing
    _CAPTURE_SUPPORTS_STREAM && isdefined(CUDA.CUDACore, :cuEventRecordWithFlags) ||
        return nothing
    try
        # At most two distinct events per node, even across parallel branches.
        n = 2 * length(nodes)
        return AlgorithmTimeline(nothing, [CUDA.CuEvent() for _ in 1:n], zeros(UInt64, n), [])
    catch err
        err isa CUDA.CuError || rethrow()
        @warn "CUDA algorithm timing unavailable" exception=err
        return nothing
    end
end

# Record twice against the same buffers without executing a second warmup.
# Only the timed launch may touch the worker's events. The plain executable
# also handles backpressure while the previous sample is still being read.
function _record_replays(record, context, timeline)
    if !isnothing(timeline) && (FilterGraphs._gpu_sample_period() > 1 ||
            get(ENV, "PIPEWIREAO_TRACE_GPU_ASYNC", "") == "1")
        marked = record(timeline)
        timeline.sampled = (marked, _instantiate_cuda_graph(context, marked))
        timeline = nothing
    end
    graph = record(timeline)
    return graph, _instantiate_cuda_graph(context, graph)
end

_next_marker(timeline) = isempty(timeline.spans) ? 1 : last(timeline.spans).stop + 1

function _mark!(timeline, index)
    driver = CUDA.CUDACore
    driver.cuEventRecordWithFlags(
        timeline.events[index], CUDA.stream(), driver.CU_EVENT_RECORD_EXTERNAL,
    )
    return index
end

# Fused prefixes are no-op adapters. Only the consumer launches the work.
function _fused_prefix(adapter)
    ext = Base.get_extension(FilterGraphAlgorithms, :FilterGraphAlgorithmsCUDAExt)
    isnothing(ext) && return false
    isdefined(ext, :FusedSccPixelPreparation) || return false
    return adapter isa ext.FusedSccPixelPreparation ||
        (isdefined(ext, :CapturedChoppedImage) && adapter isa ext.CapturedChoppedImage &&
         adapter.kernel isa ext.FusedSccPixelPreparation)
end

function _enqueue_segment!(timeline, nodes, offset=0; first_call=nothing, width=1)
    isempty(nodes) && return nothing
    if isnothing(timeline)
        if isnothing(first_call)
            return FilterGraphs._enqueue_captured_nodes!(nodes)
        end
        first_call()
        return FilterGraphs._enqueue_captured_nodes!(nodes[width+1:end])
    end
    # Share the boundary between adjacent launches. A new segment gets a
    # fresh start so concurrent branches never acquire a dependency edge.
    spans = timeline.spans
    start = _mark!(timeline, _next_marker(timeline))
    lo = 1
    for i in eachindex(nodes)
        if !isnothing(first_call) && i <= width
            i == width || continue
            first_call()
        else
            adapter = nodes[i].adapter
            FilterGraphAlgorithms.enqueue!(adapter)
            _fused_prefix(adapter) && continue
        end
        stop = _mark!(timeline, start + 1)
        push!(spans, (first=offset + lo, last=offset + i, start=start, stop=stop))
        start = stop
        lo = i + 1
    end
    return nothing
end

function _enqueue_timed_frame!(timeline, status, nodes, enqueue_first!)
    if isnothing(enqueue_first!)
        status.clear!(status.value; ndrange=1)
        # Host-selected pixels were uploaded before the launch.
        if !isempty(nodes) && first(nodes).adapter isa UploadedPixels
            return _enqueue_segment!(timeline, Base.tail(nodes), 1)
        end
        return _enqueue_segment!(timeline, nodes)
    end
    # This specialization publishes the initial status inside the first node.
    first_call = () -> enqueue_first!(status, (first(nodes),))
    return _enqueue_segment!(timeline, nodes; first_call)
end

# Keep warmup free of external graph event nodes.
struct TimedFrame{F}
    enqueue!::F
    timeline::AlgorithmTimeline
    width::Int
end

function (frame::TimedFrame)(status, nodes)
    return something(frame.enqueue!, _enqueue_captured_frame!)(status, nodes)
end

function _record_frame!(frame::TimedFrame, status, nodes)
    if frame.width == 2
        first_call = () -> frame.enqueue!(status, nodes[1:2])
        return _enqueue_segment!(frame.timeline, nodes; first_call, width=2)
    end
    return _enqueue_timed_frame!(frame.timeline, status, nodes, frame.enqueue!)
end

function _timed_frame(nodes, enqueue!; width=1)
    timeline = _algorithm_timeline(nodes)
    return isnothing(timeline) ? enqueue! : TimedFrame(enqueue!, timeline, width)
end

@inline function _event_ns(start, stop)
    driver = CUDA.CUDACore
    ms = Ref{Cfloat}()
    code = if CUDA.driver_version() >= v"12.8"
        driver.unchecked_cuEventElapsedTime_v2(ms, start, stop)
    else
        driver.unchecked_cuEventElapsedTime(ms, start, stop)
    end
    code == driver.CUDA_SUCCESS && 0 <= ms[] <= 10_000 || return nothing
    return round(UInt64, Float64(ms[]) * 1e6)
end

# Only after the existing publication barrier. Offsets on parallel branches
# can overlap. Never expose a mixture of timestamps from different launches.
@inline function _read_timeline!(timeline, start, elapsed)
    isempty(timeline.spans) && return false
    for i in 1:last(timeline.spans).stop
        offset = _event_ns(start, timeline.events[i])
        !isnothing(offset) && offset <= elapsed || return false
        timeline.offsets[i] = offset
    end
    for span in timeline.spans
        timeline.offsets[span.start] <= timeline.offsets[span.stop] || return false
    end
    return true
end
