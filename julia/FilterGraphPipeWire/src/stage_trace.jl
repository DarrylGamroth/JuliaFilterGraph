# PipeWireAO stage trace v1. One serialized executor publishes complete batches
# into an overwrite ring. The node main loop reads committed batches.
const _STAGE_SLOTS = 16384
const _STAGE_HEADER = 8352
# Two callback-local words after the ring hold PipeWire signal and wake-up.
const _STAGE_BYTES = _STAGE_HEADER + 40 * _STAGE_SLOTS + 16
const _STAGE_WORDS = _STAGE_BYTES ÷ 8

# One mailbox per serialized controller, including hot replacements. A busy
# reader owns the events. The callback must never wait or reuse them.
mutable struct ReplayCollector
    @atomic pending::Bool
    @atomic stop::Bool
    task::Any
    trace::Any
    timer::Any
    invocation::UInt64
    index::Int
    start::UInt64
    finish::UInt64
    code::UInt64
    frame::Union{Nothing,NTuple{5,UInt64}}
end

mutable struct StageTrace{Clock<:Clocks.AbstractNanoClock}
    const clock::Clock
    const monitor::Bool
    recording::Bool
    words::Vector{UInt64}
    invocation::UInt64
    cursor::UInt64
    prefix::Int
    captured_names::Tuple
    first_ns::UInt64
    every::UInt32
    remaining::UInt32
    dropped::UInt64
    collector::Union{Nothing,ReplayCollector}
end

# The node main loop owns the pause flag. Read it once per invocation,
# never between stages of the same frame.
@inline function _trace_paused(trace::StageTrace)
    words = trace.words
    return GC.@preserve words !iszero(unsafe_load(pointer(words, 2), :monotonic))
end

_trace_algorithm(::FilterGraphs.PreparedNode{D}) where {D} =
    String(FilterGraphAlgorithms.algorithm_label(D))
_trace_algorithm(::FilterGraphs.CapturedNode{D}) where {D} =
    String(FilterGraphAlgorithms.algorithm_label(D))

_stage_monitor_enabled() = get(ENV, "PIPEWIREAO_PROFILE_STAGES", "") == "1"

_stage_timing_enabled() = get(ENV, "PIPEWIREAO_TRACE_STAGES", "") == "1" ||
    get(ENV, "PIPEWIREAO_TRACE_GPU", "") in ("1", "algorithms")

@inline FilterGraphs.trace_timestamp_ns(trace::StageTrace) =
    reinterpret(UInt64, Clocks.time_nanos(trace.clock))

function _open_stage_trace(graph, name, enabled=_stage_timing_enabled() || _stage_monitor_enabled();
    clock::Clocks.AbstractNanoClock=Clocks.SystemNanoClock())
    enabled || return nothing
    labels = map(node -> String(node.name), graph.nodes)
    prefix = length(FilterGraphs.execution_plan(graph).fused_nodes)
    return _stage_buffer(name, labels, prefix, map(_trace_algorithm, graph.nodes);
        clock, monitor=_stage_monitor_enabled())
end

function _stage_buffer(name, labels, prefix, algorithms, captured_names=();
    monitor=false, clock::Clocks.AbstractNanoClock=Clocks.SystemNanoClock())
    try
        isdefined(FilterGraphs, :_process_traced_candidate!) ||
            throw(ArgumentError("installed FilterGraphs lacks stage tracing support"))
        names = (String(name), labels...)
        length(labels) <= 64 && all(s -> 0 < ncodeunits(s) < 128, names) ||
            throw(ArgumentError("stage trace exceeds the v1 dictionary bounds"))
        words = Vector{UInt64}(undef, _STAGE_WORDS + (monitor ? 65 : 0))
        fill!(words, 0)
        words[1] = 3 # SPA_PROFILER_TIMING_JULIA
        words[2] = UInt64(monitor)
        words[3] = length(labels)
        bytes = reinterpret(UInt8, words)
        for (i, label) in pairs(names)
            base = 33 + (i - 1) * 128
            copyto!(bytes, base, codeunits(label), 1, ncodeunits(label))
            # Optional second C string in the zero-filled v1 dictionary slot.
            extra = i == 1 ? (prefix == 0 ? "" : "fused=$prefix") : algorithms[i - 1]
            # Histogram packets carry the owner slot but no stage dictionary.
            if monitor && i == 1 && prefix > 0
                group = join(labels[1:prefix], '\0')
                if ncodeunits(label) + ncodeunits(extra) + ncodeunits(group) + 3 <= 128
                    extra = string(extra, '\0', group)
                end
            end
            offset = ncodeunits(label) + 1
            if !isempty(extra) && offset + ncodeunits(extra) < 128
                copyto!(bytes, base + offset, codeunits(extra), 1, ncodeunits(extra))
            end
        end
        trace = StageTrace{typeof(clock)}(
            clock, monitor, true, words, 0, 0, prefix, captured_names, 0, 1, 0, 0, nothing)
        finalizer(_retire_stage_trace!, trace)
        return trace
    catch err
        @warn "Stage tracing unavailable" exception=err
        return nothing
    end
end

_close_stage_trace!(::Nothing) = nothing
function _close_stage_trace!(trace::StageTrace)
    collector = trace.collector
    if !isnothing(collector)
        @atomic :release collector.stop = true
        wait(collector.task)
        if !iszero(trace.dropped)
            @warn "GPU timing samples skipped while the reader was busy" dropped=trace.dropped
        end
    end
    _retire_stage_trace!(trace)
end

function _retire_stage_trace!(trace::StageTrace)
    if !isnothing(trace.collector)
        collector = trace.collector
        @atomic :release collector.stop = true
    end
    return nothing
end

@inline function FilterGraphs.record_stage_span!(trace::StageTrace, index, start_ns, end_ns, status, fused)
    if fused && index <= trace.prefix
        index == 1 && (trace.first_ns = start_ns)
        index < trace.prefix && status === :complete && return nothing
        index = 0
        start_ns = trace.first_ns
    end
    code = status === :complete ? 0 : status === :deferred ? 1 :
           status === :skipped ? 5 : status === :aborted ? 6 : 2
    if trace.monitor && code == 0 && 0 < start_ns <= end_ns
        @inbounds trace.words[_STAGE_WORDS + 1 + index] = end_ns - start_ns + UInt64(1)
    end
    trace.recording || return nothing
    return _stage_record!(trace, index, start_ns, end_ns, code)
end

@inline function _stage_record!(trace, index, start_ns, end_ns, code, invocation=trace.invocation)
    offset = _STAGE_HEADER ÷ 8 + 5 * Int(trace.cursor % UInt64(_STAGE_SLOTS))
    words = trace.words
    GC.@preserve words begin
        unsafe_store!(pointer(words, offset + 1), UInt64(invocation), :release)
        unsafe_store!(pointer(words, offset + 2), UInt64(index), :release)
        unsafe_store!(pointer(words, offset + 3), UInt64(start_ns), :release)
        unsafe_store!(pointer(words, offset + 4), UInt64(end_ns), :release)
        unsafe_store!(pointer(words, offset + 5), UInt64(code), :release)
    end
    trace.cursor += UInt64(1)
    return nothing
end

@inline function _stage_candidate!(::Nothing, outputs, graph, inputs, metadata)
    return FilterGraphs._process_candidate_admitted!(outputs, graph, inputs, metadata)
end

# Feedback inputs have no acquisition. A join with several sources has no
# unique frame and must stay in the independent controller trace.
@inline function _trace_frame(trace, metadata)
    frame = nothing
    for sample in values(metadata)
        sample isa FilterGraphAlgorithms.AdmittedSampleMetadata || continue
        sample.present || continue
        isnothing(frame) || return nothing
        value = sample.value
        value.has_timestamp && value.timestamp_nanoseconds > 0 || return nothing
        value.has_acquisition_identity || return nothing
        identity = value.acquisition_identity
        identity.sequence == value.sequence || return nothing
        words = trace.words
        frame = (value.sequence, UInt64(value.timestamp_nanoseconds), identity.generation,
            words[_STAGE_WORDS - 1], words[_STAGE_WORDS])
    end
    return frame
end

@inline function _record_trace_frame!(trace, frame, invocation)
    if !isnothing(frame)
        _stage_record!(trace, frame[1], frame[2], frame[3], 9, invocation)
        if 0 < frame[4] <= frame[5]
            _stage_record!(trace, 0, frame[4], frame[5], 10, invocation)
        end
    end
    return nothing
end

@inline function _stage_candidate!(trace::StageTrace, outputs, graph, inputs, metadata)
    trace.recording = !_trace_paused(trace)
    if !trace.recording && !trace.monitor
        return _stage_candidate!(nothing, outputs, graph, inputs, metadata)
    end
    trace.invocation += UInt64(1)
    trace.recording && _record_trace_frame!(trace, _trace_frame(trace, metadata), trace.invocation)
    try
        return FilterGraphs._process_traced_candidate!(trace, outputs, graph, inputs, metadata)
    catch
        FilterGraphs.record_stage_span!(trace, 0, UInt64(0), UInt64(0), :aborted, false)
        rethrow()
    finally
        if trace.recording
            words = trace.words
            GC.@preserve words unsafe_store!(pointer(words, 4), trace.cursor, :release)
        end
    end
end

# Keep the original call signature for uninstrumented join owners.
_candidate_options(::Nothing) = ()
_candidate_options(trace::StageTrace) = (Base.Fix1(_stage_candidate!, trace),)

# A captured graph is a single dispatch, including any fused operations.
function _captured_trace(graph, name, enabled=_stage_timing_enabled();
    clock::Clocks.AbstractNanoClock=Clocks.SystemNanoClock())
    enabled || return nothing
    labels = map(String, graph.node_names)
    if length(labels) > 63 || any(s -> ncodeunits(s) >= 128, labels)
        return _stage_buffer(name, ("Captured graph",), 0, ("",); clock)
    end
    return _stage_buffer(name, ("Captured graph", labels...), 0,
        ("captured", map(_trace_algorithm, graph.nodes)...), graph.node_names; clock)
end

function _replay_timer(graph, trace)
    isnothing(trace) && return nothing
    get(ENV, "PIPEWIREAO_TRACE_GPU", "") in ("1", "algorithms") || return nothing
    timer = FilterGraphs._prepare_replay_timer(graph.context)
    isnothing(timer) && return nothing
    trace.every = FilterGraphs._gpu_sample_period()
    if get(ENV, "PIPEWIREAO_TRACE_GPU_ASYNC", "") == "1"
        # Compile the worker's two dynamically dispatched calls before activation.
        precompile(FilterGraphs._collect_replay!, (typeof(timer),))
        precompile(_publish_replay!, (typeof(trace), typeof(timer), UInt64, Int, UInt64, UInt64, UInt64))
        trace.collector = _start_collector()
    end
    return timer
end

@inline function _captured_candidate!(::Nothing, timer, outputs, graph, inputs, metadata, index=1)
    return FilterGraphs._process_captured_admitted!(
        outputs, graph, inputs, metadata, graph.result_types,
    )
end

function _start_collector()
    ids = FilterGraphs.ThreadPinning.threadids(; threadpool=:default)
    length(ids) >= 2 || throw(ArgumentError(
        "asynchronous GPU tracing needs a monitor thread (use --threads=2,0)",
    ))
    collector = ReplayCollector(false, false, nothing, nothing, nothing, 0, 0, 0, 0, 0, nothing)
    collector.task = FilterGraphs.ThreadPinning.@spawnat ids[2] _collect_samples!(collector)
    return collector
end

function _collect_samples!(collector)
    while true
        if @atomic :acquire collector.pending
            try
                _finish_sample!(collector)
            catch err
                @warn "GPU sample unavailable" exception=err maxlog=1
            finally
                collector.timer = nothing
                collector.trace = nothing
                @atomic :release collector.pending = false
            end
        elseif @atomic :acquire collector.stop
            # Close can follow publication between the two loads above.
            (@atomic :acquire collector.pending) || return
        else
            deployment_sleep(0.0005)
            continue
        end
        yield()
    end
end

@noinline function _finish_sample!(slot)
    timer = slot.timer
    if iszero(slot.code) && !isnothing(timer)
        FilterGraphs._collect_replay!(timer)
    end
    _publish_replay!(slot.trace, timer, slot.invocation, slot.index,
        slot.start, slot.finish, slot.code, slot.frame)
    return nothing
end

@inline function _publish_replay!(trace, timer, invocation, index, start, finish, code,
        frame=nothing)
    _record_trace_frame!(trace, frame, invocation)
    if iszero(code) && !isnothing(timer) && !isnothing(timer.elapsed_ns)
        code = (timer.elapsed_ns << 8) | UInt64(7)
    end
    _stage_record!(trace, index, start, finish, code, invocation)
    # Tag 8 contains the last inclusive dictionary slot.
    if code & 0xff == 7 && index == 1 && !isempty(trace.captured_names)
        timeline = timer.timeline
        if !isnothing(timeline)
            for span in timeline.spans
                _stage_record!(trace, span.first + 1, timeline.offsets[span.start],
                    timeline.offsets[span.stop], ((span.last + 1) << 8) | 8, invocation)
            end
        end
    end
    words = trace.words
    GC.@preserve words unsafe_store!(pointer(words, 4), trace.cursor, :release)
    return nothing
end

@inline function _captured_candidate!(trace::StageTrace, timer, outputs, graph, inputs, metadata, index=1)
    if _trace_paused(trace)
        return _captured_candidate!(nothing, nothing, outputs, graph, inputs, metadata)
    end
    trace.invocation += UInt64(1)
    collector = trace.collector
    if !iszero(trace.remaining)
        trace.remaining -= UInt32(1)
        return _captured_candidate!(nothing, nothing, outputs, graph, inputs, metadata)
    end
    trace.remaining = trace.every - UInt32(1)
    if !isnothing(collector) && (@atomic :acquire collector.pending)
        trace.dropped += UInt64(1)
        return _captured_candidate!(nothing, nothing, outputs, graph, inputs, metadata)
    end
    isnothing(timer) || (timer.deferred = !isnothing(collector))
    frame = _trace_frame(trace, metadata)
    start = FilterGraphs.trace_timestamp_ns(trace)
    code = UInt64(6)
    try
        result = FilterGraphs._process_captured_admitted!(
            outputs, graph, inputs, metadata, graph.result_types, timer,
        )
        code = result isa Enum ? UInt64(2) : UInt64(0)
        return result
    finally
        finish = FilterGraphs.trace_timestamp_ns(trace)
        if isnothing(collector)
            _publish_replay!(trace, timer, trace.invocation, index, start, finish, code, frame)
        else
            collector.trace = trace
            collector.timer = timer
            collector.invocation = trace.invocation
            collector.index = index
            collector.start = start
            collector.finish = finish
            collector.code = code
            collector.frame = frame
            @atomic :release collector.pending = true
        end
    end
end
