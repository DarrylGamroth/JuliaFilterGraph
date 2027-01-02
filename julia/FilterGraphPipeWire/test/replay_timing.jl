# Use the CPU capture backend so a delayed timer can be released deterministically.
mutable struct TestReplayTimer
    deferred::Bool
    elapsed_ns::Union{Nothing,UInt64}
    ready::Channel{Nothing}
    timeline::NamedTuple
end

function FilterGraphs._prepare_replay_timer(::PipeWireTestCapturedContext)
    span = (first=1, last=1, start=1, stop=2)
    return TestReplayTimer(false, nothing, Channel{Nothing}(1),
        (spans=(span,), offsets=UInt64[2, 29]))
end

function FilterGraphs._execute_captured_frame!(graph, inputs, outputs, timer::TestReplayTimer)
    result = FilterGraphs._execute_captured_frame!(graph, inputs, outputs)
    timer.deferred || (timer.elapsed_ns = UInt64(37))
    return result
end

function FilterGraphs._collect_replay!(timer::TestReplayTimer)
    take!(timer.ready)
    timer.elapsed_ns = UInt64(37)
    return nothing
end

function replay_sample!(trace, timer, graph, value)
    return FilterGraphPipeWire._captured_candidate!(
        trace, timer, graph.host_outputs, graph, (input=fill(value, 3),),
        graph.default_input_metadata,
    )
end

@testset "Captured stage sampling and rejection" begin
    graph = prepared_captured_pipewire_graph()
    clock = StageTestClock(Clocks.CachedNanoClock(100))
    trace = FilterGraphPipeWire._captured_trace(graph, "test.capture", true; clock)
    try
        withenv("PIPEWIREAO_TRACE_GPU" => "algorithms", "PIPEWIREAO_TRACE_GPU_ASYNC" => "0") do
            for period in ("0", "-1", "4294967296")
                withenv("PIPEWIREAO_TRACE_GPU_EVERY" => period) do
                    @test_throws ArgumentError FilterGraphPipeWire._replay_timer(graph, trace)
                end
            end
            timer = withenv("PIPEWIREAO_TRACE_GPU_EVERY" => "2") do
                FilterGraphPipeWire._replay_timer(graph, trace)
            end
            trace.words[2] = 1
            replay_sample!(trace, timer, graph, 1.0f0)
            @test trace.invocation == trace.words[4] == 0
            trace.words[2] = 0
            replay_sample!(trace, timer, graph, 2.0f0)
            @test trace.words[4] == 2
            @test trace.words[1045:1054] == [1, 1, 100, 137, (37 << 8) | 7,
                                           1, 2, 2, 29, (2 << 8) | 8]
            replay_sample!(trace, timer, graph, 3.0f0)
            @test graph.host_outputs.first == fill(3.0f0, 3)
            @test trace.words[4] == 2
            @test replay_sample!(trace, timer, graph, -1.0f0) == CapturedPipeWireRejected
            @test trace.words[4] == 3
            @test trace.words[1055:1059] == [3, 1, 174, 211, 2]
        end
    finally
        FilterGraphPipeWire._close_stage_trace!(trace)
    end
end

@testset "A pending replay skips timing but still processes the next frame" begin
    if Threads.nthreads(:default) >= 2
        graph = prepared_captured_pipewire_graph()
        trace = FilterGraphPipeWire._captured_trace(graph, "test.pending", true)
        timer = withenv("PIPEWIREAO_TRACE_GPU" => "1", "PIPEWIREAO_TRACE_GPU_ASYNC" => "1",
                "PIPEWIREAO_TRACE_GPU_EVERY" => "1") do
            FilterGraphPipeWire._replay_timer(graph, trace)
        end
        try
            replay_sample!(trace, timer, graph, 1.0f0)
            replay_sample!(trace, timer, graph, 2.0f0)
            @test graph.host_outputs.first == fill(2.0f0, 3)
            @test trace.dropped == 1
            @test trace.words[4] == 0
        finally
            put!(timer.ready, nothing)
            @test_logs (:warn, r"GPU timing samples skipped") FilterGraphPipeWire._close_stage_trace!(trace)
        end
        @test istaskdone(trace.collector.task)
        @test isnothing(trace.collector.timer) && isnothing(trace.collector.trace)
        @test trace.words[4] == 2
        @test trace.words[1045] == trace.words[1050] == 1
    end
end

@testset "Captured timing dictionary limits" begin
    oversized = (node_names=ntuple(i -> Symbol("node", i), 64),)
    trace = FilterGraphPipeWire._captured_trace(oversized, "test.capture", true)
    try
        @test trace.words[3] == 1
        @test isempty(trace.captured_names)
    finally
        FilterGraphPipeWire._close_stage_trace!(trace)
    end
    unavailable = @test_logs (:warn, r"Stage tracing unavailable") FilterGraphPipeWire._captured_trace(
        oversized, repeat("x", 128), true,
    )
    @test isnothing(unavailable)
end

@testset "Captured graph replacement retains the attached trace" begin
    if PipeWireAO.supports_node_timing()
        withenv("PIPEWIREAO_TRACE_STAGES" => "1", "PIPEWIREAO_TRACE_GPU" => nothing) do
            initial = prepared_captured_pipewire_graph()
            node = PipeWireNode(initial; connect=false)
            try
                trace = node.owner.first.stage_trace
                @test node.filter.profile_buffer === trace.words
                replacement = prepare_replacement(node, prepared_captured_pipewire_graph(; scale=2.0f0))
                replace_graph!(node, replacement)
                active = FilterGraphPipeWire._active_captured_owner(node.owner)
                @test active.stage_trace === trace
                @test active.trace_index == 1
            finally
                close(node)
            end
        end
    end
end
