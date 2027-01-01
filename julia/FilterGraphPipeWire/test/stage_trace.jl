import Clocks

@testset "Frame and scheduling markers survive asynchronous replay" begin
    algorithms = FilterGraphPipeWire.FilterGraphAlgorithms
    identity = algorithms.SampleAcquisitionIdentity(ntuple(_ -> UInt8(1), 16), 7, 9)
    sample = algorithms.SampleMetadata(9; timestamp_nanoseconds=100, acquisition_identity=identity)
    admitted = algorithms.AdmittedSampleMetadata(true, sample)
    trace = FilterGraphPipeWire._open_stage_trace(prepared_leaky_graph(), "test.frame", true)
    try
        trace.words[end - 1:end] .= (110, 120)
        frame = FilterGraphPipeWire._trace_frame(trace, (raw=admitted,))
        @test isnothing(FilterGraphPipeWire._trace_frame(trace, (left=admitted, right=admitted)))
        trace.words[end - 1:end] .= 0
        FilterGraphPipeWire._publish_replay!(trace, nothing, 42, 1, 130, 140, 0, frame)
        @test trace.words[4] == 3
        @test trace.words[1045:1059] == [42, 9, 100, 7, 9, 42, 0, 110, 120, 10, 42, 1, 130, 140, 0]
    finally
        FilterGraphPipeWire._close_stage_trace!(trace)
    end
end

struct StageTestClock <: Clocks.AbstractNanoClock
    cache::Clocks.CachedNanoClock
end

function Clocks.time_nanos(clock::StageTestClock)
    tick = Clocks.time_nanos(clock.cache)
    Clocks.advance!(clock.cache, Int64(37))
    return tick
end

@testset "Injected stage clock" begin
    graph = prepared_leaky_graph()
    clock = StageTestClock(Clocks.CachedNanoClock(100))
    trace = FilterGraphPipeWire._open_stage_trace(graph, "test.clock", true; clock)
    try
        FilterGraphPipeWire._stage_candidate!(trace, (output=zeros(Float32, 8),),
            graph, (input=ones(Float32, 8),), graph.default_input_metadata)
        @test trace.words[1047:1048] == [100, 137]
        @test Clocks.time_nanos(clock.cache) == 174
    finally
        FilterGraphPipeWire._close_stage_trace!(trace)
    end
end

@testset "Opt-in CPU stage trace" begin
    graph = prepared_leaky_graph()
    inputs = (input=ones(Float32, 8),)
    outputs = (output=zeros(Float32, 8),)
    metadata = graph.default_input_metadata
    @test FilterGraphPipeWire._open_stage_trace(graph, "test.graph", false) === nothing

    trace = FilterGraphPipeWire._open_stage_trace(graph, "test.graph", true)
    @test trace !== nothing
    candidate! = FilterGraphPipeWire._stage_candidate!
    @test candidate!(trace, outputs, graph, inputs, metadata).terminal
    @test outputs.output == fill(2.0f0, 8)
    @test (@allocated candidate!(trace, outputs, graph, inputs, metadata)) == 0
    @test outputs.output == fill(3.0f0, 8)
    let io = IOBuffer(reinterpret(UInt8, trace.words))
        @test read(io, UInt64) == 3
        @test read(io, UInt64) == 0
        @test read(io, UInt64) == 1
        @test read(io, UInt64) == 2
        @test readuntil(io, '\0') == "test.graph"
        seek(io, 160)
        @test readuntil(io, '\0') == "integrate"
        @test readuntil(io, '\0') == "leaky-integrator-f32"
        seek(io, 8352)
        for i in 1:2
            @test read(io, UInt64) == i
            @test read(io, UInt64) == 1
            start_ns = read(io, UInt64)
            @test 0 < start_ns <= read(io, UInt64)
            @test read(io, UInt64) == 0
        end
    end
    trace.words[2] = 1
    @test (@allocated candidate!(trace, outputs, graph, inputs, metadata)) == 0
    @test outputs.output == fill(3.5f0, 8)
    @test trace.words[4] == 2
    trace.words[2] = 0
    @test_throws MethodError candidate!(trace, outputs, graph, (), metadata)
    @test trace.words[4] == 3
    @test trace.words[1059] == 6
    FilterGraphPipeWire._close_stage_trace!(trace)
end

@testset "CPU stage order and invocation identity" begin
    graph = prepare_graph(
        joinpath(@__DIR__, "data", "captured-controller-feedback.conf");
        algorithms=algorithms(),
    )
    inputs = (left=Float32[1], right=Float32[2])
    outputs = (command=zeros(Float32, 1), next=zeros(Float32, 1))
    trace = FilterGraphPipeWire._open_stage_trace(graph, "test.chain", true)
    try
        for _ in 1:2
            result = FilterGraphPipeWire._stage_candidate!(
                trace, outputs, graph, inputs, graph.default_input_metadata,
            )
            @test result.terminal
            @test (only(outputs.command), only(outputs.next)) == (6, 3)
        end
        @test trace.words[4] == 6
        events = reshape(trace.words[1045:1074], 5, 6)
        @test events[1, :] == [1, 1, 1, 2, 2, 2]
        @test events[2, :] == [1, 2, 3, 1, 2, 3]
        @test issorted(vec(events[3:4, :]))
        @test all(iszero, events[5, :])
    finally
        FilterGraphPipeWire._close_stage_trace!(trace)
    end
end

@testset "Stage histograms preserve the optional frame trace" begin
    graph = prepared_leaky_graph()
    clock = StageTestClock(Clocks.CachedNanoClock(100))
    trace = withenv("PIPEWIREAO_PROFILE_STAGES" => "1") do
        FilterGraphPipeWire._open_stage_trace(graph, "test.histogram"; clock)
    end
    try
        candidate! = FilterGraphPipeWire._stage_candidate!
        inputs = (input=ones(Float32, 8),)
        outputs = (output=zeros(Float32, 8),)
        metadata = graph.default_input_metadata
        slot = FilterGraphPipeWire._STAGE_WORDS + 2
        @test trace.monitor && trace.words[2] == 1
        @test candidate!(trace, outputs, graph, inputs, metadata).terminal
        @test trace.words[slot] == 38 # 37 ns, encoded as duration + 1
        @test trace.words[4] == 0
        trace.words[slot] = 0
        @test (@allocated candidate!(trace, outputs, graph, inputs, metadata)) == 0
        @test trace.words[slot] == 38
        trace.words[slot] = 0
        trace.words[2] = 0
        @test candidate!(trace, outputs, graph, inputs, metadata).terminal
        @test trace.words[4] == 1
        @test trace.words[slot] == 38
        @test trace.words[1048] - trace.words[1047] == 37
    finally
        FilterGraphPipeWire._close_stage_trace!(trace)
    end
end

@testset "Fused prefix has one named histogram" begin
    trace = FilterGraphPipeWire._stage_buffer(
        "controller", ("calibration", "centroiding"), 2, ("a", "b"); monitor=true,
    )
    try
        header = split(String(reinterpret(UInt8, trace.words[5:20])), '\0')
        @test header[1:4] == ["controller", "fused=2", "calibration", "centroiding"]
        FilterGraphs.record_stage_span!(trace, 1, UInt64(10), UInt64(20), :complete, true)
        FilterGraphs.record_stage_span!(trace, 2, UInt64(25), UInt64(60), :complete, true)
        slot = FilterGraphPipeWire._STAGE_WORDS + 1
        @test trace.words[slot:(slot + 2)] == [51, 0, 0]
    finally
        FilterGraphPipeWire._close_stage_trace!(trace)
    end
end
