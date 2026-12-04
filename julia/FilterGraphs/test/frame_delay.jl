const FRAME_DELAY_GRAPH = """
filter.graph = {
    nodes = [
        {
            type = ndarray
            name = delay
            label = frame-delay-f32
            config = {
                extent = 2
                delay_frames = 2
                initial_value = -1.0
                input_schema = test.signal.f32/1
                output_schema = test.signal.f32/1
            }
        }
        {
            type = ndarray
            name = gate
            label = test-gate-f32
            config = { extent = 2 }
        }
    ]
    links = [
        { output = "delay:output" input = "gate:input" }
    ]
    inputs = [ "delay:input" ]
    outputs = [ "gate:output" ]
}
"""

function prepare_frame_delay_graph()
    return prepare_graph_text(
        FRAME_DELAY_GRAPH;
        algorithms=(FrameDelayF32, TestGateF32),
    )
end

function frame_delay_graph_allocation_bytes(outputs, graph, inputs, metadata)
    return @allocated process!(outputs, graph, inputs, metadata)
end

@testset "source exposure follows successful local delay adoption" begin
    text = replace(FRAME_DELAY_GRAPH, "delay_frames = 2" =>
        "delay_frames = 2\n                metadata_mode = source-exposure")
    graph = prepare_graph_text(text; algorithms=(FrameDelayF32, TestGateF32))
    outputs = (output=zeros(Float32, 2),)
    camera = ntuple(_ -> UInt8(11), 16)
    first = SampleMetadata(21; timestamp_nanoseconds=5, discontinuity=true,
        acquisition_identity=SampleAcquisitionIdentity(camera, 5, 99),
        exposure_start=SampleExposureStart(101; clock=SAMPLE_CLOCK_MODEL),
        reference_timestamp=SampleReferenceTimestamp(201; duration_nanoseconds=5),
        exposure_duration_nanoseconds=37, trigger_state=SAMPLE_TRIGGER_MIXED,
        chopped_image_kind=ChoppedImageFringed)
    second = SampleMetadata(22; corrupted=true,
        acquisition_identity=SampleAcquisitionIdentity(camera, 6, 0),
        exposure_duration_nanoseconds=19, trigger_state=SAMPLE_TRIGGER_ABSENT)
    third = SampleMetadata(24, 3; timestamp_nanoseconds=29, terminal=true, corrupted=true,
        acquisition_identity=SampleAcquisitionIdentity(camera, 6, 1))
    fourth = SampleMetadata(25; discontinuity=true)

    @test process!(outputs, graph, (input=Float32[1, 10],), (input=first,)) === TestGateRejected
    @test process!(outputs, graph, (input=Float32[2, 20],), (input=second,)) === TestGateRejected
    @test process!(outputs, graph, (input=Float32[3, 30],), (input=third,)) == (output=true,)
    delayed = SampleMetadata(first; sequence=24, offset=3, timestamp_nanoseconds=29,
        terminal=true, discontinuity=false)
    @test outputs.output == Float32[1, 10]
    @test FilterGraphs.output_metadata(graph) == (output=delayed,)

    @test process!(outputs, graph, (input=Float32[NaN, 0],), (input=fourth,)) ===
        FrameDelayNonFiniteInput
    @test outputs.output == Float32[1, 10]
    @test FilterGraphs.output_metadata(graph) == (output=delayed,)
    @test process!(outputs, graph, (input=Float32[4, 40],), (input=fourth,)) == (output=true,)
    @test outputs.output == Float32[2, 20]
    @test FilterGraphs.output_metadata(graph) ==
        (output=SampleMetadata(second; sequence=25, discontinuity=true),)

    inputs = (input=Float32[5, 50],)
    metadata = (input=SampleMetadata(26),)
    process!(outputs, graph, inputs, metadata)
    @test frame_delay_graph_allocation_bytes(outputs, graph, inputs, metadata) == 0
end

@testset "delayed applied command matches its camera acquisition" begin
    function prepare_exposure_delay(delay_frames)
        return prepare_graph_text("""
            filter.graph = {
                nodes = [ { type = ndarray name = delay label = frame-delay-f32
                    config = { extent = 1 delay_frames = $delay_frames initial_value = -1.0
                        input_schema = $APPLIED_MODAL_COMMAND_V1
                        output_schema = $APPLIED_MODAL_COMMAND_V1
                        metadata_mode = source-exposure } } ]
                inputs = [ "delay:input" ]
                outputs = [ "delay:output" ]
            }
            """; algorithms=(FrameDelayF32,))
    end
    graph = prepare_exposure_delay(1)
    delayed = (output=zeros(Float32, 1),)
    command = (command=zeros(Float32, 1),)
    path = joinpath(@__DIR__, "data", "examples", "multirate-exposure", "controller.conf")
    controller = prepare_graph(path; algorithms=(ModalLqgF32,))
    synchronized = FilterGraphs.prepare_synchronized_inputs(controller; match=:acquisition)
    camera = ntuple(_ -> UInt8(23), 16)
    source = SampleAcquisitionIdentity(camera, 3, 5)
    newer = SampleAcquisitionIdentity(camera, 3, 6)
    first = SampleMetadata(60; terminal=true, exposure_duration_nanoseconds=20,
        acquisition_identity=source)
    second = SampleMetadata(61; acquisition_identity=newer)
    inbox = (input=Float32[3],)

    @test process!(delayed, graph, inbox, (input=first,)) == (output=true,)
    @test only(delayed.output) == -1f0
    @test FilterGraphs.output_metadata(graph) == (output=SampleMetadata(60; terminal=true),)
    @test process!(command, synchronized, :applied, delayed.output,
        FilterGraphs.output_metadata(graph).output) == (command=false,)

    # Match across independently numbered publications using the actual camera identity.
    @test process!(command, synchronized, :valid, [true],
        SampleMetadata(100; acquisition_identity=source)) == (command=false,)
    @test process!(command, synchronized, :residual, Float32[7],
        SampleMetadata(200; acquisition_identity=source)) == (command=false,)
    @test process!(delayed, graph, (input=Float32[13],), (input=second,)) == (output=true,)
    @test FilterGraphs.output_metadata(graph) == (output=SampleMetadata(first;
        sequence=61, terminal=false),)
    @test process!(command, synchronized, :applied, delayed.output,
        FilterGraphs.output_metadata(graph).output) == (command=true,)
    @test only(command.command) == -2f0

    @test reset!(graph) === graph
    @test process!(delayed, graph, inbox, (input=second,)) == (output=true,)
    @test only(delayed.output) == -1f0
    @test FilterGraphs.output_metadata(graph) == (output=SampleMetadata(61),)
    @test process!(delayed, graph, inbox) == (output=true,)
    @test only(delayed.output) == 3f0
    @test FilterGraphs.output_metadata(graph) == (output=nothing,)
    @test process!(delayed, graph, inbox, (input=first,)) == (output=true,)
    @test FilterGraphs.output_metadata(graph) == (output=SampleMetadata(60; terminal=true),)

    zero_delay = prepare_exposure_delay(0)
    @test process!(delayed, zero_delay, inbox, (input=first,)) == (output=true,)
    @test delayed.output == inbox.input
    @test FilterGraphs.output_metadata(zero_delay) == (output=first,)
end

@testset "frame delay advances at its local Graph adoption boundary" begin
    graph = prepare_frame_delay_graph()
    workspace = graph.nodes[1].prepared.workspace
    output = fill(71.0f0, 2)
    outputs = (output=output,)

    first_metadata = (input=SampleMetadata(1; timestamp_nanoseconds=10),)
    @test process!(
        outputs,
        graph,
        (input=Float32[1, 10],),
        first_metadata,
    ) === TestGateRejected
    @test output == fill(71.0f0, 2)
    @test frame_delay_head(workspace) == 2

    @test process!(outputs, graph, (input=Float32[2, 20],)) ===
        TestGateRejected
    @test output == fill(71.0f0, 2)
    @test frame_delay_head(workspace) == 1

    third_metadata = (input=SampleMetadata(3; timestamp_nanoseconds=30),)
    @test process!(
        outputs,
        graph,
        (input=Float32[3, 30],),
        third_metadata,
    ) == (output=true,)
    @test output == Float32[1, 10]
    @test FilterGraphs.output_metadata(graph) == (output=third_metadata.input,)
    @test frame_delay_head(workspace) == 2

    history_before = copy(frame_delay_history(workspace))
    fill!(output, 83.0f0)
    @test process!(outputs, graph, (input=Float32[NaN, 0],)) ===
        FrameDelayNonFiniteInput
    @test output == fill(83.0f0, 2)
    @test frame_delay_history(workspace) == history_before
    @test frame_delay_head(workspace) == 2

    @test process!(outputs, graph, (input=Float32[4, 40],)) == (output=true,)
    @test output == Float32[2, 20]

    @test reset!(graph) === graph
    @test frame_delay_head(workspace) == 1
    @test frame_delay_history(workspace) == fill(-1.0f0, 2, 2)

    valid_inputs = (input=Float32[5, 50],)
    process!(outputs, graph, valid_inputs)
    metadata = (input=SampleMetadata(2; timestamp_nanoseconds=20),)
    process!(outputs, graph, valid_inputs, metadata)
    @test frame_delay_graph_allocation_bytes(
        outputs,
        graph,
        valid_inputs,
        metadata,
    ) == 0
end
