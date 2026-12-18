const CALLBACK_FEEDBACK_GRAPH = """
filter.graph = {
    nodes = [
        {
            type = ndarray
            name = correction
            label = closed-loop-correction-f32
            config = { state_length = 1 hidden_mode_count = 1 }
            props = {
                gain = 1.0 pole = 0.99
                anti-windup-gain = 0.99 hidden-mode-gain = 0.0
            }
        }
        {
            type = ndarray
            name = projection
            label = controller-to-vdm-f32
            config = { controller_command_count = 1 active_vdm_count = 1 }
        }
        {
            type = ndarray
            name = physical
            label = vdm-to-pdm-f32
            config = { active_vdm_count = 1 full_vdm_count = 1 physical_actuator_count = 1 }
        }
        {
            type = ndarray
            name = command
            label = pdm-command-f32
            config = {
                actuator_count = 1
                command_limits = [-0.8, 0.8]
                slew_limit = null
                initial_current = null
            }
        }
        {
            type = ndarray
            name = feedback-vdm
            label = pdm-feedback-to-vdm-f32
            config = { active_vdm_count = 1 full_vdm_count = 1 physical_actuator_count = 1 }
        }
        {
            type = ndarray
            name = feedback-to-controller
            label = vdm-feedback-to-controller-f32
            config = { controller_command_count = 1 active_vdm_count = 1 }
        }
    ]
    links = [
        { output = "correction:correction" input = "projection:controller-command" }
        { output = "projection:vdm-command" input = "physical:vdm-command" }
        { output = "physical:requested-pdm-command" input = "command:requested" }
        { output = "command:constraint-feedback" input = "feedback-vdm:pdm-constraint-feedback" }
        { output = "feedback-vdm:vdm-constraint-feedback" input = "feedback-to-controller:vdm-constraint-feedback" }
    ]
    inputs = [
        "correction:residual-error"
        "correction:constraint-feedback"
        "correction:shape-to-hidden"
        "correction:hidden-to-shape"
        "projection:controller-to-vdm"
        "physical:active-to-full"
        "physical:vdm-to-pdm"
        "feedback-vdm:full-to-active"
        "feedback-vdm:pdm-to-vdm"
        "feedback-to-controller:vdm-to-controller"
    ]
    outputs = [
        "command:demanded"
        "feedback-to-controller:controller-constraint-feedback"
    ]
}
"""

const CALLBACK_FEEDBACK_PAIR =
    Symbol("constraint-feedback") => Symbol("controller-constraint-feedback")

function prepared_callback_feedback_graph(; extra_output=nothing, graph_text=CALLBACK_FEEDBACK_GRAPH)
    description = extra_output === nothing ? graph_text :
        replace(graph_text, "outputs = [" => "outputs = [\n        \"$extra_output\"")
    graph = prepare_graph_text(description; algorithms=algorithms())
    identity = ones(Float32, 1, 1)
    zero_projection = zeros(Float32, 1, 1)
    replace_parameters!(
        graph,
        Symbol("shape-to-hidden") => zero_projection,
        Symbol("hidden-to-shape") => zero_projection,
        Symbol("controller-to-vdm") => identity,
        Symbol("active-to-full") => identity,
        Symbol("vdm-to-pdm") => identity,
        Symbol("full-to-active") => identity,
        Symbol("pdm-to-vdm") => identity,
        Symbol("vdm-to-controller") => identity,
    )
    return graph
end

@algorithm AdapterProgressiveResidualF32 begin
    label = "adapter-progressive-residual-f32"

    @configuration AdapterProgressiveResidualF32Configuration begin
        extent::Int => graph_rebuild
    end

    ports(configuration) = (
        input(
            :row,
            Float32,
            (1, configuration.extent),
            "test.progressive-controller-row/1";
            sample=:row_sample,
            rate=(2, 1),
        ),
        output(
            :residual_error,
            Float32,
            (configuration.extent,),
            CONTROLLER_RESIDUAL_ERROR_V1;
            name="residual-error",
            metadata_from=:row,
            publication=:conditional,
        ),
    )

    prepare(configuration) = configuration.extent
    process!(_plan) = begin
        (isnothing(row_sample) || !row_sample.terminal) &&
            return AlgorithmProcessDeferred()
        copyto!(residual_error, @view row[1, :])
        return nothing
    end
end

function prepared_progressive_feedback_graph()
    source = """
        {
            type = ndarray
            name = source
            label = adapter-progressive-residual-f32
            config = { extent = 253 }
        }
    """
    configuration = replace(
        CALLBACK_FEEDBACK_GRAPH,
        "nodes = [" => "nodes = [\n$source";
        count=1,
    )
    configuration = replace(
        configuration,
        "links = [" => "links = [\n" *
            "        { output = \"source:residual-error\" " *
            "input = \"correction:residual-error\" }";
        count=1,
    )
    configuration = replace(
        configuration,
        "\"correction:residual-error\"\n        \"correction:constraint-feedback\"" =>
            "\"source:row\"\n        \"correction:constraint-feedback\"",
    )
    for (old, new) in (
        "state_length = 1" => "state_length = 253",
        "controller_command_count = 1" => "controller_command_count = 253",
        "active_vdm_count = 1" => "active_vdm_count = 253",
        "full_vdm_count = 1" => "full_vdm_count = 253",
        "physical_actuator_count = 1" => "physical_actuator_count = 277",
        "active_vdm_count = 1" => "active_vdm_count = 253",
        "actuator_count = 1" => "actuator_count = 277",
    )
        configuration = replace(configuration, old => new)
    end
    graph = prepare_graph_text(
        configuration;
        algorithms=(AdapterProgressiveResidualF32, algorithms()...),
    )
    identity = zeros(Float32, 253, 253)
    to_physical = zeros(Float32, 277, 253)
    from_physical = zeros(Float32, 253, 277)
    for index in 1:253
        identity[index, index] = 1.0f0
        to_physical[index, index] = 1.0f0
        from_physical[index, index] = 1.0f0
    end
    replace_parameters!(
        graph,
        Symbol("shape-to-hidden") => zeros(Float32, 1, 253),
        Symbol("hidden-to-shape") => zeros(Float32, 253, 1),
        Symbol("controller-to-vdm") => identity,
        Symbol("active-to-full") => identity,
        Symbol("vdm-to-pdm") => to_physical,
        Symbol("full-to-active") => identity,
        Symbol("pdm-to-vdm") => from_physical,
        Symbol("vdm-to-controller") => identity,
    )
    return graph
end

function progressive_feedback_buffer(row, sequence::Integer, terminal::Bool)
    header = BufferHeader(
        terminal ? SPA.META_HEADER_FLAG_MARKER : UInt32(0),
        UInt32(terminal ? 1 : 0),
        Int64(sequence),
        Int64(0),
        UInt64(sequence),
    )
    return native_callback_buffer(row; header, acquisition_sequence=UInt64(sequence))
end

function process_progressive_feedback!(node, row, demanded, input_storage, output_storage)
    callback = node.filter.callbacks.on_process
    GC.@preserve row demanded input_storage output_storage begin
        inputs = NdArrayFilterBuffers{false}(
            Ptr{Cvoid}(pointer(input_storage)), UInt32(1),
        )
        outputs = NdArrayFilterBuffers{true}(
            Ptr{Cvoid}(pointer(output_storage)), UInt32(1),
        )
        callback(node.filter, inputs, outputs)
    end
    return nothing
end

@testset "253-mode progressive feedback completes row blocks without allocation" begin
    graph = prepared_progressive_feedback_graph()
    node = PipeWireNode(
        graph; rate=1000//1, boundary_layout=RowMajorLayout(),
        connect=false, feedback=CALLBACK_FEEDBACK_PAIR,
    )
    owner = node.owner
    bridge = owner.feedback
    @test keys(bridge.public_input_bindings) == (:row,)
    @test keys(bridge.public_output_bindings) == (:demanded,)
    FilterGraphPipeWire._prepare_owner(owner)

    row = zeros(Float32, 253)
    demanded = zeros(Float32, 277)
    output_storage = native_callback_buffer(
        demanded; header_available=true, properties_available=true,
    )
    first(sequence) = progressive_feedback_buffer(row, sequence, false)
    terminal(sequence) = progressive_feedback_buffer(row, sequence, true)
    unavailable = PipeWireAO.LibPipeWire.PW_NDARRAY_FILTER_BUFFER_FLAG_OUTPUT_UNAVAILABLE

    row[1] = 2.0f0
    first_zero = first(0)
    terminal_zero = terminal(0)
    GC.@preserve first_zero terminal_zero begin
        set_exposure_timing!(NdArrayFilterBuffer{true}(Ptr{Cvoid}(pointer(first_zero))),ExposureTiming(;duration_nanoseconds=100))
        set_exposure_timing!(NdArrayFilterBuffer{true}(Ptr{Cvoid}(pointer(terminal_zero))),ExposureTiming(;duration_nanoseconds=100))
    end
    @test native_callback_acquisition(first_zero) == native_callback_acquisition(terminal_zero)
    process_progressive_feedback!(node, row, demanded, first_zero, output_storage)
    @test !iszero(native_callback_flags(output_storage) & unavailable)
    @test iszero(native_callback_metadata_valid(output_storage))
    process_progressive_feedback!(node, row, demanded, terminal_zero, output_storage)
    @test demanded[1] ≈ 0.8f0 atol=2.0f-7
    @test native_callback_acquisition(output_storage) == native_callback_acquisition(terminal_zero)
    @test bridge.slot[1] ≈ 1.2f0 atol=2.0f-6

    row[1] = 0.0f0
    process_progressive_feedback!(node, row, demanded, first(2), output_storage)
    terminal_two = terminal(2)
    process_progressive_feedback!(node, row, demanded, terminal_two, output_storage)
    @test demanded[1] ≈ 0.8f0 atol=2.0f-6
    @test native_callback_acquisition(output_storage) == native_callback_acquisition(terminal_two)
    @test bridge.slot[1] ≈ 0.00388f0 atol=2.0f-5

    process_progressive_feedback!(node, row, demanded, first(3), output_storage)
    process_progressive_feedback!(node, row, demanded, terminal(3), output_storage)
    @test demanded[1] ≈ 0.792038f0 atol=2.0f-5
    first_four = first(4)
    terminal_four = terminal(4)
    @test @allocated(process_progressive_feedback!(
        node, row, demanded, first_four, output_storage,
    )) == 0
    @test @allocated(process_progressive_feedback!(
        node, row, demanded, terminal_four, output_storage,
    )) == 0
    close(node)
end

@testset "PipeWire owner delays clipped feedback by one successful sample" begin
    graph = prepared_callback_feedback_graph()
    @test_throws ArgumentError FilterGraphPipeWire.PreparedFeedbackBridge(
        graph, Symbol("shape-to-hidden"), Symbol("controller-constraint-feedback"), nothing,
    )
    @test_throws ArgumentError FilterGraphPipeWire.PreparedFeedbackBridge(
        graph, Symbol("constraint-feedback"), :missing, nothing,
    )
    @test_throws ArgumentError FilterGraphPipeWire.PreparedFeedbackBridge(
        graph, Symbol("constraint-feedback"), :demanded, nothing,
    )
    node = PipeWireNode(
        graph; rate=1000//1, connect=false, feedback=CALLBACK_FEEDBACK_PAIR,
    )
    owner = node.owner
    bridge = owner.feedback
    @test keys(bridge.public_input_bindings) == (Symbol("residual-error"),)
    @test keys(bridge.public_output_bindings) == (:demanded,)
    @test bridge.output_metadata_source_inputs == (1,)
    reordered = prepare_graph_text(
        replace(
            CALLBACK_FEEDBACK_GRAPH,
            "\"correction:residual-error\"\n        \"correction:constraint-feedback\"" =>
                "\"correction:constraint-feedback\"\n        \"correction:residual-error\"",
        );
        algorithms=algorithms(),
    )
    reordered_bridge = FilterGraphPipeWire.PreparedFeedbackBridge(
        reordered, Symbol("constraint-feedback"), Symbol("controller-constraint-feedback"), nothing,
    )
    @test FilterGraphs.output_metadata_source_inputs(reordered)[1] == 2
    @test reordered_bridge.output_metadata_source_inputs == (1,)
    @test only(bridge.slot) == 0.0f0
    FilterGraphPipeWire._prepare_owner(owner)
    @test only(bridge.slot) == 0.0f0

    residual = Float32[2]
    demanded = zeros(Float32, 1)
    native_inputs = native_callback_buffer(residual;
        header=BufferHeader(UInt32(0), UInt32(0), Int64(0), Int64(0), UInt64(37)),
        acquisition_sequence=UInt64(37))
    native_outputs = native_callback_buffer(
        demanded; header_available=true, properties_available=true,
    )
    callback = node.filter.callbacks.on_process
    function process_one!()
        GC.@preserve residual demanded native_inputs native_outputs begin
            inputs = NdArrayFilterBuffers{false}(
                Ptr{Cvoid}(pointer(native_inputs)), UInt32(1),
            )
            outputs = NdArrayFilterBuffers{true}(
                Ptr{Cvoid}(pointer(native_outputs)), UInt32(1),
            )
            callback(node.filter, inputs, outputs)
        end
        return demanded[1]
    end
    @test process_one!() ≈ 0.8f0 atol=2.0f-7
    @test native_callback_acquisition(native_outputs) == native_callback_acquisition(native_inputs)
    @test metadata_record(first(native_outputs.metadata),UInt32(SPA.META_EXPOSURE_TIMING)) !== nothing
    @test bridge.slot[1] ≈ 1.2f0 atol=2.0f-7
    residual[1] = 0.0f0
    @test process_one!() ≈ 0.8f0 atol=2.0f-7
    @test bridge.slot[1] ≈ 0.00388f0 atol=2.0f-6
    @test process_one!() ≈ 0.792038f0 atol=2.0f-5
    @test bridge.slot[1] ≈ 0.0f0 atol=2.0f-7
    @test @allocated(process_one!()) == 0

    residual[1] = NaN32
    @test_throws InvalidStateException process_one!()
    @test bridge.failed
    old_slot = only(bridge.slot)
    residual[1] = 0.0f0
    @test_throws InvalidStateException process_one!()
    @test only(bridge.slot) == old_slot
    @test node.filter.callbacks.on_reset(node.filter) === graph
    @test !bridge.failed
    @test only(bridge.slot) == 0.0f0
    residual[1] = 2.0f0
    @test process_one!() ≈ 0.8f0 atol=2.0f-7
    close(node)
end

function prepared_pupil_feedback_graph(; stateful_prefix=false)
    prefix = stateful_prefix ? """
        { type = ndarray name = history label = leaky-integrator-f32
          config = { extent = 1 initial_state = 0.0
                     input_schema = $CONTROLLER_RESIDUAL_ERROR_V1
                     output_schema = $CONTROLLER_RESIDUAL_ERROR_V1 }
          props = { gain = 1.0 pole = 0.5 } }
        """ : ""
    nodes = """
        $prefix
        { type = ndarray name = calibrate label = pixel-calibration-u16-f32
          config = { image_size = [1 4] initial_flat = null initial_background = null } }
        { type = ndarray name = pupil label = pyramid-pupil-image-f32
          config = { image_size = [1 4] pupil_size = [1 1]
                     pupil_origins = [[0 0] [0 1] [0 2] [0 3]]
                     pupil_mask = null parallel_sum = true minimum_mean_pupil_intensity = 1.0 } }
        { type = ndarray name = reconstruct label = dense-vector-reconstructor-f32
          config = { output_count = 1 input_count = 4
                     input_schema = pipewireao/pyramid-reconstruction-pixels-f32/1
                     reconstructor_schema = pipewireao/pwfs-reconstructor-f32/1
                     initial_reconstructor = [1.0 0.0 0.0 0.0]
                     output_schema = $CONTROLLER_RESIDUAL_ERROR_V1 } }
        """
    links = """
        { output = "calibrate:calibrated" input = "pupil:image" }
        { output = "pupil:reconstruction-pixels" input = "reconstruct:ordered-input" }
        { output = "reconstruct:output" input = "correction:residual-error" }
        """
    history_input = stateful_prefix ? "\"history:input\"" : ""
    graph_text = replace(CALLBACK_FEEDBACK_GRAPH,
        "nodes = [" => "nodes = [\n$nodes",
        "links = [" => "links = [\n$links",
        "\"correction:residual-error\"" => "\"calibrate:raw\" $history_input",
    )
    return prepared_callback_feedback_graph(; graph_text)
end

function process_pupil_feedback!(node, raw, demanded, sequence; history=nothing)
    header = BufferHeader(UInt32(0), UInt32(0), Int64(sequence), Int64(0), UInt64(sequence))
    native_inputs = native_callback_buffer(raw; header, acquisition_sequence=UInt64(sequence))
    if history !== nothing
        native_inputs = vcat(native_inputs, native_callback_buffer(history; header, acquisition_sequence=UInt64(sequence)))
    end
    native_outputs = native_callback_buffer(demanded; header_available=true, properties_available=true)
    GC.@preserve raw history demanded native_inputs native_outputs begin
        inputs = NdArrayFilterBuffers{false}(Ptr{Cvoid}(pointer(native_inputs)), UInt32(length(native_inputs)))
        outputs = NdArrayFilterBuffers{true}(Ptr{Cvoid}(pointer(native_outputs)), UInt32(length(native_outputs)))
        node.filter.callbacks.on_process(node.filter, inputs, outputs)
    end
    return native_outputs
end

@testset "PipeWire feedback retains the last accepted frame on insufficient pupil flux" begin
    graph = prepared_pupil_feedback_graph()
    node = PipeWireNode(graph; connect=false, feedback=CALLBACK_FEEDBACK_PAIR)
    reference = PipeWireNode(prepared_pupil_feedback_graph(); connect=false, feedback=CALLBACK_FEEDBACK_PAIR)
    try
        FilterGraphPipeWire._prepare_owner(node.owner)
        FilterGraphPipeWire._prepare_owner(reference.owner)
        actual, expected = zeros(Float32, 1), zeros(Float32, 1)
        bridge = node.owner.feedback
        reference_bridge = reference.owner.feedback
        unavailable = PipeWireAO.LibPipeWire.PW_NDARRAY_FILTER_BUFFER_FLAG_OUTPUT_UNAVAILABLE
        for (sequence, level) in ((1, 2), (2, 8), (3, 1), (4, 2))
            raw = fill(UInt16(level), 4)
            native = process_pupil_feedback!(node, raw, actual, sequence)
            if sequence == 3
                @test !iszero(native_callback_flags(native) & unavailable)
                @test FilterGraphs.rejection_context(graph).reason === PyramidPixelImageInsufficientFlux
                @test pyramid_normalization_gain(graph.nodes[2].prepared.workspace) === 0.125f0
                @test !bridge.failed
            else
                process_pupil_feedback!(reference, raw, expected, sequence)
                @test iszero(native_callback_flags(native) & unavailable)
            end
            @test actual == expected
            @test bridge.slot == reference_bridge.slot
            if sequence == 2
                @test only(bridge.slot) > 0f0
            end
        end
    finally
        close(node)
        close(reference)
    end
end

@testset "Insufficient pupil flux still requires feedback reset after prior history commits" begin
    graph = prepared_pupil_feedback_graph(; stateful_prefix=true)
    node = PipeWireNode(graph; connect=false, feedback=CALLBACK_FEEDBACK_PAIR)
    try
        FilterGraphPipeWire._prepare_owner(node.owner)
        raw = fill(UInt16(1), 4)
        demanded = Float32[71]
        @test_throws InvalidStateException process_pupil_feedback!(node, raw, demanded, 1; history=Float32[2])
        @test FilterGraphs.rejection_context(graph).reason === PyramidPixelImageInsufficientFlux
        @test graph.nodes[1].name === :history
        @test leaky_integrator_state(graph.nodes[1].prepared.workspace) == Float32[2]
        @test node.owner.feedback.failed
        @test only(demanded) == 71f0
        @test_throws InvalidStateException process_pupil_feedback!(
            node, fill(UInt16(2), 4), demanded, 2; history=Float32[2],
        )
    finally
        close(node)
    end
end

@testset "Feedback discards partial reconstruction on a rejected detector block" begin
    nodes = """
        { type = ndarray name = measure label = pyramid-readout-measurement-block-f32
          config = { detector_size = [2 2] region_lines = 2 block_lines = 1 region_samples = 2
                     detector_origins = [[0 0]] detector_line_steps = [[1 0]]
                     detector_sample_steps = [[0 1]] pupil_size = [1 1]
                     pupil_origins = [[0 0] [0 1] [1 0] [1 1]] pupil_mask = null
                     measurements_schema = test/pixels/1 column_indices_schema = test/columns/1
                     measurement_count_schema = test/count/1 } }
        { type = ndarray name = reconstruct label = incremental-dense-reconstructor-f32
          config = { measurement_count = 4 measurement_block_capacity = 4 blocks_per_sample = 2
                     reconstructed_count = 1 initial_reconstructor = [1 0 0 0]
                     measurements_schema = test/pixels/1 column_indices_schema = test/columns/1
                     measurement_count_schema = test/count/1
                     reconstructed_schema = $CONTROLLER_RESIDUAL_ERROR_V1
                     reconstructor_schema = test/matrix/1 } }
        """
    links = """
        { output = "measure:measurements" input = "reconstruct:measurements" }
        { output = "measure:columns" input = "reconstruct:columns" }
        { output = "measure:count" input = "reconstruct:count" }
        { output = "reconstruct:reconstructed" input = "correction:residual-error" }
        """
    graph_text = replace(CALLBACK_FEEDBACK_GRAPH,
        "nodes = [" => "nodes = [\n$nodes",
        "links = [" => "links = [\n$links",
        "\"correction:residual-error\"" => "\"measure:readout-block\"")
    graph = prepared_callback_feedback_graph(; graph_text)
    node = PipeWireNode(graph; rate=500//1, connect=false, fifo_inputs=true, feedback=CALLBACK_FEEDBACK_PAIR)
    try
        FilterGraphPipeWire._prepare_owner(node.owner)
        demanded = Float32[71]
        unavailable = PipeWireAO.LibPipeWire.PW_NDARRAY_FILTER_BUFFER_FLAG_OUTPUT_UNAVAILABLE
        for seq in 1:5
            saved = copy(node.owner.feedback.slot)
            for terminal in (false, true)
                row = fill((seq == 3 && terminal) || (seq == 4 && !terminal) ? NaN32 : 1f0, 2)
                input = progressive_feedback_buffer(row, seq, terminal)
                output = native_callback_buffer(demanded; header_available=true, properties_available=true)
                process_progressive_feedback!(node, row, demanded, input, output)
                expected = terminal && !(seq in (3, 4))
                @test iszero(native_callback_flags(output) & unavailable) == expected
                @test !node.owner.feedback.failed
                if !expected
                    @test node.owner.feedback.slot == saved
                end
                if seq == 3 && terminal
                    @test FilterGraphs.rejection_context(graph).reason === PyramidReadoutNonFiniteInput
                    @test !any(pending -> pending[], graph.node_inflight)
                end
            end
        end
    finally
        close(node)
    end
end
