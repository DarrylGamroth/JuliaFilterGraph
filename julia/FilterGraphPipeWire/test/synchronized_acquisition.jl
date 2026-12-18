function run_synchronized_callback!(node, input_storage, output_storage)
    GC.@preserve input_storage output_storage begin
        inputs = NdArrayFilterBuffers{false}(Ptr{Cvoid}(pointer(input_storage)), UInt32(3))
        outputs = NdArrayFilterBuffers{true}(Ptr{Cvoid}(pointer(output_storage)), UInt32(1))
        return node.filter.callbacks.on_process(node.filter, inputs, outputs)
    end
end

@testset "acquisition synchronization merges native Port metadata declarations" begin
    graph = prepared_synchronized_graph()
    owner = FilterGraphs.prepare_synchronized_inputs(graph; match=:acquisition)
    identity = MetadataRequirement(SPA.META_ACQUISITION_IDENTITY)
    required_identity = MetadataRequirement(identity.type; required=true)
    custom = MetadataRequirement(0x900, 8; required=true)
    inputs = (a=(metadata=(custom, identity), propagation=:preserve),
        b=(metadata=(required_identity,),), c=(metadata=(custom,),))
    outputs = (sum=(metadata=(custom, identity),),)
    ports = FilterGraphPipeWire._metadata_ports(FilterGraphPipeWire._graph_ports(graph, nothing),
        inputs, outputs; acquisition_sources=FilterGraphPipeWire._synchronized_acquisition_sources(owner.match, graph))
    requirements(port) = Tuple(MetadataRequirement(record.type, record.size; required=!iszero(record.flags))
        for record in port.metadata)
    a, b, c, output = ports
    @test requirements(a) == (custom, identity)
    @test requirements(b) == (required_identity,)
    @test requirements(c) == (custom, identity)
    @test requirements(output) == (custom, required_identity)
    @test a.propagation == UInt32(1)

    node = PipeWireNode(owner; connect=false, input_metadata=inputs, output_metadata=outputs)
    try
        @test node.owner.output_records.sum.requirements == [custom, required_identity]
    finally
        close(node)
    end

    for propagation in (:drop, :replace)
        node = PipeWireNode(owner; connect=false, output_metadata=(sum=(; propagation),))
        try
            @test node.filter.metadata_enabled
            @test isempty(node.owner.output_records.sum.requirements)
        finally
            close(node)
        end
    end

    sequence = PipeWireNode(FilterGraphs.prepare_synchronized_inputs(graph); connect=false)
    try
        @test !sequence.filter.metadata_enabled
    finally
        close(sequence)
    end
end

@testset "explicit preserve reserves identity on outputs without an input metadata source" begin
    graph = prepare_graph_text("""
    filter.graph = {
        nodes = [
            { type = ndarray name = left label = adapter-failure-f32 config = { extent = 2 } }
            { type = ndarray name = right label = adapter-failure-f32 config = { extent = 2 } }
        ]
        inputs = [ { name = a endpoint = "left:input" } { name = b endpoint = "right:input" } ]
        outputs = [ { name = first endpoint = "left:output" } { name = second endpoint = "right:output" } ]
    }
    """; algorithms=(AdapterFailureF32,))
    @test FilterGraphs.output_metadata_source_inputs(graph) == (0, 0)
    owner = FilterGraphs.prepare_synchronized_inputs(graph; match=:acquisition)
    default = PipeWireNode(owner; connect=false)
    try
        @test isempty(default.owner.output_records.first.requirements)
    finally
        close(default)
    end

    preserved = PipeWireNode(owner; connect=false, output_metadata=(first=(propagation=:preserve,),))
    try
        @test preserved.owner.output_records.first.requirements ==
              [MetadataRequirement(SPA.META_ACQUISITION_IDENTITY)]
        @test isempty(preserved.owner.output_records.second.requirements)
    finally
        close(preserved)
    end
end

@testset "retire partial native acquisition on $event" for event in (:unidentified, :reset)
    owner = FilterGraphs.prepare_synchronized_inputs(prepared_synchronized_graph();
        match=:acquisition, buffer_depth=2)
    node = PipeWireNode(owner; connect=false)
    try
        node.filter.callbacks.on_prepare(node.filter)
        input = Float32[1, 2]
        output = fill(-1f0, 2)
        absent = native_callback_buffer(input; present=false)
        target = native_callback_buffer(output)
        header = BufferHeader(0, 0, 1000, 0, 100)
        unidentified = native_callback_buffer(input; header)
        first = native_callback_buffer(input; header, acquisition_sequence=UInt64(1))
        next = native_callback_buffer(input; header, acquisition_sequence=UInt64(2))
        GC.@preserve input output begin
            run_synchronized_callback!(node, vcat(first, absent, absent), target)
            if event === :reset
                @test FilterGraphs.synchronized_input_counters(owner).arrivals == 1
                node.filter.callbacks.on_reset(node.filter)
                @test FilterGraphs.synchronized_input_counters(owner).arrivals == 0
            else
                @test run_synchronized_callback!(node, vcat(absent, unidentified, absent), target) === nothing
                counters = FilterGraphs.synchronized_input_counters(owner)
                @test counters.incoherent_arrivals == counters.expired_windows == 1
            end
            # Neither reset nor a late completion may resurrect the retired window.
            run_synchronized_callback!(node, vcat(absent, first, first), target)
            @test native_callback_flags(target) ==
                  PipeWireAO.LibPipeWire.PW_NDARRAY_FILTER_BUFFER_FLAG_OUTPUT_UNAVAILABLE
            @test output == fill(-1f0, 2)
            @test FilterGraphs.synchronized_input_counters(owner).stale_arrivals == 2

            run_synchronized_callback!(node, vcat(next, next, next), target)
            @test native_callback_flags(target) == UInt32(0)
            @test output == 3 .* input
            @test native_callback_acquisition(target).identity.sequence == 2
        end
    finally
        close(node)
    end
end

@testset "acquisition callback orders batches and validates the selected window" begin
    graph = prepare_graph_text("""
    filter.graph = {
        nodes = [
            { type = ndarray name = add label = adapter-synchronized-sum-f32
              config = { extent = 2 } }
            { type = ndarray name = integrate label = leaky-integrator-f32
              config = { extent = 2 initial_state = 0.0
                         input_schema = test.signal.f32/1 output_schema = test.signal.f32/1 }
              props = { gain = 1.0 pole = 0.5 } }
        ]
        links = [ { output = "add:sum" input = "integrate:input" } ]
        inputs = [ "add:a" "add:b" "add:c" ]
        outputs = [ "integrate:output" ]
    }
    """; algorithms=(AdapterSynchronizedSumF32, LeakyIntegratorF32))
    owner = FilterGraphs.prepare_synchronized_inputs(graph; match=:acquisition, buffer_depth=2)
    node = PipeWireNode(owner; connect=false, fifo_inputs=true)
    try
        @test node.filter.metadata_enabled
        @test node.owner.output_records.output.requirements ==
              [MetadataRequirement(SPA.META_ACQUISITION_IDENTITY; required=true)]
        header_only = MetadataSnapshot((MetadataRequirement(SPA.META_HEADER),))
        @test !metadata_fits(header_only, node.owner.output_records.output.requirements)
        node.filter.callbacks.on_prepare(node.filter)
        workspace = graph.nodes[2].prepared.workspace
        output = fill(-1f0, 2)
        samples = map(value -> fill(Float32(value), 2), (1, 2, 3, 10, 20, 30, 100, 200, 300))
        malformed = Float32[3]
        function sample(values, physical, publication; kwargs...)
            header = BufferHeader(UInt32(0), UInt32(0), publication * 1000, 0, publication)
            return native_callback_buffer(values; header, acquisition_sequence=UInt64(physical), kwargs...)
        end
        a1 = sample(samples[1], 1, 101; extra_property=Int64(91))
        a2 = sample(samples[2], 2, 102; extra_property=Int64(92))
        a3 = sample(samples[3], 3, 103; extra_property_size=4, exposure_duration_nanoseconds=UInt64(303))
        a4 = sample(samples[3], 4, 104; extra_property=Int64(94))
        b1, b2, b3 = (sample(samples[3+k], k, 200+k) for k in 1:3)
        c1, c2, c3 = (sample(samples[6+k], k, 300+k) for k in 1:3)
        bad_a3 = sample(malformed, 3, 103)
        absent = native_callback_buffer(samples[1]; present=false)
        wide_output = native_callback_buffer(output)
        narrow_output = native_callback_buffer(output; extra_property_size=4)
        input_a1, input_a2, input_b1 = vcat(a1, absent, absent), vcat(a2, absent, absent),
            vcat(absent, b1, absent)
        mixed, malformed_mixed = vcat(a3, absent, c1), vcat(bad_a3, absent, c1)
        finish2, finish3 = vcat(absent, b2, c2), vcat(absent, b3, c3)
        begin4 = vcat(absent, sample(samples[6], 4, 204), sample(samples[9], 4, 304))
        finish4 = vcat(a4, absent, absent)
        GC.@preserve samples malformed output begin
            for storage in (input_a1, input_a2, input_b1)
                @test run_synchronized_callback!(node, storage, wide_output) === nothing
            end
            @test_throws DimensionMismatch run_synchronized_callback!(node, malformed_mixed, wide_output)
            @test leaky_integrator_state(workspace) == zeros(Float32, 2)
            @test FilterGraphs.synchronized_input_counters(owner).arrivals == 3

            # The callback receives A3 before C1 in Port order. C1 must complete
            # window 1 before A3 can overflow the two-slot join. A3's native
            # metadata layout differs from the ready window's output layout.
            @test run_synchronized_callback!(node, mixed, wide_output) === nothing
            @test output == fill(111f0, 2)
            @test native_callback_header(wide_output).sequence == 101
            @test native_callback_acquisition(wide_output).identity.sequence == 1
            @test native_callback_custom_value(wide_output) == 91

            @test invoke_native_graph_process(node.filter, finish2, narrow_output) == 0
            @test node.filter.callback_error[] === nothing
            @test native_callback_flags(narrow_output) ==
                PipeWireAO.LibPipeWire.PW_NDARRAY_FILTER_BUFFER_FLAG_OUTPUT_UNAVAILABLE
            @test leaky_integrator_state(workspace) == output == fill(111f0, 2)
            @test FilterGraphs.synchronized_input_counters(owner).aborted_windows == 0
            @test run_synchronized_callback!(node, finish2, wide_output) === nothing
            @test output == fill(277.5f0, 2)
            @test native_callback_header(wide_output).sequence == 102
            @test native_callback_custom_value(wide_output) == 92

            @test @allocated(run_synchronized_callback!(node, finish3, narrow_output)) == 0
            @test output == fill(471.75f0, 2)
            @test native_callback_header(narrow_output).sequence == 103
            @test native_callback_acquisition(narrow_output).identity.sequence == 3
            @test native_callback_acquisition(narrow_output).duration == 303
            @test @allocated(run_synchronized_callback!(node, finish3, narrow_output)) == 0

            # The last arrival can also supply the output's source records.
            @test run_synchronized_callback!(node, begin4, wide_output) === nothing
            @test_throws InvalidStateException run_synchronized_callback!(node, finish4, narrow_output)
            @test leaky_integrator_state(workspace) == fill(471.75f0, 2)
            @test run_synchronized_callback!(node, finish4, wide_output) === nothing
            @test output == fill(568.875f0, 2)
            @test native_callback_custom_value(wide_output) == 94
        end
        counters = FilterGraphs.synchronized_input_counters(owner)
        @test counters.completed_windows == 4
        @test counters.overflow_windows == 0
        @test counters.duplicate_arrivals == 1
        @test counters.stale_arrivals == 2
    finally
        close(node)
    end
end
