function native_graph_process_allocations(filter::T, native_inputs, native_outputs) where {T<:NdArrayFilter}
    return @allocated invoke_native_graph_process(filter, native_inputs, native_outputs)
end

@testset "sequence callback retries retained metadata before updating the controller" begin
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
        inputs = [ "add:b" "add:c" "add:a" ]
        outputs = [ "integrate:output" ]
    }
    """; algorithms=(AdapterSynchronizedSumF32, LeakyIntegratorF32))
    join = FilterGraphs.prepare_synchronized_inputs(graph)
    node = PipeWireNode(join; connect=false)
    try
        node.filter.callbacks.on_prepare(node.filter)
        workspace = graph.nodes[2].prepared.workspace
        data = Float32[1, 2]
        output = fill(-1f0, 2)
        header = BufferHeader(0, 0, 1000, 0, 1)
        source = native_callback_buffer(data; header, extra_property=Int64(9))
        other = native_callback_buffer(data; header)
        next = native_callback_buffer(data; header=BufferHeader(0, 0, 2000, 0, 2),
            extra_property_size=4)
        absent = native_callback_buffer(data; present=false)
        start = vcat(absent, other, source)
        finish = vcat(other, next, absent)
        narrow = native_callback_buffer(output; extra_property_size=4)
        wide = native_callback_buffer(output)
        GC.@preserve data output begin
            @test invoke_native_graph_process(node.filter, start, wide) == 0
            @test invoke_native_graph_process(node.filter, finish, narrow) == 0
            @test native_graph_process_allocations(node.filter, finish, narrow) == 0
            @test node.filter.callback_error[] === nothing
            @test output == fill(-1f0, 2)
            @test leaky_integrator_state(workspace) == zeros(Float32, 2)
            @test native_callback_flags(narrow) ==
                PipeWireAO.LibPipeWire.PW_NDARRAY_FILTER_BUFFER_FLAG_OUTPUT_UNAVAILABLE
            counters = FilterGraphs.synchronized_input_counters(join)
            @test counters.arrivals == 2
            @test counters.aborted_windows == 0
            @test invoke_native_graph_process(node.filter, finish, wide) == 0
            @test output == leaky_integrator_state(workspace) == 3 .* data
            @test native_callback_custom_value(wide) == 9
            complete = vcat(next, absent, next)
            @test native_graph_process_allocations(node.filter, complete, narrow) == 0
            @test output == leaky_integrator_state(workspace) == 4.5f0 .* data
            @test FilterGraphs.synchronized_input_counters(join).completed_windows == 2

            missing_header = native_callback_buffer(output; header_available=false)
            @test invoke_native_graph_process(node.filter, complete, missing_header) == -Base.Libc.EFAULT
            @test node.filter.callback_error[] isa InvalidStateException
        end
    finally
        close(node)
    end
end

@testset "latest/hold callback retries the eligible retained metadata" begin
    join = FilterGraphs.prepare_latest_hold(prepared_latest_hold_graph(), :primary, :held)
    node = PipeWireNode(join; rate=1000//1, connect=false)
    try
        node.filter.callbacks.on_prepare(node.filter)
        data = Float32[1, 2]
        output = fill(-1f0, 2)
        header = BufferHeader(0, 0, 1000, 0, 1)
        held = native_callback_buffer(data; header, extra_property=Int64(9))
        primary = native_callback_buffer(data; header)
        absent = native_callback_buffer(data; present=false)
        held_only = vcat(absent, held)
        primary_only = vcat(primary, absent)
        narrow = native_callback_buffer(output; extra_property_size=4)
        wide = native_callback_buffer(output)
        GC.@preserve data output begin
            @test invoke_native_graph_process(node.filter, primary_only, narrow) == 0
            @test output == fill(-1f0, 2)
            @test invoke_native_graph_process(node.filter, held_only, wide) == 0
            before = FilterGraphs.latest_hold_counters(join)
            @test invoke_native_graph_process(node.filter, primary_only, narrow) == 0
            @test native_graph_process_allocations(node.filter, primary_only, narrow) == 0
            @test node.filter.callback_error[] === nothing
            @test output == fill(-1f0, 2)
            @test native_callback_flags(narrow) ==
                PipeWireAO.LibPipeWire.PW_NDARRAY_FILTER_BUFFER_FLAG_OUTPUT_UNAVAILABLE
            @test FilterGraphs.latest_hold_counters(join) == before
            @test invoke_native_graph_process(node.filter, primary_only, wide) == 0
            @test output == 2 .* data
            @test native_callback_custom_value(wide) == 9
            @test FilterGraphs.latest_hold_counters(join).new_uses == 1

            fill!(output, -2f0)
            corrupt = native_callback_buffer(data;
                header=BufferHeader(SPA.META_HEADER_FLAG_CORRUPTED, 0, 1000, 0, 1))
            @test invoke_native_graph_process(node.filter, vcat(corrupt, absent), narrow) == 0
            @test output == fill(-2f0, 2)
            @test FilterGraphs.latest_hold_counters(join).invalid_primary == 1

            @test invoke_native_graph_process(node.filter, primary_only, narrow) == 0
            @test output == fill(-2f0, 2)
            @test FilterGraphs.latest_hold_counters(join).timeouts == 1

            next = native_callback_buffer(data; header=BufferHeader(0, 0, 2000, 0, 2),
                extra_property_size=4)
            @test invoke_native_graph_process(node.filter, vcat(absent, next), narrow) == 0
            # A stale arrival cannot replace the eligible short record.
            @test invoke_native_graph_process(node.filter, vcat(primary, held), narrow) == 0
            @test output == 2 .* data
            @test native_callback_header(narrow).sequence == 2
            @test native_graph_process_allocations(node.filter, primary_only, narrow) == 0
            @test FilterGraphs.latest_hold_counters(join).retained_uses == 1
        end
    finally
        close(node)
    end
end
