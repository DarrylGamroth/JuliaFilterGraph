struct DisconnectedDiagnosticPort end
PipeWireAO.dequeue_buffer!(::Nothing, ::DisconnectedDiagnosticPort) =
    error("diagnostic subscriber disappeared")

@testset "sampling a CPU graph with native input and output loans" begin
    path = joinpath(@__DIR__, "data", "captured-controller-feedback.conf")
    options = FilterGraphPipeWire.parse_arguments(["--graph", path, "--output", "command",
        "--record-output", "next", "2"])
    graph = FilterGraphPipeWire._prepare_service_graph(options)
    bindings = FilterGraphPipeWire._prepare_service_diagnostics(graph, options)
    publisher = only(bindings).publisher
    node = PipeWireNode(FilterGraphPipeWire._synchronous_graph(graph, options);
        connect=false, diagnostics=bindings)
    try
        FilterGraphPipeWire._prepare_owner(node.owner)
        left, right, command = Float32[1], Float32[2], zeros(Float32, 1)
        header = BufferHeader(0, 0, 12345, 0, 41)
        sources = vcat(native_callback_buffer(left; header, acquisition_sequence=UInt64(37)),
            native_callback_buffer(right; header, acquisition_sequence=UInt64(37)))
        destination = native_callback_buffer(command)
        GC.@preserve left right command sources destination begin
            inputs = NdArrayFilterBuffers{false}(Ptr{Cvoid}(pointer(sources)), UInt32(2))
            outputs = NdArrayFilterBuffers{true}(Ptr{Cvoid}(pointer(destination)), UInt32(1))
            callback = node.filter.callbacks.on_process
            callback(node.filter, inputs, outputs)
            @test only(command) == 6f0
            @test publisher.offered[] == 0
            @test @allocated(callback(node.filter, inputs, outputs)) == 0
            FilterGraphPipeWire._diagnostic_link_state!(publisher, true)
            left[1] = NaN32
            callback(node.filter, inputs, outputs)
            @test publisher.offered[] == 0
            left[1] = 5f0
            callback(node.filter, inputs, outputs)
            @test only(command) == 14f0
            sample = FilterGraphPipeWire._diagnostic_candidate!(publisher)
            @test sample !== nothing
            @test only(sample.payload) == 7f0
            @test sample.header.sequence == 41
            @test sample_acquisition_identity(sample.snapshot.metadata.value).sequence == 37
            @test @allocated(callback(node.filter, inputs, outputs)) == 0
            left[1] = 7f0
            callback(node.filter, inputs, outputs)
            @test only(command) == 18f0
            @test publisher.overruns[] == 1
            FilterGraphPipeWire._reset_owner!(node.owner)
            @test isnothing(FilterGraphPipeWire._diagnostic_candidate!(publisher))

            # A failed diagnostic subscriber must not stop command delivery.
            callback(node.filter, inputs, outputs)
            @test_logs (:warn, "Diagnostic publisher failed") FilterGraphPipeWire._publish_diagnostic!(
                publisher, DisconnectedDiagnosticPort(), nothing)
            status = FilterGraphPipeWire._diagnostic_status(publisher)
            @test status.failed && !status.subscribed && status.errors == 1
            FilterGraphPipeWire._diagnostic_link_state!(publisher, true)
            left[1] = 9f0
            callback(node.filter, inputs, outputs)
            @test only(command) == 22f0
            @test publisher.offered[] == status.offered
            @test isnothing(FilterGraphPipeWire._diagnostic_candidate!(publisher))
        end
    finally
        close(node)
        FilterGraphPipeWire._close_service_diagnostics(bindings)
    end
end

@testset "captured command uses the selected output and its source metadata" begin
    captured = prepared_captured_pipewire_graph(; readback=(:second,))
    node = PipeWireNode(captured; connect=false, published_outputs=(:second,))
    try
        FilterGraphPipeWire._prepare_owner(node.owner)
        data = Float32[1, 2, 3]
        command = zeros(Float32, length(data))
        header = BufferHeader(0, 0, 12345, 0, 41)
        source = native_callback_buffer(data; header, acquisition_sequence=UInt64(37))
        destination = native_callback_buffer(command)
        GC.@preserve data command source destination begin
            inputs = NdArrayFilterBuffers{false}(Ptr{Cvoid}(pointer(source)), UInt32(1))
            outputs = NdArrayFilterBuffers{true}(Ptr{Cvoid}(pointer(destination)), UInt32(1))
            callback = node.filter.callbacks.on_process
            callback(node.filter, inputs, outputs)
            @test command == -data
            @test native_callback_header(destination) == header
            @test native_callback_acquisition(destination) == native_callback_acquisition(source)
            @test @allocated(callback(node.filter, inputs, outputs)) == 0
        end
    finally
        close(node)
    end
end
