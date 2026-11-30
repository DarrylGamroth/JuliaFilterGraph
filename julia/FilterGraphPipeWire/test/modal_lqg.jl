modal_lqg_callback_bytes(callback, filter, inputs, outputs) =
    @allocated callback(filter, inputs, outputs)

@testset "PipeWire modal LQG declares native ports and adopts a complete row-major bank" begin
    graph = prepare_graph_text(
        """
        filter.graph = {
            nodes = [
                { type = ndarray name = vibration label = modal-lqg-f32
                  config = { mode_count = 2 } }
            ]
            inputs = [
                "vibration:residual" "vibration:applied-command" "vibration:measurement-valid"
                "vibration:coefficients"
            ]
            outputs = [ "vibration:command" ]
        }
        """;
        algorithms=FilterGraphAlgorithms.algorithms(),
    )
    node = PipeWireNode(graph; boundary_layout=RowMajorLayout(), connect=false)
    try
        callbacks = node.filter.callbacks
        callbacks.on_prepare(node.filter)
        prepared = graph.nodes[1].prepared
        initial_plan = prepared.plan
        @test graph.parameter_formats.coefficients.shape == (2, 11)
        @test graph.input_formats[Symbol("measurement-valid")].element_type === Bool

        coefficients = Float32[
            0.5 0 0 0.25 1 0 1 0.5 -1 0 0.5
            0 -0.5 0.5 0 0 1 0.25 1 0 -2 -1
        ]
        bytes = vec(permutedims(coefficients))
        parameter = native_callback_buffer(bytes)
        residual, applied, valid = Float32[6, 3], Float32[2, -2], [true]
        header = BufferHeader(UInt32(0), UInt32(0), Int64(100), Int64(0), UInt64(1))
        inputs_storage = vcat(native_callback_buffer(residual; header),
            native_callback_buffer(applied; header), native_callback_buffer(valid; header))
        command = fill(77f0, 2)
        output_storage = native_callback_buffer(command; header_available=true)
        GC.@preserve bytes parameter residual applied valid inputs_storage command output_storage begin
            parameter_buffer = NdArrayFilterBuffer{false}(Ptr{Cvoid}(pointer(parameter)))
            inputs = NdArrayFilterBuffers{false}(Ptr{Cvoid}(pointer(inputs_storage)), UInt32(3))
            outputs = NdArrayFilterBuffers{true}(Ptr{Cvoid}(pointer(output_storage)), UInt32(1))

            @test callbacks.on_parameter(node.filter, 4, parameter_buffer)
            @test prepared.plan === initial_plan
            callbacks.on_process(node.filter, inputs, outputs)
            @test prepared.plan.coefficients == coefficients
            @test command == Float32[-5, -2]
            @test PipeWireAO.buffer_header(outputs[1]) == header

            invalid_plan = prepared.plan
            previous = copy(modal_lqg_state(prepared.workspace))
            @test_throws ArgumentError replace_parameters!(node, :coefficients => fill(NaN32, 2, 11))
            @test prepared.plan === invalid_plan
            @test modal_lqg_state(prepared.workspace) == previous
            valid[1] = false
            fill!(residual, NaN32)
            fill!(applied, Inf32)
            callbacks.on_process(node.filter, inputs, outputs)
            @test command == Float32[-2.5, -0.25]
            modal_lqg_callback_bytes(callbacks.on_process, node.filter, inputs, outputs)
            @test modal_lqg_callback_bytes(callbacks.on_process, node.filter, inputs, outputs) == 0
            valid[1] = true
            residual .= Float32[6, 3]
            applied .= Float32[2, -2]
            @test modal_lqg_callback_bytes(callbacks.on_process, node.filter, inputs, outputs) == 0
            @test command == Float32[-5, -2]
            @test modal_lqg_callback_bytes(callbacks.on_process, node.filter, inputs, outputs) == 0
        end
    finally
        close(node)
    end
end
