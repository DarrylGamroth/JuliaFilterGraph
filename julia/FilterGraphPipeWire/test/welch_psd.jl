@testset "Native CPU Welch metadata and PSD" begin
    graph = prepare_graph_text("""
        filter.graph = {
            nodes = [ { type = ndarray name = welch label = welch-psd-f32
                config = { extent = 1 input_schema = test.signed-f32/1 sample_rate_hz = 512
                    fft_length = 8 averages = 2 } } ]
            inputs = [ "welch:sample" ]
            outputs = [ "welch:spectrum" ]
        }
        """; algorithms=algorithms())
    requirement = MetadataRequirement(SPA.META_ACQUISITION_IDENTITY; required=false)
    node = PipeWireNode(graph; rate=512//1, connect=false,
        input_metadata=(sample=(metadata=(requirement,),),))
    try
        @test node.filter.metadata_enabled
        node.filter.callbacks.on_prepare(node.filter)
        input, output = Float32[1], zeros(13)
        target = native_callback_buffer(output)
        function tick(sequence; identity=nothing, discontinuity=false, amplitude=1f0)
            input[1] = isodd(sequence) ? amplitude : -amplitude
            fill!(output, NaN)
            flags = discontinuity ? SPA.META_HEADER_FLAG_DISCONT : UInt32(0)
            header = BufferHeader(flags, 0, 5sequence, 0, sequence)
            source = native_callback_buffer(input; header, acquisition_sequence=identity)
            observer_frame!(node, input, output, source, target)
            @test native_callback_flags(target) == UInt32(0)
            @test output[1] == 512
            @test native_callback_header(target).sequence == sequence
            @test native_callback_acquisition(target).identity === nothing
        end
        for sequence in UInt64(1):UInt64(8)
            tick(3sequence; identity=sequence)
        end
        @test output[5:7] == [1, 8, 0]
        @test output[end] ≈ 1 / 96
        tick(UInt64(25); identity=UInt64(8))
        @test output[5:7] == [0, 0, 1]
        @test all(iszero, @view(output[9:end]))
        for sequence in UInt64(49_993):UInt64(50_000)
            tick(sequence)
        end
        @test output[5:7] == [1, 8, 2]
        @test output[end] ≈ 1 / 96

        # An unmarked counter decrease drops the ambiguous sample. The
        # following eight consecutive arrivals suffice for a new FFT window.
        tick(UInt64(1); amplitude=1000f0)
        @test output[5:7] == [0, 0, 3]
        @test all(iszero, @view(output[9:end]))
        for sequence in UInt64(2):UInt64(9)
            tick(sequence; amplitude=2f0)
            @test output[6] == sequence - 1
        end
        @test output[5:7] == [1, 8, 3]
        @test output[end] ≈ 4 / 96

        # The explicit discontinuity can use its arrival immediately.
        tick(UInt64(1); discontinuity=true, amplitude=3f0)
        @test output[5:7] == [0, 1, 4]
        for sequence in UInt64(2):UInt64(8)
            tick(sequence; amplitude=3f0)
        end
        @test output[5:7] == [1, 8, 4]
        @test output[end] ≈ 9 / 96
    finally
        close(node)
    end
end
