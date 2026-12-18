@testset "single algorithm callback validates loans before advancing the integrator" begin
    node = PipeWireNode(prepared_leaky(2); connect=false)
    reference = prepared_leaky(2)
    input, output, expected = Float32[2, 3], zeros(Float32, 2), zeros(Float32, 2)
    header = BufferHeader(UInt32(0), UInt32(0), Int64(1), Int64(0), UInt64(19))
    src, dst = native_callback_buffer(input; header), native_callback_buffer(output)
    short_data = input[1:1]
    short = native_callback_buffer(short_data)
    try
        callbacks = node.filter.callbacks
        GC.@preserve input output src dst short_data short begin
            rd(storage) = NdArrayFilterBuffers{false}(Ptr{Cvoid}(pointer(storage)), UInt32(1))
            wr(storage) = NdArrayFilterBuffers{true}(Ptr{Cvoid}(pointer(storage)), UInt32(1))
            process(src, dst) = callbacks.on_process(node.filter, rd(src), wr(dst))
            callbacks.on_prepare(node.filter)
            @test_throws DimensionMismatch process(short, dst)
            @test_throws DimensionMismatch process(src, short)
            @test node.owner.process_count == 0
            process(src, dst)
            FilterGraphAlgorithms.process!(expected, reference, input)
            @test output == expected
            @test native_callback_header(dst) == header
            callbacks.on_deactivate(node.filter)
            @test_throws InvalidStateException process(src, dst)
            @test node.owner.process_count == 1
        end
    finally
        close(node)
    end
end

@testset "asymmetric detector loans cross complete and partial staging tiles" begin
    PW = FilterGraphPipeWire
    image = reshape(Float32.(1:(19 * 33)), 19, 33)
    storage = vec(permutedims(image))
    staging = similar(image)
    GC.@preserve storage begin
        format = AlgorithmFormat(Float32, size(image), "test.camera/1")
        binding = PW.PortBinding(format, RowMajorLayout())
        loan = PW._borrow_pointer(binding, pointer(storage), Val(false))
        PW._copy_captured_staging!((staging,), (loan,))
        @test staging == image
        @test_throws DimensionMismatch PW._copy_captured_staging!((similar(image, 33, 19),), (loan,))
    end
end
