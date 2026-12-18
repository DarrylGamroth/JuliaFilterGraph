@testset "SCC fusion respects public taps, rolling history and the validity threshold" begin
    schema = "test.scc.pixels/1"
    select = prepare_algorithm(PixelSelectionF32, PixelSelectionF32Configuration(
        image_size=(2, 2), mask=Bool[true, false, false, true],
        input_schema="test.scc.image/1", output_schema=schema))
    check = prepare_algorithm(PixelValidityF32, PixelValidityF32Configuration(
        extent=2, input_schema=schema))
    chop = prepare_algorithm(ChoppedImageDifferenceF32, ChoppedImageDifferenceF32Configuration(
        pixel_count=2, trigger_high_is_fringed=true))
    residual = prepare_algorithm(SccPixelResidualF32, SccPixelResidualF32Configuration(
        pixel_count=2, mask=fill(true, 2), initial_reference_image=Float32[1, -2],
        minimum_valid_fraction=0.5f0))

    image = fill(NaN32, 2, 2)
    pixels, valid = zeros(Float32, 2), fill(false, 2)
    difference = (similar(pixels), similar(valid), UInt8[0])
    outputs = (similar(pixels), similar(valid), Float32[0])
    status = Int32[0]
    adapter(p, out, input) = prepare_capture(CompleteTransition(), TEST_DEVICE,
        p, out, input, status, Int32(1))
    selection = adapter(select, (pixels,), (image,))
    validity = adapter(check, (valid,), (pixels,))
    camera = adapter(chop, difference, (pixels, valid))
    science = _prepare_capture(CompleteTransition(), TEST_DEVICE, residual, outputs,
        difference, status, Int32(2))
    tapped = _fuse_scc_pixel_preparation(selection, validity, camera)
    @test isnothing(_fuse_chopped_residual(tapped, science))
    private = _fuse_scc_pixel_preparation(selection, validity, camera, false, false)
    paired, fused = _fuse_chopped_residual(private, science)

    function frame!(capture, stage, sequence, a, b, failure)
        image[1, 1], image[2, 2] = a, b
        status[1] = 0
        metadata = SampleMetadata(sequence; trigger_high=isodd(sequence))
        capture.flags .= _admit_chopped_capture!(capture, metadata)
        enqueue!(capture)
        enqueue!(stage)
        synchronize_cpu()
        @test isnothing(complete!(capture, only(status)))
        @test complete!(stage, only(status)) === failure
    end
    for (capture, stage) in ((tapped, science), (paired, fused))
        reset!(capture)
        reset!(stage)
        fill!(pixels, -1)
        fill!(valid, false)
        fill!(difference[1], -1)
        frame!(capture, stage, 1, 11, 15, SccPixelResidualIncompletePair)
        frame!(capture, stage, 2, 7, 12, nothing)
        @test outputs == (Float32[3, 5], Bool[true, true], Float32[1])
        if capture === tapped
            @test pixels == Float32[7, 12]
            @test all(valid)
            @test difference[1] == Float32[4, 3]
        else
            @test pixels == difference[1] == Float32[-1, -1]
            @test !any(valid)
        end
        frame!(capture, stage, 3, 10, NaN32, nothing)
        @test outputs == (Float32[2, 0], Bool[true, false], Float32[0.5])
        frame!(capture, stage, 4, NaN32, 8, SccPixelResidualInsufficientValidPixels)
        # The second coordinate recovers only if the rejected pair advanced history.
        frame!(capture, stage, 5, 9, 14, nothing)
        @test outputs == (Float32[0, 8], Bool[false, true], Float32[0.5])
    end
end
