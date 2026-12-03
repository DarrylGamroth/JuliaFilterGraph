import FilterGraphAlgorithms: AdmittedSampleMetadata, discard!, enqueue!, prepare_capture, process!, reset!

function run_frame_delay_eager_tests(device, device_array)
    @testset "device-resident delay preserves the delayed exposure" begin
        extent = 513
        config = FrameDelayF32Configuration(; extent, delay_frames=1, initial_value=-1f0,
            input_schema=APPLIED_MODAL_COMMAND_V1, output_schema=APPLIED_MODAL_COMMAND_V1,
            metadata_mode="source-exposure")
        host = prepare_algorithm(FrameDelayF32, config)
        prepared = prepare_algorithm(host, device)
        output = device_array(fill(71f0, extent))
        input = device_array(fill(5f0, extent))
        status = device_array(zeros(Int32, 1))
        @test capture_support(host, device) isa NoCapture
        @test_throws ArgumentError prepare_capture(CompleteTransition(), device, host,
            (output,), (input,), status, Int32(1))

        camera = ntuple(_ -> UInt8(1), 16)
        first = SampleMetadata(1; timestamp_nanoseconds=10,
            acquisition_identity=SampleAcquisitionIdentity(camera, 9, 10),
            exposure_duration_nanoseconds=4, trigger_state=SAMPLE_TRIGGER_HIGH)
        second = SampleMetadata(2; discontinuity=true,
            acquisition_identity=SampleAcquisitionIdentity(camera, 9, 11))
        result = process!(output, prepared, input, (input=first,))
        @test result.metadata == SampleMetadata(1; timestamp_nanoseconds=10)
        @test Array(output) == fill(-1f0, extent)

        invalid = fill(3f0, extent)
        invalid[end] = NaN32
        @test process!(output, prepared, device_array(invalid), (input=second,)) ===
            FrameDelayNonFiniteInput
        @test Array(output) == fill(-1f0, extent)

        fill!(input, 8f0)
        result = process!(output, prepared, input, (input=second,))
        @test result.metadata == SampleMetadata(first; sequence=2, timestamp_nanoseconds=nothing,
            discontinuity=true)
        @test Array(output) == fill(5f0, extent)

        # A separately staged invocation can be discarded without adopting its data or metadata.
        fill!(input, 9f0)
        FilterGraphAlgorithms._process_admitted!(output, prepared, input,
            AdmittedSampleMetadata(true, first))
        discard!(prepared.workspace)
        fill!(input, 10f0)
        result = process!(output, prepared, input, (input=SampleMetadata(3),))
        @test result.metadata == SampleMetadata(second; sequence=3, discontinuity=false)
        @test Array(output) == fill(8f0, extent)

        @test reset!(prepared) === prepared
        result = process!(output, prepared, input, (input=first,))
        @test result.metadata == SampleMetadata(1; timestamp_nanoseconds=10)
        @test Array(output) == fill(-1f0, extent)

        zero_config = FrameDelayF32Configuration(; extent, delay_frames=0, initial_value=-1f0,
            input_schema=APPLIED_MODAL_COMMAND_V1, output_schema=APPLIED_MODAL_COMMAND_V1,
            metadata_mode="source-exposure")
        zero_delay = prepare_algorithm(FrameDelayF32, zero_config, device)
        @test capture_support(zero_delay, device) isa SupportsCapture
        @test process!(input, zero_delay, input, (input=first,)) === nothing
        @test Array(input) == fill(10f0, extent)
        shared = device_array(zeros(Float32, extent + 1))
        @test_throws ArgumentError process!(view(shared, 2:extent+1), zero_delay,
            view(shared, 1:extent))

        tick_config = FrameDelayF32Configuration(extent, 1, -1f0,
            APPLIED_MODAL_COMMAND_V1, APPLIED_MODAL_COMMAND_V1)
        tick_aligned = prepare_algorithm(FrameDelayF32, tick_config, device)
        @test capture_support(tick_aligned, device) isa SupportsCapture
        @test process!(output, tick_aligned, input) === nothing
        native = prepare_capture(CompleteTransition(), device, tick_aligned,
            (output,), (input,), status, Int32(1))
        fill!(input, 11f0)
        enqueue!(native)
        @test Array(output) == fill(10f0, extent)
        @test Array(frame_delay_history(tick_aligned.workspace)) == fill(10f0, extent, 1)
    end
end
