import FilterGraphAlgorithms: process!, reset!

function run_exposure_mean_device_tests(device, device_array)
    @testset "Resident exposure mean" begin
        extent = 513
        config = ExposureMeanF32Configuration(; extent, fast_period_ns=3,
            slow_period_ns=5, exposure_ns=5, schema="test/exposure/1")
        prepared = prepare_algorithm(ExposureMeanF32, config, device)
        @test capture_support(prepared, device) isa NoCapture
        output = device_array(fill(-1f0, extent))
        first = device_array(fill(1f0, extent))
        second = device_array(fill(3f0, extent))
        invalid = fill(3f0, extent)
        invalid[end] = NaN
        domain = ntuple(_ -> UInt8(1), 16)
        first_identity = SampleAcquisitionIdentity(domain, 7, 0)
        second_identity = SampleAcquisitionIdentity(domain, 8, 0)

        @test !process!(output, prepared, first, (input=SampleMetadata(0),)).complete
        @test process!(output, prepared, device_array(invalid), (input=SampleMetadata(1),)) ===
            ExposureMeanNonFiniteInput
        @test Array(output) == fill(-1f0, extent)
        first_mean = process!(output, prepared, second, (input=SampleMetadata(1),)).metadata
        @test first_mean == SampleMetadata(0; terminal=true)
        @test exposure_mean_metadata(first_mean, 0, first_identity) ==
            SampleMetadata(first_mean; acquisition_identity=first_identity)
        @test Array(output) == fill(1.8f0, extent)
        @test !process!(output, prepared, second, (input=SampleMetadata(2),)).complete
        second_mean = process!(output, prepared, first, (input=SampleMetadata(3),)).metadata
        @test second_mean == SampleMetadata(1; terminal=true)
        @test exposure_mean_metadata(second_mean, 0, first_identity) === nothing
        @test exposure_mean_metadata(second_mean, 1, second_identity) ==
            SampleMetadata(second_mean; acquisition_identity=second_identity)
        @test Array(output) == fill(2.6f0, extent)
        reset!(prepared)
        @test !process!(output, prepared, first, (input=SampleMetadata(0),)).complete
    end
end
