# Reuse the scientific fixtures loaded by runtests. Every replacement must
# produce the same coefficient order as the ordinary detached constructor.
@testset "Declared storage uses the prepared layout" begin
    FGA = FilterGraphAlgorithms
    function check(prepared::FGA.PreparedAlgorithm{D}, name) where {D}
        port = findfirst(p -> p.name === name, FGA.algorithm_ports(D))
        shape = prepared.formats[port].shape
        contract = FGA._parameter_reuse(prepared, Val(name))
        original = prepared.plan
        active = contract.storage(original)
        prior = copy(active)
        dest = similar(active)
        for scale in (1f0, -1f0)
            input = reshape(scale .* Float32.(1:prod(shape)), shape)
            expected = FGA._prepare_parameter_replacement(prepared, original, Val(name), input)
            candidate = FGA._InactiveParameter(input, dest)
            input[end] = NaN32
            @test_throws ArgumentError FGA._prepare_parameter_replacement(
                prepared, original, Val(name), candidate,
            )
            input[end] = scale * length(input)
            next = FGA._prepare_parameter_replacement(prepared, original, Val(name), candidate)
            fill!(input, 0f0)
            @test contract.storage(next) === dest
            @test dest == contract.storage(expected)
            @test active == prior
            if hasproperty(next, :fir)
                @test next.fir == expected.fir
            end
        end
    end

    prepare = FGA.prepare_algorithm
    readout = (detector_size=(2, 3), region_lines=2, block_lines=1, region_samples=3,
        detector_origins=[[1, 0]], detector_line_steps=[[-1, 0]], detector_sample_steps=[[0, 1]])
    for prepared in (
        PixelCalibrationTests.fixture_prepared(),
        PixelCalibrationF32Tests.prepare_pixels(),
        prepare(FGA.PixelCalibrationRowU16F32, FGA.PixelCalibrationRowU16F32Configuration(
            image_size=(2, 3), row_block_rows=1, initial_flat=nothing, initial_background=nothing)),
        prepare(FGA.PixelCalibrationReadoutU16F32, FGA.PixelCalibrationReadoutU16F32Configuration(;
            readout..., initial_flat=nothing, initial_background=nothing)),
    )
        check(prepared, :flat)
        check(prepared, :background)
    end

    sensing = FGA.ShackHartmannReadoutMeasurementBlockF32Configuration(;
        readout..., subaperture_size=(1, 1), subaperture_count=3,
        initial_subaperture_origins=[[0, 0], [0, 1], [0, 2]], coordinate_scale=1f0,
        pixel_threshold=0f0, flux_threshold=1f0, reference_slopes=nothing, active=nothing,
        measurements_schema="test.measurements/1", column_indices_schema="test.indices/1",
        measurement_count_schema="test.count/1",
    )
    for prepared in (
        ShackHartmannImageTests.shack_hartmann_prepared(),
        ShackHartmannWeightedCentroidTests.weighted_shack_hartmann_prepared(),
        ShackHartmannMeasurementBlockTests.prepared_fixture(),
        ShackHartmannWeightedMeasurementBlockTests.weighted_block_prepared(),
        ShackHartmannRowReconstructionTests.prepared_fixture(),
        prepare(FGA.ShackHartmannReadoutMeasurementBlockF32, sensing),
    )
        check(prepared, Symbol("reference-slopes"))
    end
    for prepared in (
        prepare(FGA.PyramidImageF32, PyramidImageTests.fixture_configuration("mean-valid-flux")),
        prepare(FGA.BiOEdgeImageF32, BiOEdgeImageTests.fixture_configuration()),
        prepare(FGA.CurvaturePairedImageF32, CurvaturePairedSignalTests.image_configuration()),
        prepare(FGA.CurvaturePairedChannelF32, CurvaturePairedSignalTests.channel_configuration()),
    )
        check(prepared, Symbol("reference-signal"))
    end
    check(prepare(FGA.ZernikePupilSignalF32, ZernikePupilSignalTests.fixture_configuration()),
        Symbol("reference-pupil-image"))
    check(SccPixelResidualTests.prepared_scc_pixel_residual(), Symbol("reference-image"))
    check(SccSpatialCarrierDemodulationTests.prepared_spatial_carrier_demodulation(;
        fir=Float32[0.33, 0.35, 0.68]), Symbol("reference-difference"))
end
