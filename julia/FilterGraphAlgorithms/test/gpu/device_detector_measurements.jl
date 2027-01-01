using Test, FilterGraphAlgorithms

function resident_replay(adapter, record, status, synchronize)
    # Compile the launches without publishing a sample or advancing state.
    fill!(status, Int32(1))
    FilterGraphAlgorithms.enqueue!(adapter)
    synchronize()
    replay = record(() -> FilterGraphAlgorithms.enqueue!(adapter))
    fill!(status, Int32(0))
    return replay
end

function test_resident_detector_measurements(device, upload, synchronize, record)
    test_resident_photometry(device, upload, synchronize, record)
    F = FilterGraphAlgorithms
    detector = reshape(Float32.(1:20), 4, 5)
    origins = [[0, 1], [2, 3]]
    weighted = WeightedCenterOfGravityF32Configuration(pixel_count=3,
        initial_coordinates=[Float32[0,0], Float32[1,0], Float32[2,1]], initial_weights=Float32[0,1,2])
    signed = PixelCalibrationF32Configuration(image_size=(4,5), input_schema="raw-f32/1",
        initial_flat=fill(2f0,20), initial_background=ones(Float32,20))
    flux_detector = reshape(UInt16[mod(65521 * i, 65536) for i in 1:(39 * 42)], 39, 42)
    cases = (
        (RegionExtractionF32, RegionExtractionF32Configuration(image_size=(4,5), region_size=(2,2),
            origins=origins), (detector,), (zeros(Float32,2,2,2),)),
        (PyramidPupilFluxU16F64, PyramidPupilFluxU16F64Configuration(image_size=(4,5), pupil_size=(2,2),
            pupil_origins=[[0,0],[2,0],[0,3],[2,3]]), (UInt16.(detector),), (zeros(Float64,4),)),
        (PyramidPupilFluxU16F64, PyramidPupilFluxU16F64Configuration(image_size=(39,42),
            pupil_size=(17,19), pupil_origins=[[1,1],[20,2],[3,22],[22,23]]),
            (flux_detector,), (zeros(Float64,4),)),
        (WeightedCenterOfGravityF32, weighted, (Float32[1,2,4],),
            (zeros(Float32,2), Float32[0], Bool[false])),
        (ShackHartmannSummaryF32, ShackHartmannSummaryF32Configuration(subaperture_count=256),
            (hcat([floatmax(Float32); ones(Float32, 254); -floatmax(Float32)],
                ones(Float32, 256)), ones(Float32, 256), fill(true, 256)), (zeros(Float32, 8),)),
        (ShackHartmannSummaryF32, ShackHartmannSummaryF32Configuration(subaperture_count=3),
            (Float32[3 4; 0 0; -3 4], Float32[2,NaN,4], Bool[true,false,true]), (zeros(Float32,8),)),
        (PixelCalibrationF32, signed, (detector,), (zeros(Float32,4,5),)),
    )
    @testset "Resident detector measurements on $device" begin
        for (decl, config, inputs, outputs) in cases
            p = prepare_algorithm(decl, config)
            raw = map(upload, inputs)
            result = map(upload, outputs)
            status = upload(Int32[0])
            captured = F.prepare_capture(CompleteTransition(), device, p, result, raw, status, Int32(1))
            replay = resident_replay(captured, record, status, synchronize)
            @test F.process!(outputs..., p, inputs...) === nothing
            replay()
            synchronize()
            @test only(Array(status)) == 0
            @test all(map((a,b) -> isequal(a, Array(b)), outputs, result))
            for output in result
                fill!(output, one(eltype(output)))
            end
            fill!(status, Int32(747))
            replay()
            synchronize()
            @test only(Array(status)) == 747
            @test all(output -> all(isone, Array(output)), result)
            if decl === PixelCalibrationF32
                bad = copy(only(inputs))
                bad[1:2] = [floatmax(Float32), NaN32]
                for failure in (F.PixelCalibrationNonFiniteOutput, F.PixelCalibrationNonFiniteInput)
                    fill!(status, Int32(0))
                    copyto!(only(raw),bad)
                    replay()
                    synchronize()
                    @test F.complete!(captured, only(Array(status))) === failure
                    @test all(isone, Array(only(result)))
                    bad[1] = 1f0
                end
            end
        end
    end
end

function test_resident_photometry(device, upload, synchronize, record)
    test_aperture_scan_order(device, upload, synchronize, record)
    F = FilterGraphAlgorithms
    @testset "Raw and calibrated aperture photometry on $device" begin
        shape = (32, 40)
        config = (; image_size=shape, input_schema="test/image/1",
            predictions_xy=[6.0, 6.0, 28.25, 18.5], search_px=2.0, aperture_px=2.0,
            background_px=3.0, min_snr=3.0, min_minor_px=0.0)
        camera = prepare_algorithm(AperturePhotometryU16,
            AperturePhotometryU16Configuration(; config..., saturation=500.0))
        photometry = prepare_algorithm(AperturePhotometryF32,
            AperturePhotometryF32Configuration(; config..., saturation=0.0))
        calibration = prepare_algorithm(PixelCalibrationU16F32,
            PixelCalibrationU16F32Configuration(image_size=shape,
                initial_flat=fill(2f0, prod(shape)), initial_background=ones(Float32, prod(shape))))
        image = ones(UInt16, shape)
        raw, pixels = upload(image), upload(zeros(Float32, shape))
        adu, calibrated = upload(zeros(14)), upload(zeros(14))
        status = upload(Int32[0])
        bind(p, out, input, i) = F.prepare_capture(CompleteTransition(), device,
            p, (out,), (input,), status, Int32(i))
        stages = (bind(camera, adu, raw, 1), bind(calibration, pixels, raw, 2),
            bind(photometry, calibrated, pixels, 3))
        launch() = foreach(F.enqueue!, stages)
        launch()
        synchronize()
        replay = record(launch)
        for peak in (100, 500, 0, 100)
            fill!(image, 1)
            if peak != 0
                image[6,6] += peak
                image[6,5] = image[6,7] = image[5,6] = image[7,6] = 21
            end
            image[18,28] = 81
            copyto!(raw, image)
            replay()
            synchronize()
            @test only(Array(status)) == 0
            expected = zeros(14)
            F.process!(expected, camera, image)
            @test isequal(Array(adu), expected)
            F.process!(expected, photometry, 2f0 .* (Float32.(image) .- 1f0))
            @test isequal(Array(calibrated), expected)
            if peak == 100
                @test expected[1:5] == [0, 6, 6, 360, 0]
            end
        end
        fill!(status, Int32(747))
        fill!(calibrated, 1.0)
        replay()
        synchronize()
        @test all(isone, Array(calibrated))
    end
end

function test_aperture_scan_order(device, upload, synchronize, record)
    F = FilterGraphAlgorithms
    @testset "Aperture scan order across 32 rows on $device" begin
        plan = prepare_algorithm(AperturePhotometryF32, AperturePhotometryF32Configuration(
            image_size=(80,96), input_schema="test/pixels/1", predictions_xy=[38.0,38.0],
            search_px=17.0, aperture_px=10.0, background_px=20.0,
            min_snr=1.0, min_minor_px=0.0, saturation=500.0))
        image = zeros(Float32, 80, 96)
        for row in (21,55)
            image[row,38] = 100
            image[row-1,38] = image[row+1,38] = image[row,37] = image[row,39] = 20
        end
        input, output, status = upload(image), upload(zeros(7)), upload(Int32[0])
        stage = F.prepare_capture(CompleteTransition(), device, plan, (output,), (input,), status, Int32(1))
        replay = resident_replay(stage, record, status, synchronize)
        # Exercise competing errors both between batches and within one ballot.
        for (a,b,code) in ((100,0,0), (500,NaN32,2), (NaN32,500,1),
                (Inf32,500,1), (500,Inf32,2))
            image[55,38], image[22,39] = a, b
            if isinf(a) || isinf(b)
                image[35,38], image[36,38] = a, b
            end
            expected = zeros(7)
            F.process!(expected, plan, image)
            @test expected[1] == code
            if iszero(code)
                @test expected[3] == 21
            end
            copyto!(input, image)
            replay()
            synchronize()
            @test isequal(Array(output), expected)
        end
        # Two opposite perturbations in the 940-pixel annulus give a
        # zero-mean residual with nonzero variance across the row boundary.
        for level in (0f0, 50f0)
            fill!(image, level)
            image[38, 38] += 100
            for (r, c) in ((37, 38), (39, 38), (38, 37), (38, 39))
                image[r, c] += 20
            end
            image[20, 38] += 40
            image[56, 38] -= 40
            copyto!(input, image)
            err = sqrt(3200 / 939 * 317 * (1 + 317 / 940))
            width = sqrt(40 / 180)
            expected = [0, 38, 38, 180, err, width, width]
            replay()
            synchronize()
            measured = Array(output)
            # The portable Welford mean rounds one ulp high at level 50.
            # Subtracting it at every aperture pixel propagates that error.
            @test abs(measured[4] - expected[4]) <= max(1e-12, 317 * eps(Float64(level)))
            @test measured[1] == 0
            for k in (2, 3, 5, 6, 7)
                @test isapprox(measured[k], expected[k]; atol=1e-12, rtol=0)
            end
            replay()
            synchronize()
            @test measured == Array(output)
        end
        # The centroid moves 0.4 pixels along one axis. The second disk
        # includes (20, 3) but excludes (20, 4) relative to the old center.
        for vertical in (false, true), (offset, code) in ((4, 0), (3, 1), (4, 0))
            at = (x, y) -> vertical ? CartesianIndex(38+x, 38+y) : CartesianIndex(38+y, 38+x)
            fill!(image, 0)
            image[at(0, 0)] = 100
            image[at(1, 0)] = 80
            image[at(0, 1)] = image[at(0, -1)] = 10
            image[at(20, offset)] = NaN32
            expected = zeros(7)
            F.process!(expected, plan, image)
            @test expected[1] == code
            copyto!(input, image)
            replay()
            synchronize()
            @test isequal(Array(output), expected)
        end
    end
end
