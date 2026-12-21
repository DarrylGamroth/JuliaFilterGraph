module SatelliteSpotTests

using FilterGraphAlgorithms
using Test
import FilterGraphAlgorithms: process!, reset!

@testset "Chopped detector, square and calibrated carrier" begin
    points = Float64[31,17, 21,27, 11,17, 21,7]
    image = zeros(Float32, 32, 40)
    for (x,y) in eachcol(reshape(Int.(points), 2, :))
        image[y,x] = 100
        image[y+1,x] = image[y-1,x] = image[y,x-1] = image[y,x+1] = 20
    end
    options = (; image_size=size(image), input_schema="test.image/1", predictions_xy=points,
        carrier_xy=[0.125,0.25], search_px=2.0, aperture_px=2.0, background_px=3.0,
        min_snr=3.0, min_minor_px=0.0, saturation=500.0, max_interval_ns=UInt64(10))
    prepare(; kwargs...) = prepare_algorithm(SatelliteOrdersF32,
        SatelliteOrdersF32Configuration(; options..., kwargs...))
    @test_throws ArgumentError prepare(predictions_xy=points[1:6])
    @test_throws ArgumentError prepare(predictions_xy=repeat(points, 2))
    @test_throws ArgumentError prepare(carrier_xy=[0.5, 0.0])
    d = prepare()
    orders, event = zeros(40), zeros(UInt8, 1)
    f, u = ChoppedImageFringed, ChoppedImageUnfringed
    function expose(i, role; detector=d, generation=1)
        meta = SampleMetadata(i; timestamp_nanoseconds=10i, chopped_image_kind=role,
            exposure_duration_nanoseconds=10,
            acquisition_identity=SampleAcquisitionIdentity(ntuple(UInt8,16), generation, i))
        return process!(orders, event, detector, image, (image=meta,))
    end
    @test process!(orders, event, d, image, (image=nothing,)) === ChoppedImageMetadataMissing
    @test expose(1,f) === nothing && only(event) == 0
    @test expose(1,u) === ChoppedImageSequenceInvalid
    @test expose(2,u) === nothing && only(event) == 2
    @test all(iszero, orders[8:10:end])
    @test orders[2:5] == [31,17,180,0]
    single = AperturePhotometryPlan(size(image), points[1:2]; search_px=2.0,
        aperture_px=2.0, background_px=3.0, min_snr=3.0, min_minor_px=0.0, saturation=500.0)
    out = measure_apertures!(zeros(10), single, image)
    @test out[1:7] == orders[1:7] && out[8] == 8 && all(isnan, out[9:10])
    @test_throws DimensionMismatch measure_apertures!(zeros(9), single, image)
    @test_throws DimensionMismatch measure_apertures!(out, single, transpose(image))
    @test_throws DimensionMismatch measure_apertures!(out, single, image, transpose(image))
    shared = Float64.(image)
    @test_throws ArgumentError measure_apertures!(view(shared,1:10), single, shared)
    setprecision(BigFloat, 256) do
        plan = AperturePhotometryPlan(size(image), points[1:2]; search_px=BigFloat(2),
            aperture_px=2.0, background_px=3.0, min_snr=3.0, min_minor_px=0.0, saturation=500.0)
        high = measure_apertures!(zeros(BigFloat, 10), plan, image)
        @test high[1] == 0
        @test high[6] == high[7] == sqrt(BigFloat(2)/9)
        @test orders[6:7] == Float64.(high[6:7])
    end
    square = prepare_algorithm(SatelliteGridF64, SatelliteGridF64Configuration(
        radii_lod=[5.0], spot_fractions=[0.01], max_residual_px=0.1, lambda_over_d_mas=40.0))
    grid = zeros(9)
    process!(grid, square, orders)
    @test grid == [0,21,17,2,0,0,180,18000,20]
    basis = (; families=1, cosine=repeat([1.0,0.0],4), sine=repeat([0.0,1.0],4),
        intensity=zeros(8), healthy_excursion=[0.01], healthy_residual=[0.01], probability=0.5)
    reference(; kwargs...) = prepare_algorithm(SatelliteReferenceF64,
        SatelliteReferenceF64Configuration(; basis..., kwargs...))
    @test_throws ArgumentError reference(sine=basis.cosine)
    ref = reference()
    health = zeros(8)
    process!(health, ref, orders, grid)
    @test health[1:2] == [2,0] && isnan(health[3])
    orders[9:10:end] .= 1
    process!(health, ref, orders, grid)
    @test health == [1,1,0,0,0,0,1,1]
    orders[9] = -1
    process!(health, ref, orders, grid)
    @test health[1] == 3
    orders[2] += 1
    process!(grid, square, orders)
    @test grid[1] == 2 && isnan(grid[2])
    process!(health, ref, orders, grid)
    @test health[1] == 0 && all(isnan, health[2:end])

    @test expose(3,f) === nothing
    reset!(d)
    @test expose(4,u) === nothing && only(event) == 1 && orders[8] == 8
    @test expose(5,ChoppedImageMixed) === nothing && only(event) == 3
    @test expose(6,f) === nothing && expose(8,u) === nothing && only(event) == 1
    @test expose(9,f) === nothing && expose(1,u; generation=2) === nothing && only(event) == 1
    no_carrier = prepare(carrier_xy=Float64[])
    @test expose(1,f; detector=no_carrier) === nothing
    @test expose(2,u; detector=no_carrier) === nothing && only(event) == 1
    for (i, (v, code)) in enumerate(((NaN,1), (500,2), (100,0)))
        image[17,31] = v
        @test expose(i+1,u; generation=2) === nothing && orders[1] == code
    end
    fill!(image, 0)
    @test expose(5,u; generation=2) === nothing && orders[1] == 3
end
end
