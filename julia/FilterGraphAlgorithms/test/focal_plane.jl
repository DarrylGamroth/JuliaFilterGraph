module FocalPlaneTests
using FilterGraphAlgorithms, Test
import FilterGraphAlgorithms: process!

function register(xy; fraction=0.01)
    prepare_algorithm(FocalPlaneRegistrationF64, FocalPlaneRegistrationF64Configuration(;
        reference_xy_lod=xy, max_residual_px=0.1, spot_fraction=fraction, lambda_over_d_mas=48.0))
end

@testset "Independent photometry and similarity registration" begin
    for (node, config, T) in ((AperturePhotometryF32, AperturePhotometryF32Configuration, Float32),
            (AperturePhotometryU16, AperturePhotometryU16Configuration, UInt16))
        image = zeros(T, 32, 40)
        image[9,13] = 100
        image[9,12] = image[9,14] = image[8,13] = image[10,13] = 20
        args = (; image_size=size(image), input_schema="test/camera/1", predictions_xy=[13.,9.],
            search_px=2., aperture_px=2., background_px=3., min_snr=3., min_minor_px=0.,
            saturation=500.)
        plan = prepare_algorithm(node, config(; args...))
        @test algorithm_property_policy(node) isa RuntimeDeclaredProperties
        @test isempty(required_sample_metadata(plan, :image))
        out = zeros(7)
        process!(out, plan, image)
        @test out[1:5] == [0,13,9,180,0]
        @test out[6:7] ≈ fill(sqrt(2/9), 2)
        transform = (; dx=5.0, dy=0.0, cosine=1.0, sine=0.0)
        replace = FilterGraphAlgorithms.replace_properties
        moved = replace(plan.plan, transform)
        @test moved.active.predictions == [(18.0, 9.0)]
        @test replace(moved, transform).active.predictions == moved.active.predictions
        @test_throws ArgumentError replace(moved, (; transform..., dx=500.0))
        @test_throws ArgumentError replace(moved, (; transform..., cosine=0.0))
        image[9,13] = 500
        process!(out, plan, image)
        @test out[1] == 2 && all(isnan, out[2:end])
        @test_throws ArgumentError prepare_algorithm(node, config(; args..., predictions_xy=[2.,2.]))
        if T == UInt16
            @test_throws ArgumentError prepare_algorithm(node, config(; args..., saturation=0.))
        end
    end
    @test_throws ArgumentError register([1.,1.])
    @test_throws ArgumentError register([2.,1.,2.,1.])
    @test_throws ArgumentError register([2.,1.,Inf,2.])
    for n in (2,3,4,6)
        xy = Float64[1,2, 3,-1, -2,0, -4,3, 0,1, 6,-1][1:2n]
        # Exact signed similarity (3 - 4i) about a non-centroid reference origin.
        input = zeros(7n)
        for (k,(x,y)) in enumerate(eachcol(reshape(xy,2,n)))
            input[7k-5:7k-3] .= (30+3x+4y, 40+3y-4x, 150)
        end
        out = zeros(9)
        plan = register(xy)
        process!(out, plan, input)
        @test out ≈ [0,30,40,5,rad2deg(atan(-4,3)),0,150,15000,9.6] atol=1e-11
        input[1] = 3
        process!(out, plan, input)
        @test out[1] == 1 && all(isnan, out[2:end])
        input[1] = 0
        process!(out, register(xy; fraction=0.), input)
        @test out[1] == 0 && isnan(out[8])
        if n > 2
            input[2] += 4
            process!(out, plan, input)
            @test out[1] == 2 && out[6] > 0.1 && isnan(out[2])
        end
    end
end
end
