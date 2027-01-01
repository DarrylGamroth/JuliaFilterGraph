module WhitenedPyramidTests
using Test, FilterGraphAlgorithms
import FilterGraphAlgorithms: process!

@testset "Pyramid whitening and fixed-zero physical order" begin
    config = PyramidWhiteningU16F32Configuration(image_size=(4, 4), pupil_size=(2, 2),
        pupil_origins=[[0, 0], [0, 2], [2, 0], [2, 2]],
        output_schema="org.example.signal/1", calibration_schema="org.example.calibration/1")
    p = prepare_algorithm(PyramidWhiteningU16F32, config)
    raw = UInt16[1 2 0 0; 3 4 0 0; 0 0 0 0; 0 0 0 0]
    coeff = vcat(zeros(Float32, 16), ones(Float32, 4), zeros(Float32, 4), 2f0)
    coeff[2] = 1
    replace_parameter!(p, :whitening, coeff)
    out = zeros(Float32, 8)
    @test isnothing(process!(out, p, raw))
    @test out == Float32[2, 6, 2, 8, 2, 6, 2, 8]
    coeff[2] = NaN
    @test_throws ArgumentError replace_parameter!(p, :whitening, coeff)
    @test isnothing(process!(out, p, raw))
    @test out == Float32[2, 6, 2, 8, 2, 6, 2, 8]

    # Validate edited origins before indexing or publishing any site.
    p.plan.regions.origins[4] = (3, 2)
    @test_throws ArgumentError process!(out, p, raw)
    @test out == Float32[2, 6, 2, 8, 2, 6, 2, 8]

    make_map(fixed) = prepare_algorithm(FixedZeroVdmToPdmF32,
        FixedZeroVdmToPdmF32Configuration(physical_count=5, fixed_sites=fixed,
            input_schema="org.example.active/1", output_schema="org.example.physical/1"))
    result = fill(NaN32, 5)
    @test isnothing(process!(result, make_map([4, 2]), Float32[1, -2, 3]))
    @test result == Float32[1, 0, -2, 0, 3]
    @test_throws ArgumentError make_map([1, 1])
    @test_throws ArgumentError make_map([0, 4])
end
end
