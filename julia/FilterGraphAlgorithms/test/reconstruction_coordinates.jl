module ReconstructionCoordinates

using FilterGraphAlgorithms
using Test
import FilterGraphAlgorithms: process!, replace_parameter!

function calibrated(input, matrix, columns=4; coefficient_storage="fp32")
    return prepare_algorithm(DenseVectorReconstructorF32, DenseVectorReconstructorF32Configuration(;
        input_count=columns, output_count=1, input_schema=input, coefficient_storage,
        output_schema=CONTROLLER_RESIDUAL_ERROR_V1, reconstructor_schema=matrix,
        initial_reconstructor=columns == 4 ? Float32[1, 10, 100, 1000] : nothing))
end

function check_projection(run)
    # Same logical pairs as the row-major Rust fixture. A single column
    # permutation changes the expected decimal digits.
    pairs = Float32[1 2; 3 4]
    pixels = Float32[1, 2, 3, 4]
    for (input, matrix, signal, expected) in (
            (PYRAMID_I4Q_SIGNAL_V1, PYRAMID_I4Q_RECONSTRUCTOR_V1, pairs, 4231f0),
            (SHACK_HARTMANN_SLOPES_V1, SHWFS_RECONSTRUCTOR_V1, pairs, 4321f0),
            (PYRAMID_RECONSTRUCTION_PIXELS_V1, PWFS_RECONSTRUCTOR_V1, reshape(pixels, 4, 1), 4321f0),
            (SCC_SELECTED_PIXEL_RESIDUALS_V1, SCC_RECONSTRUCTOR_V1, pixels, 4321f0))
        prepared = calibrated(input, matrix)
        @test first(algorithm_formats(prepared)).shape == size(signal)
        run(prepared, signal, expected)
        replace_parameter!(prepared, :reconstructor, Float32[-1 -10 -100 -1000])
        run(prepared, signal, -expected)
    end
end

function cpu()
    structured_residuals()
    @testset "Calibrated measurement coordinates" begin
        @test_throws ArgumentError calibrated(PYRAMID_I4Q_SIGNAL_V1, SHWFS_RECONSTRUCTOR_V1)
        @test_throws ArgumentError calibrated(PYRAMID_I4Q_SIGNAL_V1,
            PYRAMID_I4Q_RECONSTRUCTOR_V1; coefficient_storage="fp16")
        @test_throws ArgumentError calibrated(SHACK_HARTMANN_SLOPES_V1, SHWFS_RECONSTRUCTOR_V1, 3)
        @test_throws ArgumentError calibrated(CONTROLLER_RESIDUAL_ERROR_V1, SCC_RECONSTRUCTOR_V1)
        check_projection() do prepared, signal, expected
            output = Float32[71]
            @test process!(output, prepared, signal) === nothing
            @test only(output) == expected
            invalid = copy(signal)
            invalid[end] = NaN32
            @test process!(output, prepared, invalid) === DenseReconstructionNonFiniteInput
            @test only(output) == expected
            invalid[end] = floatmax(Float32)
            @test process!(output, prepared, invalid) === DenseReconstructionNonFiniteOutput
            @test process!(output, prepared, signal) === nothing
            @test only(output) == expected
        end
    end
end

function structured_residuals()
    @testset "Structured SCC selection and dense replacement" begin
        prepared = prepare_algorithm(DenseVectorReconstructorF32, DenseVectorReconstructorF32Configuration(
            input_count=2, output_count=2, input_schema=SCC_SELECTED_PIXEL_RESIDUALS_V1,
            output_schema=CONTROLLER_RESIDUAL_ERROR_V1, reconstructor_schema=SCC_RECONSTRUCTOR_V1,
            coefficient_storage="structured-fp32", initial_reconstructor=Float32[1 0; 0 1]))
        signal = Float32[3, -7]
        output = similar(signal)
        @test process!(output, prepared, signal) === nothing
        @test output == signal
        replace_parameter!(prepared, :reconstructor, Float32[1 2; 3 4])
        @test process!(output, prepared, signal) === nothing
        @test output == Float32[-11, -19]
    end
end

function device(device, upload, synchronize)
    F = FilterGraphAlgorithms
    @testset "Captured measurement coordinates" begin
        check_projection() do prepared, signal, expected
            input, output, status = upload(signal), upload(Float32[71]), upload(Int32[0])
            captured = F.prepare_capture(CompleteTransition(), device, prepared, (output,),
                (input,), status, Int32(1))
            for failure in (nothing, DenseReconstructionNonFiniteInput, DenseReconstructionNonFiniteOutput, nothing)
                sample = copy(signal)
                failure === DenseReconstructionNonFiniteInput && (sample[end] = NaN32)
                failure === DenseReconstructionNonFiniteOutput && (sample[end] = floatmax(Float32))
                copyto!(input, sample)
                fill!(status, Int32(0))
                F.enqueue!(captured)
                synchronize()
                @test F.complete!(captured, only(Array(status))) === failure
                isnothing(failure) && @test only(Array(output)) == expected
            end
        end
    end
end

end
