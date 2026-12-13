using CUDA, FilterGraphAlgorithms, FilterGraphs, KernelAbstractions, Test
import cuTile

CUDA.functional() || error("CUDA hardware is required for feedback tuning tests")
CUDA.allowscalar(false)

# Run the same two-node capture and retention checks with cuTile enabled.
include("two_column_reconstruction_capture.jl")

module FeedbackTuningTests

using CUDA, FilterGraphAlgorithms, Test
import FilterGraphAlgorithms: CompleteTransition, enqueue!, prepare_capture
const F = FilterGraphAlgorithms
const X = Base.get_extension(F, :FilterGraphAlgorithmsCUDAExt)
const Tiles = Base.get_extension(F, :FilterGraphAlgorithmsCuTileExt)

function feedback(matrix)
    m, n = size(matrix)
    config = DenseVectorReconstructorF32Configuration(;
        input_count=n, output_count=m, initial_reconstructor=nothing,
        input_schema=NATIVE_PDM_CONSTRAINT_FEEDBACK_V1,
        output_schema=CONTROLLER_CONSTRAINT_FEEDBACK_V1,
        reconstructor_schema="org.example.feedback/1")
    p = prepare_algorithm(DenseVectorReconstructorF32, config)
    replace_parameter!(p, :reconstructor, matrix)
    return prepare_capture(CompleteTransition(), CUDA.device(), p,
        (CUDA.fill(7f0, m),), (CUDA.fill(1f0, n),), CUDA.fill(Int32(17), 1), Int32(4))
end

@testset "Private tuning and fixed captures" begin
    @test !Tiles._supported_shape(1 << 24, 1 << 24)
    @test !Tiles._supported_shape(1, 1 << 31)
    for (m, n) in ((9, 129), (3, 519))
        matrix = zeros(Float32, m, n)
        matrix[:, 4] .= 2.0f0^60
        matrix[:, 2] .= 1
        matrix[:, 20] .= -2.0f0^60
        matrix[:, end] .= 2:(m + 1)
        caller = CUDA.stream()
        c = feedback(matrix)
        @test CUDA.stream() === caller
        @test Array(c.input) == ones(Float32, n)
        @test Array(c.output) == fill(7f0, m)
        @test Array(c.reconstructor) == permutedims(matrix)
        @test only(Array(c.frame_status)) == 17
        expected = setprecision(BigFloat, 640) do
            Float32.(BigFloat.(matrix) * ones(BigFloat, n))
        end
        # Force both tile choices independently of the measured winner.
        for warps in (nothing, 1)
            kernel = Tiles._compile(c, warps)
            candidate = X._feedback_adapter(c, kernel, c.input, copy(c.reconstructor),
                c.output, c.frame_status)
            @test !Tiles._qualify!(candidate, ones(Float32, n), zeros(Float32, m))
            @test Tiles._qualify!(candidate, ones(Float32, n), expected)
            # A half-ULP above floatmax rounds to infinity. Its predecessor
            # still rounds to floatmax after the FP64 sum.
            h = zeros(Float32, n, m)
            h[1:2, :] .= 1
            copyto!(candidate.reconstructor, h)
            x = zeros(Float32, n)
            x[1] = nextfloat(0f0)
            @test Tiles._run!(candidate, x) == 0
            @test Array(c.output) == fill(nextfloat(0f0), m)
            x[1] = floatmax(Float32)
            x[2] = prevfloat(2f0^103)
            @test Tiles._run!(candidate, x) == 0
            @test Array(c.output) == fill(floatmax(Float32), m)
            x[2] = 2f0^103
            @test Tiles._run!(candidate, x) == c.output_failure
            @test Tiles._run!(candidate, x, Int32(17)) == 17
            copyto!(candidate.reconstructor, c.reconstructor)
            fill!(c.input, 1)
            fill!(c.frame_status, 0)
            enqueue!(candidate)
            CUDA.synchronize()
            stream = CUDA.CuStream(; flags=CUDA.STREAM_NON_BLOCKING)
            graph = CUDA.stream!(stream) do
                CUDA.capture(() -> enqueue!(candidate))
            end
            @test length(CUDA.CUDACore.nodes(graph)) == 1
            exec = CUDA.CUDACore.instantiate(graph)
            GC.@preserve candidate begin
                for (last, failure) in ((1f0, 0), (floatmax(Float32), c.output_failure),
                        (Inf32, c.input_failure), (NaN32, c.input_failure), (1f0, 0))
                    x = ones(Float32, n)
                    x[end] = last
                    copyto!(c.input, x)
                    fill!(c.frame_status, 0)
                    CUDA.CUDACore.launch(exec)
                    @test only(Array(c.frame_status)) == failure
                    if iszero(failure)
                        @test isequal(Array(c.output), expected)
                    end
                end
            end
        end
    end
end

end
