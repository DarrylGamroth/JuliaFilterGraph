module AmdParallelPupilTests

using AMDGPU, FilterGraphAlgorithms, FilterGraphs, Test

const FGA = FilterGraphAlgorithms
const FG = FilterGraphs
const HIPX = Base.get_extension(FGA, :FilterGraphAlgorithmsAMDGPUExt)

function pupil_graph(rows; ordered=false, parallel_sum=false, minimum_mean_pupil_intensity=nothing,
        pupil_mask=nothing)
    description = (
        nodes=[(name="pupil", label="pyramid-pupil-image-f32",
            config=(; image_size=(4rows, 1), pupil_size=(rows, 1),
                    pupil_origins=[[0, 0], [rows, 0], [2rows, 0], [3rows, 0]],
                    pupil_mask, ordered_sum=ordered, parallel_sum, minimum_mean_pupil_intensity))],
        links=Pair{String,String}[],
        inputs=["pupil:image"],
        outputs=["pupil:reconstruction-pixels", "pupil:mean-pupil-intensity"],
    )
    return prepare_graph(description; algorithms=(PyramidPupilImageF32,))
end

outputs(rows) = (var"reconstruction-pixels"=fill(71.0f0, 4, rows),
                 var"mean-pupil-intensity"=Float32[72])

@testset "AMDGPU parallel pupil mean matches the CPU tree and ordered validation" begin
    rows = 131
    pupil_mask = [row in (2, rows) for row in 1:rows]
    cpu = pupil_graph(rows; parallel_sum=true, pupil_mask)
    gpu = prepare_captured_graph(pupil_graph(rows; parallel_sum=true, pupil_mask), AMDGPU.device())
    adapter = only(gpu.nodes).adapter
    expected, actual = outputs(count(pupil_mask)), outputs(count(pupil_mask))
    @test adapter.mean! isa HIPX._ParallelPupilMean
    image = zeros(Float32, 4rows, 1)
    for large in (Float32(0x1p80), floatmax(Float32))
        image[1] = large
        image[257] = 1f0
        image[129] = -large
        image[2] = 21f0
        reference = FG.process!(expected, cpu, (; image))
        @test all(values(reference))
        @test FG.process!(actual, gpu, (; image)) === reference
        @test isequal(actual, expected)
        @test only(actual.var"mean-pupil-intensity") === Float32(21.0 / (4rows))
        @test only(Array(adapter.previous_gain)) === inv(only(actual.var"mean-pupil-intensity"))
    end
    image[3] = NaN32
    for (second, failure) in ((21f0, PyramidPixelImageNonFiniteInput),
            (floatmax(Float32), PyramidPixelImageNonFiniteMean))
        image[2] = second
        @test FG.process!(expected, cpu, (; image)) === failure
        @test FG.process!(actual, gpu, (; image)) === failure
        @test isequal(actual, expected)
        @test only(actual.var"mean-pupil-intensity") === Float32(21.0 / (4rows))
    end
end

@testset "AMDGPU low-flux rejection ($rows rows, ordered=$ordered, parallel=$parallel_sum)" for
        (rows, ordered, parallel_sum) in ((8, false, true), (1025, false, true))
    config = (; ordered, parallel_sum, minimum_mean_pupil_intensity=1f0)
    cpu = pupil_graph(rows; config...)
    gpu = prepare_captured_graph(pupil_graph(rows; config...), AMDGPU.device())
    adapter = only(gpu.nodes).adapter
    expected, actual = outputs(rows), outputs(rows)
    for (level, failure, mean, gain, pixels) in (
            (2f0, nothing, 2f0, 0.5f0, 0f0),
            (1f0, PyramidPixelImageInsufficientFlux, 2f0, 0.5f0, 0f0),
            (nextfloat(0f0), PyramidPixelImageInsufficientFlux, 2f0, 0.5f0, 0f0),
            (NaN32, PyramidPixelImageNonFiniteInput, 2f0, 0.5f0, 0f0),
            (4f0, nothing, 4f0, 0.25f0, 2f0))
        input = (image=fill(level, 4rows, 1),)
        reference = FG.process!(expected, cpu, input)
        @test isnothing(failure) ? all(values(reference)) : reference === failure
        @test FG.process!(actual, gpu, input) === reference
        @test isequal(actual, expected)
        @test only(actual.var"mean-pupil-intensity") === mean
        @test only(Array(adapter.previous_gain)) === gain
        @test all(==(pixels), actual.var"reconstruction-pixels")
    end
end
@testset "Calibrated four-pupil projection, tap=$tap" for tap in (true, false)
    description = (
        nodes=[
            (name="pupil", label="pyramid-pupil-image-f32",
                config=(image_size=(2, 4), pupil_size=(1, 2),
                    pupil_origins=[[0, 0], [1, 0], [0, 2], [1, 2]], pupil_mask=[true, true])),
            (name="project", label="dense-vector-reconstructor-f32",
                config=(input_count=8, output_count=1, initial_reconstructor=Float32.(1:8),
                    input_schema=PYRAMID_RECONSTRUCTION_PIXELS_V1,
                    reconstructor_schema=PWFS_RECONSTRUCTOR_V1,
                    output_schema=CONTROLLER_RESIDUAL_ERROR_V1)),
        ],
        links=["pupil:reconstruction-pixels" => "project:ordered-input"],
        inputs=["pupil:image"],
        outputs=tap ? ["project:output", "pupil:reconstruction-pixels"] : ["project:output"],
    )
    algorithms = (PyramidPupilImageF32, DenseVectorReconstructorF32)
    cpu = prepare_graph(description; algorithms)
    gpu = prepare_captured_graph(prepare_graph(description; algorithms), AMDGPU.device())
    # Unequal pixels distinguish pupil-major order from Julia's linear indexing.
    for graph in (cpu, gpu)
        out = (output=Float32[71],)
        tap && (out = merge(out, (var"reconstruction-pixels"=zeros(Float32, 4, 2),)))
        @test all(values(FG.process!(out, graph, (image=ones(Float32, 2, 4),))))
        @test only(out.output) == 0
        @test FG.process!(out, graph, (image=fill(NaN32, 2, 4),)) === PyramidPixelImageNonFiniteInput
        @test only(out.output) == 0
        image = Float32[1 2 3 4; 5 6 7 8]
        @test all(values(FG.process!(out, graph, (; image))))
        @test only(out.output) == 196
        tap && @test out.var"reconstruction-pixels" == Float32[1 2; 5 6; 3 4; 7 8]
    end
end
end
