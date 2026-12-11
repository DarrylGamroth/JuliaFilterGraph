module PyramidOrderedCaptureTests

using CUDA, FilterGraphAlgorithms, FilterGraphs, Test

const FGA = FilterGraphAlgorithms
const FG = FilterGraphs
const CUDAX = Base.get_extension(FGA, :FilterGraphAlgorithmsCUDAExt)

function pupil_graph(rows; ordered)
    description = (
        nodes=[(name="pupil", label="pyramid-pupil-image-f32",
            config=(image_size=(4rows, 1), pupil_size=(rows, 1),
                    pupil_origins=[[0, 0], [rows, 0], [2rows, 0], [3rows, 0]],
                    pupil_mask=nothing))],
        links=Pair{String,String}[],
        inputs=["pupil:image"],
        outputs=["pupil:reconstruction-pixels", "pupil:mean-pupil-intensity"],
    )
    graph = prepare_graph(description; algorithms=(PyramidPupilImageF32,))
    prepared = only(graph.nodes).prepared
    prepared.plan = FGA.PyramidPixelImagePlan(prepared.plan, ordered)
    return graph
end

outputs(rows) = (var"reconstruction-pixels"=fill(71.0f0, 4, rows),
                 var"mean-pupil-intensity"=Float32[72])

@testset "CUDA explicit pupil order preserves the two-exposure overflow decision" begin
    rows = 256
    cpu = pupil_graph(rows; ordered=true)
    gpu = prepare_captured_graph(pupil_graph(rows; ordered=true), CUDA.device())
    ordinary = prepare_captured_graph(pupil_graph(rows; ordered=false), CUDA.device())
    adapter = only(gpu.nodes).adapter
    first = fill(Float32(0x1p-17), 4rows, 1)
    first[1] = 512f0
    second = zeros(Float32, 4rows, 1)
    second[1] = Float32(0x1p127)
    third = ones(Float32, 4rows, 1)
    expected, actual, default = outputs(rows), outputs(rows), outputs(rows)
    for (image, failure, mean, gain, pixels) in (
            (first, nothing, 0.5f0, 2f0, 0f0),
            (second, PyramidPixelImageNonFiniteOutput, 0.5f0, 2f0, 0f0),
            (third, nothing, 1f0, 1f0, 2f0))
        input = (; image)
        reference = FG.process!(expected, cpu, input)
        @test FG.process!(actual, gpu, input) === reference
        @test isnothing(failure) ? all(values(reference)) : reference === failure
        @test isequal(actual, expected)
        @test only(actual.var"mean-pupil-intensity") === mean
        @test only(Array(adapter.previous_gain)) === gain
        @test all(==(pixels), actual.var"reconstruction-pixels")
    end
    @test all(values(FG.process!(default, ordinary, (image=first,))))
    @test only(default.var"mean-pupil-intensity") > 0.5f0
    @test all(values(FG.process!(default, ordinary, (image=second,))))
    @test all(isfinite, default.var"reconstruction-pixels")
    FG.reset!(gpu)
    @test all(values(FG.process!(actual, gpu, (image=third,))))
    @test all(iszero, actual.var"reconstruction-pixels")
end

@testset "CUDA ordered mean carries the Float32 prefix across shared tiles" begin
    rows = 1025
    cpu = pupil_graph(rows; ordered=true)
    gpu = prepare_captured_graph(pupil_graph(rows; ordered=true), CUDA.device())
    expected, actual = outputs(rows), outputs(rows)
    ordinary = fill(Float32(0x1p-17), 4rows, 1)
    ordinary[1] = 512f0
    overflow = zeros(Float32, size(ordinary))
    overflow[2048:2049] .= floatmax(Float32)
    overflow[2050] = NaN32
    nonfinite = copy(overflow)
    nonfinite[2048] = NaN32
    for (image, failure) in (
            (ordinary, nothing),
            (overflow, PyramidPixelImageNonFiniteMean),
            (nonfinite, PyramidPixelImageNonFiniteInput),
            (ordinary, nothing))
        input = (; image)
        reference = FG.process!(expected, cpu, input)
        @test FG.process!(actual, gpu, input) === reference
        @test isnothing(failure) ? all(values(reference)) : reference === failure
        @test isequal(actual, expected)
    end
end

@testset "CUDA ordered mean retains the bounded next-exposure gain" begin
    rows = 1025
    prepared = only(pupil_graph(rows; ordered=true).nodes).prepared
    image = CUDA.zeros(Float32, 4rows, 1)
    pixels = CUDA.zeros(Float32, 4, rows)
    mean_output, status = CUDA.zeros(Float32, 1), CUDA.zeros(Int32, 1)
    original = FGA.prepare_capture(CompleteTransition(), CUDA.device(), prepared,
        (pixels, mean_output), (image,), status, Int32(1))
    bounded = CUDAX._prepare_bounded_validation(original, (CUDAX._PixelBounds(16.0, -2),))
    @test bounded.validate! isa CUDAX._BoundedPupil
    FGA.enqueue!(bounded)
    CUDA.synchronize()
    graph = CUDA.capture(() -> FGA.enqueue!(bounded))
    count = Ref{Csize_t}(0)
    CUDA.CUDACore.cuGraphGetNodes(graph, C_NULL, count)
    @test count[] == 2
    executable = CUDA.instantiate(graph)
    for (value, expected) in ((2f0, 0f0), (8f0, 4f0))
        fill!(image, value)
        CUDA.launch(executable)
        @test only(Array(status)) == 0
        @test all(==(expected), Array(pixels))
        @test only(Array(bounded.previous_gain)) === inv(value)
    end
end

end
