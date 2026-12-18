module PyramidOrderedCaptureTests

using CUDA, FilterGraphAlgorithms, FilterGraphs, Test

const FGA = FilterGraphAlgorithms
const FG = FilterGraphs
const CUDAX = Base.get_extension(FGA, :FilterGraphAlgorithmsCUDAExt)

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

@testset "CUDA parallel pupil mean matches the CPU tree and ordered validation" begin
    rows = 131
    pupil_mask = [row in (2, rows) for row in 1:rows]
    cpu = pupil_graph(rows; parallel_sum=true, pupil_mask)
    gpu = prepare_captured_graph(pupil_graph(rows; parallel_sum=true, pupil_mask), CUDA.device())
    adapter = only(gpu.nodes).adapter
    expected, actual = outputs(count(pupil_mask)), outputs(count(pupil_mask))
    @test adapter.mean! isa CUDAX._ParallelPupilMean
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

@testset "CUDA low-flux rejection ($rows rows, ordered=$ordered, parallel=$parallel_sum)" for
        (rows, ordered, parallel_sum) in ((8, false, false), (128, false, false),
            (1025, false, false), (8, true, false), (8, false, true))
    config = (; ordered, parallel_sum, minimum_mean_pupil_intensity=1f0)
    cpu = pupil_graph(rows; config...)
    gpu = prepare_captured_graph(pupil_graph(rows; config...), CUDA.device())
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

function calibrated_ordered_graph(columns, coefficient; public_pixels=false, filtered=false,
        parallel_sum=false, minimum_mean_pupil_intensity=nothing)
    shape = (2, 2columns)
    matrix = zeros(Float32, 4columns)
    matrix[1] = coefficient
    outputs = Union{String,Pair{Symbol,String}}[
        :reconstructed => "reconstruct:output", "measure:mean-pupil-intensity",
    ]
    public_pixels && push!(outputs, "measure:reconstruction-pixels")
    description = (
        nodes=[
            (name="calibrate", label="pixel-calibration-u16-f32",
                config=(image_size=shape, initial_flat=fill(Float32(0x1p102), prod(shape)),
                    initial_background=zeros(Float32, prod(shape)))),
            (name="measure", label="pyramid-pupil-image-f32",
                config=(; image_size=shape, pupil_size=(1, columns),
                    pupil_origins=[[0, 0], [1, 0], [0, columns], [1, columns]],
                    pupil_mask=nothing, ordered_sum=!parallel_sum, parallel_sum,
                    minimum_mean_pupil_intensity)),
            (name="reconstruct", label="dense-vector-reconstructor-f32",
                config=(output_count=1, input_count=4 * columns,
                    input_schema=PYRAMID_RECONSTRUCTION_PIXELS_V1,
                    reconstructor_schema=PWFS_RECONSTRUCTOR_V1,
                    initial_reconstructor=matrix,
                    output_schema="org.example.ao.pupil-reconstruction/1")),
        ],
        links=["calibrate:calibrated" => "measure:image",
               "measure:reconstruction-pixels" => "reconstruct:ordered-input"],
        inputs=["calibrate:raw"],
        outputs,
    )
    if filtered
        # A speculative result from the overflowing mean would pollute the
        # next accepted output via the nonzero delay coefficient.
        schema = "org.example.ao.pupil-reconstruction/1"
        push!(description.nodes, (name="filter", label="biquad-cascade-f32",
            config=(extent=1, section_count=1, per_mode=false,
                initial_coefficients=Float32[1, 0.25, 0, 0, 0],
                input_schema=schema, output_schema=schema)))
        push!(description.links, "reconstruct:output" => "filter:input")
        push!(outputs, "filter:output")
    end
    return prepare_graph(description; algorithms=(PixelCalibrationU16F32,
        PyramidPupilImageF32, DenseVectorReconstructorF32, BiquadCascadeF32))
end

function has_dependency_fork(graph)
    driver = CUDA.CUDACore
    count = Ref{Csize_t}(0)
    driver.cuGraphGetNodes(graph, C_NULL, count)
    nodes = Vector{driver.CUgraphNode}(undef, count[])
    driver.cuGraphGetNodes(graph, nodes, count)
    return any(nodes) do node
        driver.cuGraphNodeGetDependentNodes_v2(node, C_NULL, C_NULL, count)
        count[] > 1
    end
end

@testset "ordered pupil reconstruction ($coefficient, filtered=$filtered)" for
        (coefficient, filtered) in ((0.25f0, false), (0.25f0, true), (3.0f38, false))
    FGCUDAX = Base.get_extension(FG, :FilterGraphsCUDAExt)
    bounded = coefficient == 0.25f0
    columns = 2049
    cpu = calibrated_ordered_graph(columns, coefficient; filtered)
    gpu = prepare_captured_graph(calibrated_ordered_graph(columns, coefficient; filtered), CUDA.device())
    public_gpu = prepare_captured_graph(
        calibrated_ordered_graph(columns, coefficient; filtered, public_pixels=true), CUDA.device(),
    )
    @test gpu.nodes[2].adapter.validate! isa CUDAX._BoundedPupil
    @test (gpu.nodes[3].adapter.validate_output! isa CUDAX._BoundedOutput) == bounded
    if FGCUDAX._CUDA_CAN_CAPTURE_DEPENDENCIES && CUDA.driver_version() >= v"12.3" &&
            !iszero(CUDA.attribute(CUDA.device(), CUDA.CUDACore.CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS))
        @test has_dependency_fork(gpu.executable.graph) == bounded
        @test !has_dependency_fork(public_gpu.executable.graph)
    end

    frames = (fill(UInt16(1), 2, 2columns), fill(typemax(UInt16), 2, 2columns),
        zeros(UInt16, 2, 2columns), zeros(UInt16, 2, 2columns))
    frames[3][1] = UInt16(2)
    destination(graph) = map(format -> fill(71f0, format.shape), graph.output_formats)
    expected, actual, exposed = destination(cpu), destination(gpu), destination(public_gpu)
    projection_failure = bounded ? nothing : DenseReconstructionNonFiniteOutput
    for (raw, failure) in zip(frames,
            (nothing, PyramidPixelImageNonFiniteMean, projection_failure, nothing))
        input = (; raw)
        result = FG.process!(expected, cpu, input)
        @test FG.process!(actual, gpu, input) === result
        exposed_result = FG.process!(exposed, public_gpu, input)
        @test failure === nothing ? all(values(exposed_result)) : exposed_result === result
        @test failure === nothing ? all(values(result)) : result === failure
        @test isequal(actual, expected)
        @test all(key -> isequal(exposed[key], expected[key]), keys(expected))
        @test only(Array(gpu.nodes[2].adapter.previous_gain)) ===
              pyramid_normalization_gain(cpu.nodes[2].prepared.workspace)
    end
    FG.reset!(gpu)
    @test only(Array(gpu.nodes[2].adapter.previous_gain)) === 0f0
    @test all(values(FG.process!(actual, gpu, (raw=frames[1],))))
    @test only(actual.reconstructed) === 0f0
end

@testset "CUDA parallel pupil graph retains gain and filter state through rejected frames" begin
    columns = 2049
    config = (; filtered=true, parallel_sum=true, minimum_mean_pupil_intensity=Float32(0x1p102))
    cpu = calibrated_ordered_graph(columns, 0.25f0; config...)
    gpu = prepare_captured_graph(calibrated_ordered_graph(columns, 0.25f0; config...), CUDA.device())
    adapter = gpu.nodes[2].adapter
    @test adapter.validate! isa CUDAX._BoundedPupil
    @test gpu.nodes[3].adapter.validate_output! isa CUDAX._BoundedOutput
    FGCUDAX = Base.get_extension(FG, :FilterGraphsCUDAExt)
    if FGCUDAX._CUDA_CAN_CAPTURE_DEPENDENCIES && CUDA.driver_version() >= v"12.3" &&
            !iszero(CUDA.attribute(CUDA.device(), CUDA.CUDACore.CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS))
        @test has_dependency_fork(gpu.executable.graph)
    end
    destination(graph) = map(format -> fill(71f0, format.shape), graph.output_formats)
    expected, actual = destination(cpu), destination(gpu)
    for (value, failure) in ((UInt16(2), nothing), (UInt16(1), PyramidPixelImageInsufficientFlux),
            (typemax(UInt16), PyramidPixelImageNonFiniteMean), (UInt16(4), nothing))
        input = (raw=fill(value, 2, 2columns),)
        reference = FG.process!(expected, cpu, input)
        @test isnothing(failure) ? all(values(reference)) : reference === failure
        @test FG.process!(actual, gpu, input) === reference
        @test isequal(actual, expected)
        @test only(Array(adapter.previous_gain)) === pyramid_normalization_gain(cpu.nodes[2].prepared.workspace)
    end
end

end
