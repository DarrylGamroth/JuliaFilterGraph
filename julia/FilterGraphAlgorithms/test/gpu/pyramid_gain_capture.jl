module PyramidGainCaptureTests

using CUDA, FilterGraphAlgorithms, Test
import FilterGraphAlgorithms: complete!, enqueue!, prepare_capture, reset!

const CUDAX = Base.get_extension(FilterGraphAlgorithms, :FilterGraphAlgorithmsCUDAExt)

function captured_pupil(columns)
    prepared = prepare_algorithm(PyramidPupilImageF32, PyramidPupilImageF32Configuration(
        image_size=(2, 2columns), pupil_size=(1, columns),
        pupil_origins=[[0, 0], [1, 0], [0, columns], [1, columns]], pupil_mask=nothing))
    image = CUDA.zeros(Float32, 2, 2columns)
    output = CUDA.zeros(Float32, 4, columns)
    mean_output = CUDA.zeros(Float32, 1)
    status = CUDA.zeros(Int32, 1)
    return prepare_capture(CompleteTransition(), CUDA.device(), prepared,
        (output, mean_output), (image,), status, Int32(1))
end

function record_pupil(adapter)
    enqueue!(adapter)
    CUDA.synchronize()
    reset!(adapter)
    CUDA.synchronize()
    graph = CUDA.capture(() -> enqueue!(adapter))
    count = Ref{Csize_t}(0)
    CUDA.CUDACore.cuGraphGetNodes(graph, C_NULL, count)
    return CUDA.instantiate(graph), count[]
end

function pupil_result(adapter)
    CUDA.synchronize()
    status = only(Array(adapter.frame_status))
    return (; failure=complete!(adapter, status), status,
        gain=only(Array(adapter.previous_gain)), mean=only(Array(adapter.mean_output)),
        pixels=Array(adapter.output))
end

@testset "wide bounded CUDA pupil adopts gain for the next exposure" for columns in (65, 1025)
    ordinary = captured_pupil(columns)
    bounded = CUDAX._prepare_bounded_validation(captured_pupil(columns),
        (CUDAX._PixelBounds(16.0, -2),))
    @test bounded.validate! isa CUDAX._BoundedPupil
    ordinary_exec, ordinary_nodes = record_pupil(ordinary)
    bounded_exec, bounded_nodes = record_pupil(bounded)
    @test ordinary_nodes == 3
    @test bounded_nodes == 2

    for (sample, status, expected_pixels, expected_gain) in (
            (2f0, Int32(0), 0f0, 0.5f0),
            (8f0, Int32(0), 4f0, 0.125f0),
            (16f0, Int32(77), 4f0, 0.125f0),
            (4f0, Int32(0), 0.5f0, 0.25f0))
        for adapter in (ordinary, bounded)
            fill!(adapter.image, sample)
            fill!(adapter.frame_status, status)
        end
        CUDA.launch(ordinary_exec)
        CUDA.launch(bounded_exec)
        actual = pupil_result(bounded)
        @test isequal(actual, pupil_result(ordinary))
        @test actual.status == status
        @test all(==(expected_pixels), actual.pixels)
        @test actual.gain == expected_gain
    end

    reset!(bounded)
    fill!(bounded.image, 4f0)
    CUDA.launch(bounded_exec)
    actual = pupil_result(bounded)
    @test actual.status == 0
    @test all(iszero, actual.pixels)
    @test actual.gain == 0.25f0
end

@testset "wide bounded CUDA pupil rejects a finite input with mean overflow" begin
    ordinary = captured_pupil(1025)
    magnitude = ldexp(1f0, 126)
    bounded = CUDAX._prepare_bounded_validation(captured_pupil(1025),
        (CUDAX._PixelBounds(Float64(magnitude), 126),))
    @test bounded.validate! isa CUDAX._BoundedPupil
    ordinary_exec, _ = record_pupil(ordinary)
    bounded_exec, _ = record_pupil(bounded)
    sparse = zeros(Float32, size(bounded.image))
    sparse[end] = magnitude
    accepted_gain = 0.0f0
    for (image, failure) in (
            (sparse, nothing), (fill(magnitude, size(sparse)), PyramidPixelImageNonFiniteMean),
            (sparse, nothing))
        for adapter in (ordinary, bounded)
            copyto!(adapter.image, image)
            fill!(adapter.frame_status, Int32(0))
        end
        CUDA.launch(ordinary_exec)
        CUDA.launch(bounded_exec)
        actual = pupil_result(bounded)
        @test isequal(actual, pupil_result(ordinary))
        @test actual.failure === failure
        if iszero(accepted_gain)
            @test actual.gain > 0f0
            accepted_gain = actual.gain
        else
            @test actual.gain == accepted_gain
        end
    end
end

@testset "wide checked CUDA pupil keeps its gain after pixel overflow" begin
    checked = captured_pupil(1025)
    executable, nodes = record_pupil(checked)
    @test nodes == 3
    fill!(checked.image, 0.5f0)
    CUDA.launch(executable)
    @test pupil_result(checked).gain == 2f0
    image = zeros(Float32, size(checked.image))
    image[1] = ldexp(1f0, 127)
    copyto!(checked.image, image)
    CUDA.launch(executable)
    failed = pupil_result(checked)
    @test failed.failure === PyramidPixelImageNonFiniteOutput
    @test failed.gain == 2f0
    fill!(checked.image, 8f0)
    fill!(checked.frame_status, Int32(0))
    CUDA.launch(executable)
    recovered = pupil_result(checked)
    @test recovered.failure === nothing
    @test all(==(16f0), recovered.pixels)
    @test recovered.gain == 0.125f0
end

end
