module WhitenedPyramidCUDA
using CUDA, KernelAbstractions, Test
import FilterGraphAlgorithms as FGA

function check_graph(prepared, x, n)
    expected = zeros(Float32, n)
    FGA.process!(expected, prepared, x)
    input = CuArray(x)
    output = CUDA.zeros(Float32, n)
    status = CUDA.zeros(Int32, 1)
    adapter = FGA.prepare_capture(FGA.CompleteTransition(), CUDA.device(), prepared,
        (output,), (input,), status, Int32(1))
    FGA.preflight(adapter)
    FGA.enqueue!(adapter)
    CUDA.synchronize()
    graph = CUDA.instantiate(CUDA.capture(() -> FGA.enqueue!(adapter)))
    for code in Int32[1, 0]
        fill!(status, code)
        fill!(output, -99f0)
        CUDA.launch(graph, CUDA.stream())
        CUDA.synchronize()
        @test Array(output) == (iszero(code) ? expected : fill(-99f0, n))
    end
end

@testset "Pyramid whitening and fixed-zero device capture" begin
    config = FGA.PyramidWhiteningU16F32Configuration(image_size=(4, 6), pupil_size=(2, 3),
        pupil_origins=[[0, 0], [0, 3], [2, 0], [2, 3]],
        output_schema="org.example.signal/1", calibration_schema="org.example.calibration/1")
    p = FGA.prepare_algorithm(FGA.PyramidWhiteningU16F32, config)
    FGA.replace_parameter!(p, :whitening, vcat(Float32.(1:36), 0.5f0))
    check_graph(p, reshape(UInt16.(1:24) .^ 2, 4, 6), 12)
    fixed = FGA.FixedZeroVdmToPdmF32Configuration(physical_count=5, fixed_sites=[4, 2],
        input_schema="org.example.active/1", output_schema="org.example.physical/1")
    check_graph(FGA.prepare_algorithm(FGA.FixedZeroVdmToPdmF32, fixed), Float32[1, -2, 3], 5)
end
end
