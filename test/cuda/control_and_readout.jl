module ControlAndReadoutTests

using CUDA, FilterGraphAlgorithms, KernelAbstractions, Test
import FilterGraphs

CUDA.functional() || error("These tests require a CUDA device")
CUDA.allowscalar(false)

const FIXTURES = joinpath(@__DIR__, "..", "..", "julia", "FilterGraphAlgorithms", "test", "gpu")
include(joinpath(FIXTURES, "calibration_capture.jl"))
include(joinpath(FIXTURES, "device_catalog_regression.jl"))
include(joinpath(FIXTURES, "curvature_paired_signal_capture.jl"))
include(joinpath(FIXTURES, "control_algorithms.jl"))
include(joinpath(FIXTURES, "gpi2_controls.jl"))
include(joinpath(FIXTURES, "gpi2_vectors.jl"))
include(joinpath(FIXTURES, "progressive_device.jl"))

@testset "Native control and readout" begin
    device = CUDA.device()
    CalibrationCaptureTests.run_docrime_captured_graph_tests(device, FilterGraphs)
    DeviceCatalogRegression.check_catalog_chopped(device, CUDA.CuArray, FilterGraphs)
    run_curvature_paired_signal_capture_tests(device, CUDA.CuArray, CUDA.fill, CUDA.zeros,
        CUDA.synchronize, CUDA.device, ismissing(CUDA.used_memory()) ? nothing : CUDA.used_memory)
    run_control_algorithm_tests(device, CUDA.CuArray, CUDA.zeros, CUDA.synchronize)
    run_gpi2_control_tests(device, CUDA.CuArray, CUDA.zeros, CUDA.synchronize)
    run_gpi2_vector_capture_tests(device, CUDA.CuArray, CUDA.zeros, CUDA.synchronize)
    ProgressiveDeviceTests.run_progressive_device_tests(device, CUDA.CuArray)
end

@testset "First shape offset owns status across rejected replays" begin
    node = (name=:shape, label="vdm-shape-offset-f32",
        config=(active_vdm_count=3, full_vdm_count=3, physical_actuator_count=3))
    graph = FilterGraphs.prepare_graph((; nodes=(node,), links=(),
        inputs=(request="shape:requested", offset="shape:shape-offset",
            completion="shape:active-to-full", inverse="shape:pdm-to-vdm"),
        outputs=(command="shape:output", current="shape:current-offset"));
        algorithms=(VdmShapeOffsetF32,))
    identity_map = Float32[1 0 0; 0 1 0; 0 0 1]
    offset = Float32[0, floatmax(Float32), 0]
    FilterGraphs.replace_parameters!(graph, :completion => identity_map,
        :inverse => identity_map, :offset => offset)
    captured = FilterGraphs.prepare_captured_graph(graph, CUDA.device())
    outputs = (command=fill(71f0, 3), current=fill(71f0, 3))
    run(request) = FilterGraphs.process!(outputs, captured, (; request))
    bad = Float32[1, floatmax(Float32), NaN]
    @test run(bad) === VectorLinearCombinationNonFiniteOutput
    bad[1] = Inf32
    @test run(bad) === VectorLinearCombinationNonFiniteInput
    @test all(x -> all(==(71f0), x), values(outputs))
    @test run(Float32[1, 0, 2]) == (command=true, current=true)
    @test outputs.command == Float32[1, floatmax(Float32), 2]
    @test outputs.current == offset
end

end
