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

end
