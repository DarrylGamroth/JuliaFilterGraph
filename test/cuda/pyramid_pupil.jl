using CUDA, FilterGraphAlgorithms, FilterGraphs, KernelAbstractions, Test

CUDA.functional() || error("These tests require a CUDA device")
CUDA.allowscalar(false)

include("pyramid_pupil_public.jl")
include("compact_pupil.jl")

const ALGORITHM_TESTS = joinpath(@__DIR__, "..", "..", "julia", "FilterGraphAlgorithms", "test", "gpu")
include(joinpath(ALGORITHM_TESTS, "pyramid_pupil_capture.jl"))
include(joinpath(ALGORITHM_TESTS, "pupil_projection_capture.jl"))
include(joinpath(ALGORITHM_TESTS, "bounded_validation_capture.jl"))
include(joinpath(ALGORITHM_TESTS, "pupil_layout_capture.jl"))
include(joinpath(ALGORITHM_TESTS, "pupil_mean_capture.jl"))
include(joinpath(ALGORITHM_TESTS, "pupil_fusion_capture.jl"))
include(joinpath(ALGORITHM_TESTS, "pupil_frame_status_capture.jl"))
include(joinpath(ALGORITHM_TESTS, "pyramid_gain_capture.jl"))
include(joinpath(ALGORITHM_TESTS, "pyramid_ordered_capture.jl"))

function cuda_used_memory()
    bytes = CUDA.used_memory()
    return ismissing(bytes) ? CUDA.total_memory() - CUDA.free_memory() : bytes
end

run_pyramid_pupil_capture_tests(CUDA.device(), CUDA.CuArray, CUDA.zeros,
    CUDA.synchronize, cuda_used_memory)
PupilFusionCaptureTests.run_tests()

# Compare the optimized CUDA reduction with the portable fallback kernel.
PupilMeanCaptureTests.run_tests(PupilMeanCaptureTests.CUDAX._pyramid_pupil_mean!)
