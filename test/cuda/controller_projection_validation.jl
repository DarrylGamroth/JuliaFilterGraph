using CUDA, FilterGraphAlgorithms

CUDA.functional() || error("These tests require a CUDA device")
CUDA.allowscalar(false)

include(joinpath(@__DIR__, "..", "..", "julia", "FilterGraphAlgorithms", "test", "gpu",
    "controller_projection_validation.jl"))
ControllerProjectionValidationTests.run_tests(
    CUDA.device(), Base.get_extension(FilterGraphAlgorithms, :FilterGraphAlgorithmsCUDAExt),
    CUDA.CuArray, CUDA.synchronize,
)
