using CUDA, FilterGraphAlgorithms

CUDA.functional() || error("These tests require a CUDA device")
CUDA.allowscalar(false)

include(joinpath(@__DIR__, "..", "..", "julia", "FilterGraphAlgorithms", "test", "gpu",
    "modern_wfs_validation.jl"))
ModernWfsValidationTests.run_tests(
    CUDA.device(), Base.get_extension(FilterGraphAlgorithms, :FilterGraphAlgorithmsCUDAExt),
)
