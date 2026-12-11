using CUDA, FilterGraphAlgorithms, FilterGraphs, KernelAbstractions, Test

CUDA.functional() || error("CUDA hardware is required for compact dense-vector tests")
CUDA.allowscalar(false)

include("compact_dense_vector_capture.jl")
run_compact_dense_vector_capture_tests(CUDA.device(),
    Base.get_extension(FilterGraphAlgorithms, :FilterGraphAlgorithmsCUDAExt),
    CUDA.CuArray, CUDA.zeros, CUDA.synchronize)

include("two_column_reconstruction_capture.jl")
