using CUDA, KernelAbstractions, Test

CUDA.functional() || error("These tests require a CUDA device")
CUDA.allowscalar(false)

include(joinpath(@__DIR__, "..", "..", "julia", "FilterGraphs", "test", "controller_graph.jl"))
@testset "Controller publication and feedback on CUDA" begin
    ControllerGraphTests.run_controller_tests(CUDA.device())
end
