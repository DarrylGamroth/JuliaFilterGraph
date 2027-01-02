using CUDA, KernelAbstractions, Test
import FilterGraphAlgorithms as FA
import FilterGraphs as FG

CUDA.functional() || error("These tests require a CUDA device")
CUDA.allowscalar(false)

include(joinpath(@__DIR__, "..", "..", "julia", "FilterGraphs", "test", "controller_graph.jl"))
@testset "Controller publication and feedback on CUDA" begin
    ControllerGraphTests.run_controller_tests(CUDA.device())
end

@testset "Device callbacks see only accepted CUDA frames" begin
    fixture = ControllerGraphTests.F
    graph = FG.prepare_captured_graph(fixture.graph(3, 0.5f0, 0f0), CUDA.device())
    inputs = (error=zeros(Float32, 3), prior=zeros(Float32, 3))
    outputs = fixture.buffers(3)
    accepted = Ref(0)
    consume = _ -> (accepted[] += 1)
    for _ in 1:2
        @test all(values(FG.process_device!(consume, graph, inputs)))
        inputs.error[end] = NaN32
        @test FG.process_device!(consume, graph, inputs) === FA.ClosedLoopCorrectionNonFiniteInput
        @test FA.process!(outputs, graph, inputs) === FA.ClosedLoopCorrectionNonFiniteInput
        inputs.error[end] = 0f0
        @test all(values(FA.process!(outputs, graph, inputs)))
    end
    @test accepted[] == 2
end
