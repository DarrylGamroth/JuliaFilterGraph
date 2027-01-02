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

@testset "Status publication follows ordinary and sampled CUDA replay" begin
    ext = Base.get_extension(FG, :FilterGraphsCUDAExt)
    fixture = ControllerGraphTests.F
    graph = withenv("PIPEWIREAO_TRACE_GPU" => "algorithms",
                    "PIPEWIREAO_TRACE_GPU_EVERY" => "2") do
        FG.prepare_captured_graph(fixture.graph(3, 0.5f0, 0f0), CUDA.device())
    end
    timer = FG._prepare_replay_timer(graph.context)
    status = graph.executable.frame_status
    inputs = (error=zeros(Float32, 3), prior=zeros(Float32, 3))
    consumer = FG._CapturedDeviceConsumer(Returns(nothing))
    if ext._CUDA_CAN_CAPTURE_DEPENDENCIES && CUDA.driver_version() >= v"12.3"
        @test status.device !== graph.executable.executable
        @test !isnothing(status.marked)
    end
    for sample in (timer, nothing, timer)
        for invalid in (false, true, false)
            inputs.error[end] = invalid ? NaN32 : 0f0
            status.mapped[1] = -1
            result = FG._process_captured_admitted!(
                consumer, graph, inputs, graph.default_input_metadata, graph.result_types, sample,
            )
            if invalid
                @test result === FA.ClosedLoopCorrectionNonFiniteInput
                @test status.mapped[1] > 0
            else
                @test all(values(result))
                @test iszero(status.mapped[1])
            end
            isnothing(sample) || @test !isnothing(sample.elapsed_ns)
        end
    end
end
