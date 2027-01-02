module CapturedReplayTests

using CUDA, FilterGraphAlgorithms, FilterGraphs, KernelAbstractions, Test
const FG = FilterGraphs

function projection()
    schema = "test/replay-vector/1"
    node = (name=:project, label="dense-vector-reconstructor-f32",
        config=(input_count=2, output_count=2, input_schema=schema, output_schema=schema,
            initial_reconstructor=Float32[2 0; 0 3], reconstructor_schema="test/matrix/1"))
    return prepare_graph((nodes=(node,), links=(), inputs=(x="project:ordered-input",),
        outputs=(y="project:output",)); algorithms=(DenseVectorReconstructorF32,))
end

function parent_executable(child)
    driver = CUDA.CUDACore
    graph = driver.CuGraph()
    node = Ref{driver.CUgraphNode}()
    driver.cuGraphAddChildGraphNode(node, graph, C_NULL, 0, child)
    return (; graph, executable=CUDA.instantiate(graph))
end

@testset "External CUDA parent retains captured graph lifecycle" begin
    CUDA.functional() || error("these tests require a CUDA device")
    CUDA.allowscalar(false)
    captured = prepare_captured_graph(projection(), CUDA.device())
    replay = FG.prepare_captured_replay(captured)
    bindings = FG.replay_bindings(replay)
    @test bindings.outputs === FG.device_output_bindings(captured)
    @test eltype(bindings.status) === Int32 && length(bindings.status) == 1
    parent = parent_executable(bindings.child)
    stream = CUDA.CuStream(flags=CUDA.STREAM_NON_BLOCKING)
    function run_frame(x; failure=nothing)
        return FG.with_captured_replay!(replay, stream, parent) do
            @test FG.captured_graph_state(captured) === FG.CapturedGraphRunning
            @test_throws FG.CapturedGraphBusy FG.reset!(captured)
            return CUDA.stream!(stream) do
                copyto!(bindings.inputs.x, x)
                CUDA.launch(parent.executable, stream)
                isnothing(failure) || throw(failure)
                CUDA.synchronize(stream; blocking=true)
                return only(Array(bindings.status))
            end
        end
    end

    @test_throws ArgumentError FG.with_device_outputs(identity, captured)
    @test run_frame(Float32[2, 3]) === (y=true,)
    observed = FG.with_device_outputs(captured) do outputs
        @test outputs === bindings.outputs
        @test_throws FG.CapturedGraphBusy FG.reset!(captured)
        return Array(outputs.y)
    end
    @test observed == Float32[4, 9]
    @test FG.captured_graph_state(captured) === FG.CapturedGraphReady
    @test FG.rejection_context(captured) === nothing

    metadata = FG.output_metadata(captured)
    @test_throws ArgumentError run_frame(Float32[NaN, 3])
    @test FG.captured_graph_state(captured) === FG.CapturedGraphFaulted
    @test FG.captured_graph_fault(captured).phase === :rejection
    @test FG.rejection_context(captured).node === :project
    @test FG.output_metadata(captured) === metadata
    @test_throws FG.CapturedGraphFault run_frame(Float32[2, 3])

    FG.reset!(captured)
    @test FG.replay_bindings(replay) === bindings
    error = ErrorException("consumer failed after enqueue")
    @test_throws error run_frame(Float32[2, 3]; failure=error)
    @test FG.captured_graph_fault(captured).cause === error
    @test FG.captured_graph_state(captured) === FG.CapturedGraphFaulted
    FG.reset!(captured)
    @test run_frame(Float32[3, 4]) === (y=true,)
    @test FG.with_device_outputs(o -> Array(o.y), captured) == Float32[6, 12]
    @test FG.rejection_context(captured) === nothing
end

end
