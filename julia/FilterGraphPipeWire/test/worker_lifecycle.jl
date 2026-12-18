# The split is stateless. Both recordings can share its adapter, but the
# worker needs a distinct input loan for each direction.
struct SplitRecording{E,F,I}
    executable::E
    frame_status::F
    host_inputs::I
end

FilterGraphs._paired_nodes(::PipeWireTestCapturedContext, graph, nodes, ::Tuple{},
    inputs, node_outputs, public_outputs) = (nodes, nodes)

function FilterGraphs._retain_paired_state(exec::PipeWireTestCapturedExecutable, variants, ::Tuple{})
    input = similar(only(exec.nodes).adapter.input)
    return SplitRecording(exec, exec.frame_status, (; input))
end

FilterGraphs._launch_captured_graph!(context::PipeWireTestCapturedContext, recording::SplitRecording) =
    FilterGraphs._launch_captured_graph!(context, recording.executable)

@testset "worker startup reserves one completion listener and close releases it" begin
    graph = prepare_graph_text(CAPTURED_PIPEWIRE_GRAPH; algorithms=(CapturedPipeWireSplitF32,))
    worker = prepare_captured_worker(graph, PipeWireTestCapturedDevice())
    options = (; completion_timeout_ns=500_000, publication_margin_ns=10_000, connect=false)
    node = nothing
    try
        @test_throws ArgumentError PipeWireNode(worker; options..., publication_margin_ns=500_000)
        @test_throws ArgumentError PipeWireNode(worker; options..., published_outputs=(:second,))
        @test isnothing(worker.on_ready)
        node = PipeWireNode(worker; options...)
        @test isopen(node)
        @test_throws ArgumentError PipeWireNode(worker; options...)
        @test worker.graph.context.launches > 0
        @test !node.owner.pending && !node.owner.rejected
        @test worker.graph.executable === first(worker.phases.recorded)
    finally
        close(isnothing(node) ? worker : node)
    end
    @test istaskdone(worker.task)
    @test_throws InvalidStateException worker.on_ready()
    @test_throws InvalidStateException FilterGraphs.reset!(worker)
end
