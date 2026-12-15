import Agent

# The fixture has a stateless pass-through node. Both recordings execute
# that node, but each must stage a different host input slot.
struct TestWorkerExecution{E,S,I}
    executable::E
    frame_status::S
    host_inputs::I
end

function FilterGraphs._paired_nodes(::TestCapturedContext, graph, nodes, ::Tuple{},
        inputs, node_outputs, public_outputs)
    return (nodes, nodes)
end

function FilterGraphs._retain_paired_state(executable::TestCapturedExecutable, variants, ::Tuple{})
    return TestWorkerExecution(executable, executable.frame_status, (input=zeros(Float32, 3),))
end

FilterGraphs._launch_captured_graph!(context::TestCapturedContext, run::TestWorkerExecution) =
    FilterGraphs._launch_captured_graph!(context, run.executable)

@testset "captured worker publication, expiry, reset and faults" begin
    graph = prepare_graph_text(CAPTURED_PASS_GATE_GRAPH; algorithms=(FastPassF32, CapturedGateF32))
    if Threads.threadpoolsize(:default) < 2
        @test_throws GraphConfigurationError prepare_captured_worker(graph, TestCapturedDevice())
    else
        signals = Channel{Nothing}(1)
        worker = prepare_captured_worker(graph, TestCapturedDevice();
            on_ready=() -> put!(signals, nothing))
        input = (input=Float32[1, 2, 3],)
        output = (output=fill(71f0, 3),)
        function submit_and_wait!()
            @test try_submit_captured!(worker, input)
            timedwait(() -> isready(signals), 10.0; pollint=0.001) === :ok ||
                error("missing worker completion")
            take!(signals)
        end
        try
            @test !expire_captured!(worker)
            initial = worker.graph.executable
            submit_and_wait!()
            @test !try_submit_captured!(worker, input)
            @test_throws CapturedGraphBusy reset!(worker)
            @test expire_captured!(worker)
            @test try_take_captured!(Returns(true), output, worker) === :discarded
            @test output.output == fill(71f0, 3)
            @test worker.graph.executable === initial
            worker.graph.nodes[2].adapter.reject_preflight = true
            submit_and_wait!()
            @test try_take_captured!(Returns(true), output, worker) === TestGateRejected
            @test worker.graph.executable === initial
            @test output.output == fill(71f0, 3)
            worker.graph.nodes[2].adapter.reject_preflight = false
            submit_and_wait!()
            @test try_take_captured!(Returns(true), output, worker) == (output=true,)
            @test output.output == input.input
            @test worker.graph.executable.host_inputs !== initial.host_inputs
            @test reset!(worker) === worker
            @test worker.graph.executable === initial
            worker.graph.context.fail_launch = true
            fill!(input.input, 9f0)
            submit_and_wait!()
            @test_throws CapturedGraphFault try_take_captured!(Returns(true), output, worker)
            @test_throws CapturedGraphFault try_submit_captured!(worker, input)
            @test output.output == Float32[1, 2, 3]
        finally
            close(worker)
        end
        @test_throws InvalidStateException reset!(worker)

        worker = prepare_captured_worker(graph, TestCapturedDevice())
        try
            worker.graph.context.fail_restore = true
            @test_throws CapturedGraphFault reset!(worker)
            @test_throws CapturedGraphFault try_submit_captured!(worker, input)
        finally
            close(worker)
        end
    end
end

@testset "captured worker CPU placement" begin
    graph = prepare_graph_text(CAPTURED_PASS_GATE_GRAPH; algorithms=(FastPassF32, CapturedGateF32))
    device = TestCapturedDevice()
    setting = "FILTERGRAPH_CUDA_WORKER_CPU"
    withenv(setting => "0,1") do
        @test_throws GraphConfigurationError prepare_captured_worker(graph, device)
    end
    if Sys.islinux() && Threads.threadpoolsize(:default) >= 2
        owner = Threads.threadid()
        thread = first(i for i in 1:Threads.maxthreadid() if
            Threads.threadpool(i) === :default && i != owner)
        affinity(id) = FilterGraphs.ThreadPinning.getaffinity(; threadid=id, cutoff=nothing)
        original = affinity(thread)
        caller = affinity(owner)
        cpu = findlast(!iszero, original) - 1
        withenv(setting => string(cpu)) do
            for invalid in (cpu + 1, Float64(cpu))
                @test_throws GraphConfigurationError close(prepare_captured_worker(
                    graph, device; agent_thread=thread, worker_cpu=invalid))
            end
            worker = prepare_captured_worker(graph, device; agent_thread=thread,
                worker_cpu=cpu, idle_strategy=Agent.YieldingIdleStrategy())
            try
                @test findall(!iszero, affinity(thread)) == [cpu + 1]
                @test affinity(owner) == caller
            finally
                close(worker)
            end
        end
        @test affinity(thread) == original
    end
end
