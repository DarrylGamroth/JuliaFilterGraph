# Run with --threads=2,0 and the CUDA and KernelAbstractions weak dependencies available.
using Test, CUDA, KernelAbstractions, FilterGraphAlgorithms, FilterGraphs, FilterGraphPipeWire

const PW = FilterGraphPipeWire

function subscribed_owner(node)
    owner = node.owner.first
    # These disconnected fixtures have no profiler to enable the trace.
    # Simulate a detailed subscription after the native attachment pauses it.
    owner.stage_trace.words[2] = 0
    return owner
end

function replay!(owner)
    return PW._captured_candidate!(
        owner.stage_trace, owner.replay_timer, owner.staged_outputs, owner.graph,
        owner.staged_inputs, owner.graph.default_input_metadata, owner.trace_index,
    )
end

@testset "CUDA replay timing stays paired with the captured dispatch" begin
    path = joinpath(@__DIR__, "data", "captured-controller-feedback.conf")
    captured() = prepare_captured_graph(
        prepare_graph(path; algorithms=algorithms()), CUDA.device(),
    )
    node = withenv("PIPEWIREAO_TRACE_GPU" => "1") do
        PipeWireNode(captured(); name="profile-test", connect=false)
    end
    try
        owner = subscribed_owner(node)
        timer = owner.replay_timer
        trace = owner.stage_trace
        let io = IOBuffer(reinterpret(UInt8, trace.words))
            seek(io, 160)
            @test readuntil(io, '\0') == "Captured graph"
            @test readuntil(io, '\0') == "captured"
            for (i, name) in enumerate(("sum", "stage", "publish"))
                seek(io, 160 + 128 * i)
                @test readuntil(io, '\0') == name
                @test readuntil(io, '\0') == "vector-linear-combination-f32"
            end
        end
        owner.staged_inputs.left[1] = 1
        owner.staged_inputs.right[1] = 2
        @test replay!(owner).command
        @test (@allocated replay!(owner)) == 0
        @test owner.staged_outputs.command[1] == 6
        @test trace.words[4] == 2
        @test trace.words[1054] & 0xff == 7
        @test trace.words[1054] >> 8 == timer.elapsed_ns
        @test 0 < trace.words[1052] <= trace.words[1053]

        # Recording still works but CUDA rejects the elapsed-time query.
        timer.events = (CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING), CUDA.CuEvent())
        owner.staged_inputs.left[1] = 3
        @test replay!(owner).command
        @test owner.staged_outputs.command[1] == 10
        @test isnothing(timer.elapsed_ns)
        @test trace.words[1059] == 0
        timer.events = nothing
        @test replay!(owner).command
        @test trace.words[1064] == 0
        replacement = withenv("PIPEWIREAO_TRACE_GPU" => nothing) do
            PW.prepare_replacement(node, captured())
        end
        @test replacement.owner.trace_index == 1
        renamed = captured()
        renamed.node_names = (:changed, :stage, :publish)
        other = PW.prepare_replacement(node, renamed).owner
        @test other.trace_index == 0
        @test replay!(other).command
        @test trace.words[1066] == 0
        @test replacement.owner.stage_trace === trace
        @test replacement.owner.replay_timer !== timer
        @test !isnothing(replacement.owner.replay_timer.events)
    finally
        close(node)
    end
end

@testset "CUDA algorithm boundaries belong to one successful replay" begin
    path = joinpath(@__DIR__, "data", "captured-controller-feedback.conf")
    withenv("PIPEWIREAO_TRACE_GPU" => "algorithms") do
        for batched_readback in (false, true)
            graph = prepare_captured_graph(
                prepare_graph(path; algorithms=algorithms()), CUDA.device(); batched_readback,
            )
            node = PipeWireNode(graph; name="profile-steps", connect=false)
            try
                owner = subscribed_owner(node)
                trace = owner.stage_trace
                timer = owner.replay_timer
                owner.staged_inputs.left[1] = 2
                owner.staged_inputs.right[1] = 3
                @test replay!(owner).command
                @test (@allocated replay!(owner)) == 0
                @test owner.staged_outputs.command == Float32[10]
                @test trace.words[4] == 8
                events = reshape(trace.words[1045:1084], 5, :)
                for i in (1, 5)
                    batch = events[:, i:i+3]
                    @test all(==(batch[1, 1]), batch[1, :])
                    @test batch[2, :] == 1:4
                    @test batch[5, 1] & 0xff == 7
                    @test batch[5, 2:4] == [0x0208, 0x0308, 0x0408]
                    @test batch[4, 2:3] == batch[3, 3:4]
                    @test all(batch[3, 2:4] .<= batch[4, 2:4] .<= (batch[5, 1] >> 8))
                end
                @test events[1, 5] == events[1, 1] + 1
                @test timer.timeline === graph.executable.timeline
                @test last(timer.timeline.spans).stop == 4

                owner.staged_inputs.left[1] = NaN32
                @test replay!(owner) isa Enum
                @test trace.words[4] == 9
                @test trace.words[1089] == 2
                owner.staged_inputs.left[1] = 1
                @test replay!(owner).command
                @test owner.staged_outputs.command == Float32[8]
                @test trace.words[4] == 13

                # An unavailable pair must not republish previous child intervals.
                timer.events = nothing
                @test replay!(owner).command
                @test isnothing(timer.timeline)
                @test trace.words[4] == 14
            finally
                close(node)
            end
        end
    end
end

@testset "CUDA branch boundaries preserve the fork and join" begin
    config = (extent=4, left_scale=1.0f0, right_scale=1.0f0,
        schema="pipewireao/controller-constraint-feedback-f32/1")
    description = (
        nodes=[(; name, label="vector-linear-combination-f32", config)
            for name in ("a", "twice_a", "b", "twice_b", "join")],
        links=["a:output" => "twice_a:left", "a:output" => "twice_a:right",
            "b:output" => "twice_b:left", "b:output" => "twice_b:right",
            "twice_a:output" => "join:left", "twice_b:output" => "join:right"],
        inputs=[:x => "a:left", :y => "a:right", :z => "b:left", :w => "b:right"],
        outputs=["join:output"],
    )
    withenv("PIPEWIREAO_TRACE_GPU" => "algorithms",
            "PIPEWIREAO_TRACE_GPU_EVERY" => "3") do
        graph = prepare_captured_graph(
            prepare_graph(description; algorithms=algorithms()), CUDA.device(),
        )
        node = PipeWireNode(graph; name="profile-fork", connect=false)
        try
            owner = subscribed_owner(node)
            for x in owner.staged_inputs
                fill!(x, 1)
            end
            @test replay!(owner).output
            @test owner.staged_outputs.output == fill(8.0f0, 4)
            @test owner.stage_trace.words[4] == 6
            timeline = owner.replay_timer.timeline
            @test length(timeline.spans) == 5
            ext = Base.get_extension(FilterGraphs, :FilterGraphsCUDAExt)
            if ext._cuda_can_fork(graph.context)
                @test map(s -> s.start, timeline.spans) == [1, 2, 4, 5, 7]
                @test max(timeline.offsets[3], timeline.offsets[6]) <= timeline.offsets[7]
            end
        finally
            close(node)
        end
    end
end

@testset "CUDA host selection has no GPU interval" begin
    schema = "pipewireao/controller-constraint-feedback-f32/1"
    description = (
        nodes=[(name="select", label="pixel-selection-f32", config=(
            image_size=(2, 3), mask=[true, false, true, false, true, false],
            input_schema="pipewireao/calibrated-pixels-f32/1", output_schema=schema)),
            (name="twice", label="vector-linear-combination-f32", config=(
                extent=3, left_scale=1.0f0, right_scale=1.0f0, schema=schema))],
        links=["select:selected-pixels" => "twice:left", "select:selected-pixels" => "twice:right"],
        inputs=["select:image"], outputs=["twice:output"],
    )
    withenv("PIPEWIREAO_TRACE_GPU" => "algorithms",
            "PIPEWIREAO_TRACE_GPU_EVERY" => "3") do
        graph = prepare_captured_graph(
            prepare_graph(description; algorithms=algorithms()), CUDA.device(); host_pixel_selection=true,
        )
        node = PipeWireNode(graph; name="profile-selection", connect=false)
        try
            owner = subscribed_owner(node)
            fill!(owner.staged_inputs.image, 2)
            @test replay!(owner).output
            @test owner.staged_outputs.output == fill(4.0f0, 3)
            @test owner.stage_trace.words[4] == 2
            @test only(owner.replay_timer.timeline.spans).first == 2
        finally
            close(node)
        end
    end
end

function count_record_nodes(graph)
    driver = CUDA.CUDACore
    n = Ref{Csize_t}(0)
    driver.cuGraphGetNodes(graph, C_NULL, n)
    nodes = Vector{driver.CUgraphNode}(undef, n[])
    driver.cuGraphGetNodes(graph, nodes, n)
    return count(nodes) do node
        kind = Ref{driver.CUgraphNodeType}()
        driver.cuGraphNodeGetType(node, kind)
        kind[] == driver.CU_GRAPH_NODE_TYPE_EVENT_RECORD
    end
end

function wait_for_sample(trace)
    reader = trace.collector
    isnothing(reader) && return
    @test timedwait(() -> !(@atomic :acquire reader.pending), 10) === :ok
end

@testset "CUDA sampling keeps ordinary launches free of events" for async in (false, true)
    if async && Threads.nthreads(:default) < 2
        @test_skip "Run with --threads=2,0 to check asynchronous collection"
        continue
    end
    path = joinpath(@__DIR__, "data", "captured-controller-feedback.conf")
    withenv("PIPEWIREAO_TRACE_GPU" => "algorithms",
            "PIPEWIREAO_TRACE_GPU_EVERY" => "3",
            "PIPEWIREAO_TRACE_GPU_ASYNC" => string(Int(async))) do
        graph = prepare_captured_graph(prepare_graph(path; algorithms=algorithms()), CUDA.device())
        @test count_record_nodes(graph.executable.graph) == 0
        @test count_record_nodes(first(graph.executable.timeline.sampled)) == 4
        node = PipeWireNode(graph; name="profile-sampled", connect=false)
        owner = subscribed_owner(node)
        trace = owner.stage_trace
        try
            owner.staged_inputs.right[1] = 1
            for i in 1:10
                owner.staged_inputs.left[1] = i
                @test replay!(owner).command
                @test only(owner.staged_outputs.command) == 2 * (i + 1)
                # Let the reader run concurrently with two ordinary frames.
                i % 3 == 0 && wait_for_sample(trace)
            end
            wait_for_sample(trace)
            @test trace.dropped == 0
            @test trace.words[4] == 16
            batches = reshape(trace.words[1045:1124], 5, 4, :)
            for (k, invocation) in enumerate(1:3:10)
                @test all(==(invocation), batches[1, :, k])
                @test batches[2, :, k] == 1:4
                @test all(batches[3, 2:4, k] .<= batches[4, 2:4, k] .<= (batches[5, 1, k] >> 8))
            end
            @test (@allocated replay!(owner)) == 0
            @test (@allocated replay!(owner)) == 0
            @test (@allocated replay!(owner)) == 0
            wait_for_sample(trace)
            @test trace.words[4] == 20
            owner.staged_inputs.left[1] = NaN32
            for _ in 1:3
                @test replay!(owner) isa Enum
            end
            wait_for_sample(trace)
            @test trace.words[4] == 21
            @test trace.words[1149] == 2
            owner.staged_inputs.left[1] = 2
            for _ in 1:3
                @test replay!(owner).command
            end
        finally
            close(node)
        end
        @test trace.words[4] == 25
    end
end

@testset "Sampling and reader backpressure preserve integrator state" begin
    path = joinpath(@__DIR__, "data", "leaky-graph.conf")
    withenv("PIPEWIREAO_TRACE_GPU" => "algorithms",
            "PIPEWIREAO_TRACE_GPU_EVERY" => "2", "PIPEWIREAO_TRACE_GPU_ASYNC" => nothing) do
        graph = prepare_captured_graph(
            prepare_graph(path; algorithms=(LeakyIntegratorF32,)), CUDA.device(),
        )
        node = PipeWireNode(graph; name="profile-integrator", connect=false)
        owner = subscribed_owner(node)
        trace = owner.stage_trace
        try
            expected = 0.0f0
            for i in 1:7
                # Model an outstanding read on the third invocation without
                # relying on OS scheduling or introducing a second writer.
                trace.collector = i == 3 ?
                    PW.ReplayCollector(true, false, nothing, nothing, nothing, 1, 1, 0, 0, 0, nothing) :
                    nothing
                fill!(owner.staged_inputs.input, i)
                @test replay!(owner).output
                expected = fma(2.0f0, Float32(i), 0.5f0 * expected)
                @test all(==(expected), owner.staged_outputs.output)
            end
            @test trace.dropped == 1
            @test trace.words[4] == 6
            @test trace.words[1045:5:1070] == [1, 1, 5, 5, 7, 7]
        finally
            trace.collector = nothing
            close(node)
        end
    end
end

@testset "Replay-only sampling and invalid sample periods" begin
    for invalid in ("0", "-2", "abc", "4294967296")
        withenv("PIPEWIREAO_TRACE_GPU_EVERY" => invalid) do
            @test_throws ArgumentError FilterGraphs._gpu_sample_period()
        end
    end
    path = joinpath(@__DIR__, "data", "captured-controller-feedback.conf")
    async = Threads.nthreads(:default) >= 2
    withenv("PIPEWIREAO_TRACE_GPU" => "1",
            "PIPEWIREAO_TRACE_GPU_EVERY" => "2",
            "PIPEWIREAO_TRACE_GPU_ASYNC" => string(Int(async))) do
        graph = prepare_captured_graph(prepare_graph(path; algorithms=algorithms()), CUDA.device())
        node = PipeWireNode(graph; name="profile-aggregate", connect=false)
        owner = subscribed_owner(node)
        trace = owner.stage_trace
        try
            @test isnothing(graph.executable.timeline)
            for i in 1:3
                owner.staged_inputs.left[1] = i
                owner.staged_inputs.right[1] = 0
                @test replay!(owner).command
                @test only(owner.staged_outputs.command) == 2i
                wait_for_sample(trace)
            end
            @test trace.words[4] == 2
            @test trace.words[1045:5:1050] == [1, 3]
            @test all(code -> code & 0xff == 7, trace.words[1049:5:1054])
        finally
            close(node)
        end
    end
end
