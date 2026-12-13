module CapturedWorkerTests

using CUDA, FilterGraphAlgorithms, FilterGraphs, Test

const FG = FilterGraphs

function finish!(worker, outputs, accept=Returns(true))
    start = time()
    while true
        result = try_take_captured!(accept, outputs, worker)
        result === nothing || return result
        time() - start < 60 || error("timed out waiting for CUDA completion")
        yield()
    end
end

function feedback_graph(n)
    residual = "pipewireao/controller-residual-error-f32/1"
    constraint = "pipewireao/controller-constraint-feedback-f32/1"
    nodes = (
        (name=:filter, label="biquad-cascade-f32",
            config=(extent=n, section_count=1, per_mode=false,
                initial_coefficients=Float32[1, 0.25, 0, 0, 0],
                input_schema=residual, output_schema=residual)),
        (name=:law, label="closed-loop-integrator-f32", config=(state_length=n,),
            props=(gain=-0.25f0, pole=0.75f0, var"anti-windup-gain"=0.5f0, closed=true)),
        (name=:combine, label="vector-linear-combination-f32",
            config=(extent=n, left_scale=1f0, right_scale=1f0, schema=constraint)),
    )
    links = ("filter:output" => "law:residual-error",)
    inputs = (error="filter:input", prior="law:constraint-feedback",
        left="combine:left", right="combine:right")
    outputs = (command="law:correction", state="law:controller-state",
        feedback="combine:output")
    return prepare_graph((; nodes, links, inputs, outputs); algorithms=(
        BiquadCascadeF32, ClosedLoopIntegratorF32, VectorLinearCombinationF32))
end

function check_feedback(n)
    feedback = (; prior=:feedback)
    selected = (:command, :state)
    # A public feedback source cannot be reused as the next input.
    @test_throws FG.GraphConfigurationError prepare_captured_worker(
        feedback_graph(n), CUDA.device(); feedback)
    reference = prepare_captured_graph(feedback_graph(n), CUDA.device();
        feedback, outputs=selected)
    worker = prepare_captured_worker(feedback_graph(n), CUDA.device();
        feedback, outputs=selected, batched_readback=true)
    expected = (; command=zeros(Float32, n), state=zeros(Float32, n))
    actual = map(similar, expected)
    try
        for frame in 1:14
            if frame in (7, 11)
                FG.reset!(worker)
                FG.reset!(reference)
            end
            inputs = (; error=fill(Float32(frame), n), left=ones(Float32, n),
                right=fill(-Float32(frame), n))
            if frame in (3, 8)
                # A downstream overflow must leave the upstream filter and
                # integrator history, as well as prior feedback, untouched.
                maximums = zeros(Float32, n)
                maximums[end] = floatmax(Float32)
                inputs = merge(inputs, (; left=maximums, right=maximums))
            end
            foreach(x -> fill!(x, Inf32), values(actual))
            loan = map(copy, inputs)
            @test try_submit_captured!(worker, loan)
            foreach(x -> fill!(x, NaN32), values(loan))
            @test !try_submit_captured!(worker, inputs)
            @test_throws FG.CapturedGraphBusy FG.reset!(worker)
            if frame in (1, 6)
                @test expire_captured!(worker)
                @test finish!(worker, actual, () -> error("expired")) === :discarded
            elseif frame == 4
                decision = function ()
                    @test_throws FG.CapturedGraphBusy try_take_captured!(
                        Returns(true), actual, worker)
                    @test_throws FG.CapturedGraphBusy try_submit_captured!(worker, inputs)
                    @test_throws FG.CapturedGraphBusy close(worker)
                    @test expire_captured!(worker)
                    return true
                end
                @test finish!(worker, actual, decision) === :discarded
            elseif frame == 5
                @test_throws ErrorException finish!(worker, actual, () -> error("lease lost"))
            elseif frame == 10
                @test finish!(worker, actual, Returns(false)) === :discarded
            elseif frame in (3, 8)
                @test finish!(worker, actual) === VectorLinearCombinationNonFiniteOutput
            else
                result = FG.process!(expected, reference, inputs)
                @test finish!(worker, actual) === result
                @test isequal(actual, expected)
                continue
            end
            @test all(x -> all(isinf, x), values(actual))
        end
    finally
        close(worker)
    end
    @test_throws InvalidStateException expire_captured!(worker)
end

function check_command(n)
    node = (name=:limit, label="pdm-command-f32",
        config=(actuator_count=n, command_limits=(-1f0, 1f0), slew_limit=0.25f0,
            initial_current=nothing, quantization_origin=nothing,
            quantization_step=nothing, dither_seed=nothing))
    graph = prepare_graph((; nodes=(node,), links=(), inputs=(input="limit:requested",),
        outputs=(demanded="limit:demanded", feedback="limit:constraint-feedback"));
        algorithms=(PdmCommandF32,))
    ready = Channel{Nothing}(1)
    worker = prepare_captured_worker(graph, CUDA.device(); on_ready=() -> put!(ready, nothing))
    actual = (demanded=zeros(Float32, n), feedback=zeros(Float32, n))
    try
        for frame in 1:4
            @test try_submit_captured!(worker, (; input=ones(Float32, n)))
            timedwait(() -> isready(ready), 60) === :ok || error("missing worker signal")
            take!(ready)
            if frame == 2
                @test try_take_captured!(Returns(false), actual, worker) === :discarded
            else
                @test try_take_captured!(Returns(true), actual, worker) ==
                    (demanded=true, feedback=true)
            end
            current = 0.25f0 * (frame - (frame >= 2))
            @test all(==(current), actual.demanded)
            @test all(==(1f0 - current), actual.feedback)
        end
        @test try_submit_captured!(worker, (; input=ones(Float32, n)))
    finally
        close(worker)
    end
    n == 2 && check_failed_signal(graph, actual)
end

function check_failed_signal(graph, outputs)
    # Deliberately violate the notification contract. A delayed signal
    # fails after the caller has already polled and submitted another frame.
    entered = Channel{Nothing}(1)
    gate = Base.Event()
    signal = function ()
        put!(entered, nothing)
        wait(gate)
        error("injected signal failure")
    end
    worker = prepare_captured_worker(graph, CUDA.device(); on_ready=signal)
    inputs = (; input=ones(Float32, 2))
    try
        @test try_submit_captured!(worker, inputs)
        timedwait(() -> isready(entered), 60) === :ok || error("missing worker signal")
        @test try_take_captured!(Returns(false), outputs, worker) === :discarded
        @test try_submit_captured!(worker, inputs)
        notify(gate)
        @test timedwait(() -> istaskfailed(worker.task), 60) === :ok
        @test_throws TaskFailedException try_take_captured!(Returns(true), outputs, worker)
    finally
        notify(gate)
        @test_throws TaskFailedException close(worker)
    end
end

@testset "CUDA workers advance history only on accepted frames" begin
    check_feedback(2)
    check_feedback(513)
    check_command(2)
    check_command(513)
end

end
