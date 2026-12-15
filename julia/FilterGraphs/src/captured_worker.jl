# One serialized frontend owns admission and publication. Only the worker
# enters CUDA during execution. Release/acquire transfers the whole slot.
@enum _WorkerPhase::UInt8 _Idle _Running _Complete _Deciding _Failed _Closed

mutable struct CapturedWorker{G,P,I,M,R}
    graph::G
    phases::P
    task::Task
    @atomic state::_WorkerPhase
    expired::Bool
    reverse::Bool
    inputs::I
    metadata::M
    result::Union{Nothing,R}
    failure::Any
    on_ready::Any
end

# Size the single slot for the prepared graph. In particular, keep admitted
# metadata concrete through publication, including when a sample has no facts.
_worker_inputs(executable) = executable.host_inputs

function _captured_worker(graph, phases, on_ready, ::GraphResultTypes{A,F}) where {A,F}
    inputs = _worker_inputs(graph.executable)
    metadata = map(FilterGraphAlgorithms._admitted_sample_metadata, graph.default_input_metadata)
    return CapturedWorker{typeof(graph),typeof(phases),typeof(inputs),typeof(metadata),Union{A,F}}(
        graph, phases, current_task(), _Idle, false, false, inputs, metadata,
        nothing, nothing, on_ready)
end

function _retain_paired_state end

_paired_nodes(context, args...) =
    throw(GraphConfigurationError("paired capture requires a qualified CUDA backend"))

_worker_phase(worker) = @atomic :acquire worker.state
_set_worker_phase!(worker, state) = @atomic :release worker.state = state

"""
    prepare_captured_worker(graph, device; on_ready=nothing, agent_thread=nothing,
                            worker_cpu=nothing, idle_strategy=nothing, kwargs...)

Record two CUDA executions for whole-frame acceptance. Takes the same keywords
as [`prepare_captured_graph`](@ref). Only explicitly qualified adapters are
accepted. Feedback, if present, must bind one private final vector result to
a single integrator. Failed or expired frames preserve *all* earlier history.

Use one serialized caller, two or more default Julia threads and an available
worker CPU. The default polling task yields while idle. For a dedicated
worker, load Agent.jl and set `agent_thread` to an otherwise unused
default Julia thread ID distinct from the caller. The assigned runner uses
`Agent.BusySpinIdleStrategy()` by default. Pass `idle_strategy` to choose
`Agent.YieldingIdleStrategy()` or a configured `Agent.BackoffIdleStrategy`.
Backoff parks the runtime thread and can delay both pickup and shutdown.
Use a separate strategy per worker.
On Linux use `worker_cpu` or the deployment setting `FILTERGRAPH_CUDA_WORKER_CPU`
to pin that thread to a zero-based OS CPU. Placement is verified before startup
returns and the previous affinity is restored when the agent stops. The setting
requires a dedicated `agent_thread`. It does not change scheduling priority.

The optional zero-argument
`on_ready` callback runs on the worker after each result is available, including
rejections and faults. It must only signal an external loop and must never
block or throw. Keep its target alive through close. The loop must poll and
check freshness on its own thread.
If setup includes an explicit `GC.gc()`, call `CUDA.synchronize()` afterwards
on the control plane, before admitting frames. This gives CUDA.jl a chance
to reclaim retired GPU resources before the first worker synchronization.
A shared Julia thread pool does not reserve a thread. Always `close` on the control
plane, where waiting for the driver is permitted. Keep the worker's graph,
staging and executables private. No scheduling or deadline guarantee is made.
"""
function prepare_captured_worker(graph::PreparedGraph, device;
        on_ready=nothing, agent_thread=nothing, worker_cpu=nothing, idle_strategy=nothing,
        kwargs...)
    if haskey(ENV, "FILTERGRAPH_CUDA_WORKER_CPU")
        text = ENV["FILTERGRAPH_CUDA_WORKER_CPU"]
        cpu = occursin(r"\A[0-9]+\z", text) ? tryparse(Int, text) : nothing
        isnothing(cpu) && throw(GraphConfigurationError("invalid FILTERGRAPH_CUDA_WORKER_CPU"))
        isnothing(worker_cpu) || worker_cpu === cpu || throw(GraphConfigurationError(
            "worker_cpu conflicts with FILTERGRAPH_CUDA_WORKER_CPU"))
        worker_cpu = cpu
    end
    if !isnothing(worker_cpu)
        worker_cpu isa Int && worker_cpu >= 0 && Sys.islinux() && !isnothing(agent_thread) ||
            throw(GraphConfigurationError("worker_cpu requires a Linux CPU and agent_thread"))
    end
    Threads.threadpoolsize(:default) >= 2 || throw(GraphConfigurationError(
        "captured worker requires at least two default threads"))
    agent = if isnothing(agent_thread)
        isnothing(idle_strategy) || throw(GraphConfigurationError(
            "idle_strategy requires agent_thread"))
        nothing
    else
        agent_thread isa Int && 1 <= agent_thread <= Threads.maxthreadid() &&
            Threads.threadpool(agent_thread) === :default && agent_thread != Threads.threadid() ||
            throw(GraphConfigurationError("agent_thread must be a separate default Julia thread"))
        ext = Base.get_extension(FilterGraphs, :FilterGraphsAgentExt)
        isnothing(ext) && throw(GraphConfigurationError("load Agent.jl to use agent_thread"))
        ext
    end
    owner, phases = _prepare_capture_owner(graph, device, true; kwargs...)
    worker = _captured_worker(owner, phases, on_ready, owner.result_types)
    reset!(worker)
    worker.task = if isnothing(agent)
        Threads.@spawn _run_captured_worker!(worker)
    else
        agent.start_worker(worker, agent_thread, idle_strategy, worker_cpu)
    end
    return worker
end

function _run_captured_worker!(worker)
    while true
        state = _worker_phase(worker)
        state === _Closed && return
        if state === _Running
            _process_captured_slot!(worker) === _Failed && return
        else
            yield()
        end
    end
end

function _process_captured_slot!(worker)
    graph = worker.graph
    phase = try
        worker.result = _process_captured_admitted!(graph.host_outputs,
            graph, worker.inputs, worker.metadata, graph.result_types)
        _Complete
    catch error
        worker.failure = error
        _Failed
    end
    # Snapshot the signal before exposing completion. An idle frontend
    # can attach its listener after consuming a warmup frame.
    on_ready = worker.on_ready
    _set_worker_phase!(worker, phase)
    # After release the caller may already be deciding or closing. A
    # failed signal must terminate the task without overwriting its state.
    on_ready === nothing || on_ready()
    return phase
end

function _check_worker(worker)
    state = _worker_phase(worker)
    state === _Deciding && throw(CapturedGraphBusy())
    state === _Failed && throw(worker.failure)
    state === _Closed && throw(InvalidStateException("captured worker closed", :closed))
    if istaskdone(worker.task)
        istaskfailed(worker.task) && throw(TaskFailedException(worker.task))
        # A runner may also stop cooperatively on an interrupt.
        throw(InvalidStateException("captured worker stopped", :closed))
    end
    return state
end

_worker_copy!(::Tuple{}, ::Tuple{}) = nothing
function _worker_copy!(destinations::Tuple, sources::Tuple)
    copyto!(first(destinations), first(sources))
    return _worker_copy!(Base.tail(destinations), Base.tail(sources))
end

"""
    try_submit_captured!(worker, inputs[, metadata]) -> Bool

Stage host inputs before returning. False means the single slot is still
occupied, even if a previous frame has already expired or finished.
"""
function try_submit_captured!(worker::CapturedWorker, inputs::NamedTuple,
        metadata::NamedTuple=worker.graph.default_input_metadata)
    _check_worker(worker) === _Idle || return false
    g = worker.graph
    ordered = _validate_external_arrays(:input, g.input_formats, inputs)
    all(a -> a isa Array, values(ordered)) ||
        throw(ArgumentError("worker submission requires host Arrays"))
    admitted_metadata = _validate_external_metadata(g.input_formats, metadata)
    return _submit_captured_admitted!(Returns(nothing), _worker_copy!, worker, ordered,
        admitted_metadata)
end

# The frontend can stage from a loan and reserve a completion notification
# before the worker can acquire the slot. Neither the loan nor the reservation
# callback crosses the release boundary.
function _submit_captured_admitted!(reserve, copy_inputs!, worker::CapturedWorker,
        inputs::NamedTuple, metadata::NamedTuple)
    _check_worker(worker) === _Idle || return false
    g = worker.graph
    worker.inputs = _stage_callback_inputs!(copy_inputs!, g.executable,
        g.executable.host_inputs, inputs)
    worker.metadata = map(FilterGraphAlgorithms._admitted_sample_metadata, metadata)
    worker.expired = false
    reserve()
    _set_worker_phase!(worker, _Running)
    return true
end

"""Irrevocably expire the pending frame without releasing its buffers."""
function expire_captured!(worker::CapturedWorker)
    if _worker_phase(worker) !== _Deciding
        _check_worker(worker) === _Idle && return false
    end
    worker.expired = true
    return true
end

"""
    try_take_captured!(accept, outputs, worker)

Poll once. Return `nothing` while running, `:discarded` after expiry, or the
ordinary captured result. The predicate runs only after completion and must
check the command lease with enough margin for publication. Only a successful
accepted frame changes the supplied host Arrays or advances controller state.
"""
function try_take_captured!(accept, outputs::NamedTuple, worker::CapturedWorker)
    g = worker.graph
    prepare = function ()
        formats = _select_captured_ports(g.output_formats, keys(g.host_outputs))
        ordered = _validate_external_arrays(:output, formats, outputs)
        all(a -> a isa Array, values(ordered)) ||
            throw(ArgumentError("worker publication requires host Arrays"))
        _validate_external_output_aliases!(keys(formats), values(ordered))
        return ordered
    end
    decide = function (ordered)
        accept() && !worker.expired || return false
        _worker_copy!(values(ordered), values(g.host_outputs))
        return true
    end
    return _take_captured_admitted!(decide, worker, prepare)
end

function _take_captured_admitted!(decide, worker::CapturedWorker, prepare=Returns(nothing))
    state = _check_worker(worker)
    state === _Running && return nothing
    state === _Complete || throw(ArgumentError("no pending captured frame"))
    g = worker.graph
    if worker.expired
        _set_worker_phase!(worker, _Idle)
        return :discarded
    end
    result = worker.result
    if result === g.availability
        publication = prepare()
        _set_worker_phase!(worker, _Deciding)
        try
            # Only expiry may re-enter the decision. A throwing predicate
            # discards this candidate and leaves the accepted slot intact.
            decide(publication) && !worker.expired || return :discarded
            worker.reverse = !worker.reverse
            g.executable = worker.phases.recorded[worker.reverse ? 2 : 1]
            return result
        finally
            _set_worker_phase!(worker, _Idle)
        end
    end
    _set_worker_phase!(worker, _Idle)
    return result
end

"""Reset accepted state and delayed feedback at an idle control-plane boundary."""
function reset!(worker::CapturedWorker)
    _check_worker(worker) === _Idle || throw(CapturedGraphBusy())
    g = worker.graph
    g.executable = first(worker.phases.recorded)
    worker.reverse = false
    try
        reset!(g)
    catch error
        worker.failure = error
        _set_worker_phase!(worker, _Failed)
        rethrow()
    end
    return worker
end

function Base.close(worker::CapturedWorker)
    (current_task() === worker.task || _worker_phase(worker) === _Deciding) &&
        throw(CapturedGraphBusy())
    # Control plane only. Wait for a real completion even on expiry.
    while _worker_phase(worker) === _Running && !istaskdone(worker.task)
        yield()
    end
    _set_worker_phase!(worker, _Closed)
    wait(worker.task)
    return nothing
end
