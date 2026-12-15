module FilterGraphsAgentExt

import Agent
import FilterGraphs as FG

struct CaptureAgent{W,M}
    worker::W
    started::Channel{Task}
    thread::Int
    previous_affinity::M
end

# Give the owner the actual Task for self-close detection and fault reporting.
# Startup is on the control plane. No channels are used for frame exchange.
Agent.on_start(a::CaptureAgent) = put!(a.started, current_task())
function Agent.on_close(a::CaptureAgent)
    close(a.started)
    if !isnothing(a.previous_affinity)
        FG.ThreadPinning.setaffinity(a.previous_affinity; threadid=a.thread)
    end
    return nothing
end

function Agent.do_work(a::CaptureAgent)
    state = FG._worker_phase(a.worker)
    state === FG._Closed && throw(Agent.AgentTerminationException())
    state === FG._Running || return 0
    phase = try
        FG._process_captured_slot!(a.worker)
    catch error
        # A callback failure is a fault even when its exception would
        # normally ask the runner for a cooperative stop.
        throw(CapturedException(error, catch_backtrace()))
    end
    phase === FG._Failed && throw(Agent.AgentTerminationException())
    return 1
end

function start_worker(worker, thread, idle_strategy, cpu)
    strategy = something(idle_strategy, Agent.BusySpinIdleStrategy())
    strategy isa Agent.IdleStrategy || throw(FG.GraphConfigurationError(
        "idle_strategy must be an Agent.IdleStrategy"))
    Agent.reset(strategy)
    previous = isnothing(cpu) ? nothing :
        FG.ThreadPinning.getaffinity(; threadid=thread, cutoff=nothing)
    agent = CaptureAgent(worker, Channel{Task}(1), thread, previous)
    # A failed notification must terminate the task, never retry the slot.
    runner = Agent.AgentRunner(strategy, agent;
        error_handler=(_, _) -> rethrow())
    try
        Agent.start_on_thread(runner, thread; cpuid=cpu)
        task = take!(agent.started)
        if !isnothing(cpu)
            mask = FG.ThreadPinning.getaffinity(; threadid=thread, cutoff=nothing)
            findall(!iszero, mask) == [cpu + 1] ||
                throw(FG.GraphConfigurationError("CUDA worker affinity mismatch"))
        end
        return task
    catch
        # Until the handoff succeeds the caller has no Task to join. An
        # interrupted wait must not leave an idle runner holding the graph.
        try
            close(runner, 0)
        catch error
            @error "Failed to close the starting capture agent" exception=(error, catch_backtrace())
        end
        rethrow()
    end
end

end
