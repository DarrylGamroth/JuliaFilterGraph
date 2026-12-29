#!/usr/bin/env julia

using FilterGraphAlgorithms
using FilterGraphPipeWire
using FilterGraphs
using PipeWireAO
import ThreadPinning

include(joinpath(@__DIR__, "gc_safe_wait.jl"))
const REPOSITORY_ROOT = normpath(joinpath(@__DIR__, ".."))

function write_callback_trace(path::AbstractString, trace)
    open(path, "w") do io
        gc_header = trace.record_gc ?
            ",gc_pause_start,gc_total_time_start_ns,gc_pause_end,gc_total_time_end_ns" : ""
        println(io, "callback,sequence,offset,start_ns,end_ns", gc_header)
        for index in 1:trace.count
            print(io,
                index, ',', trace.sequence[index], ',', trace.offset[index], ',',
                trace.start_ns[index], ',', trace.end_ns[index])
            if trace.record_gc
                print(io,
                    ',', trace.gc_pause_start[index], ',', trace.gc_total_time_start_ns[index],
                    ',', trace.gc_pause_end[index], ',', trace.gc_total_time_end_ns[index])
            end
            println(io)
        end
    end
    if trace.record_gc
        println("JULIA_CALLBACK_GC_BASELINE time_ns=$(trace.gc_initial_time_ns) " *
                "pauses=$(trace.gc_initial_pause) total_time_ns=$(trace.gc_initial_total_time_ns)")
    end
    println("JULIA_CALLBACK_TRACE records=$(trace.count) omitted=$(trace.omitted) path=$path")
    flush(stdout)
    return nothing
end

function pin_island_threads()
    cpu_list = get(ENV, "JULIA_RTC_PIN_CPUS", "")
    isempty(cpu_list) && return nothing
    first(ThreadPinning.threadids(; threadpool=:default)) == 1 ||
        throw(ArgumentError("pinned RTC island requires --threads=N,0"))
    cpus = parse.(Int, split(cpu_list, ','))
    length(cpus) == Threads.nthreads() || throw(
        ArgumentError("JULIA_RTC_PIN_CPUS must list one CPU per Julia thread"),
    )
    Threads.nthreads() >= 2 || throw(
        ArgumentError("pinned RTC workers require a separate quit-monitor thread"),
    )
    for (threadid, cpu) in enumerate(cpus)
        ThreadPinning.pinthread(cpu; threadid)
    end
    return nothing
end

function run_until_quit(node)
    quit_request = validate_stop_marker(ENV["JULIA_ISLAND_QUIT_REQUEST"])
    monitor_ready = Threads.Atomic{Bool}(false)
    published = Threads.Atomic{Bool}(false)
    finished = Threads.Atomic{Bool}(false)
    monitor = function ()
        monitor_ready[] = true
        while !finished[] && !ispath(quit_request)
            gc_safe_systemsleep(0.01)
        end
        while !finished[] && !published[]
            gc_safe_systemsleep(0.001)
        end
        finished[] && return nothing
        println("JULIA_ISLAND_QUIT_REQUESTED")
        flush(stdout)
        quit!(node)
        println("JULIA_ISLAND_QUIT_COMPLETED")
        flush(stdout)
    end
    # This standalone process is still unpublished. Exercise owned warmup and
    # monitor first-use work, then collect its temporary startup data once.
    FilterGraphPipeWire.prepare!(node; execution=:row_block, required_outputs=(:output,))
    ispath(quit_request)
    gc_safe_systemsleep(0)
    precompile(monitor, ())
    quit_monitor = if isempty(get(ENV, "JULIA_RTC_PIN_CPUS", ""))
        Threads.@spawn monitor()
    else
        ThreadPinning.@spawnat 2 monitor()
    end
    try
        while !monitor_ready[]
            GC.safepoint()
            gc_safe_systemsleep(0.001)
        end
        GC.gc(true)
        connect!(node)
        published[] = true
        println("JULIA_ISLAND_CONNECT_ACCEPTED")
        flush(stdout)
        try
            run!(node)
        catch error
            # The RTC source can disconnect after its drain period and before
            # the harness sends the explicit quit request. Keep the callback
            # count available to the runner, which still checks source and
            # command coverage before accepting a run.
            if !(error isa PipeWireAO.PipeWireError &&
                 error.operation === :pw_ndarray_filter_run && error.code == -32)
                rethrow()
            end
            println("JULIA_ISLAND_PEER_DISCONNECTED")
            flush(stdout)
        end
        wait(quit_monitor)
    finally
        finished[] = true
        wait(quit_monitor)
        close(node)
    end
    return nothing
end

function main()
    pin_island_threads()
    graph = prepare_graph(
        joinpath(REPOSITORY_ROOT, "fixtures", "pipewire", "progressive-rtc-latency.conf");
        algorithms=(PyramidMeasurementBlockF32, IncrementalDenseReconstructorF32,
                    LeakyIntegratorF32),
    )
    matrix = Matrix{Float32}(undef, 221, 3600)
    @inbounds for column in axes(matrix, 2), row in axes(matrix, 1)
        matrix[row, column] = Float32(mod(37 * row + 17 * column, 101) - 50) * 1.0f-5
    end
    replace_parameters!(graph, :reconstructor => matrix)
    capacity = parse(Int, ENV["JULIA_RTC_TRACE_CALLBACKS"])
    node = PipeWireNode(
        graph;
        name="test.julia.filter-graph-island.live", remote="pipewire-ao-0",
        rate=parse(Int, ENV["JULIA_RTC_FRAME_RATE"]) // 1,
        connect=false, fifo_inputs=true, trace_callbacks=capacity,
    )
    try
        run_until_quit(node)
    finally
        if capacity > 0
            write_callback_trace(
                joinpath(ENV["JULIA_RTC_TRACE_DIR"], "julia-graph-callbacks.csv"),
                node.owner.callback_trace,
            )
        end
        isopen(node) && close(node)
    end
    println("JULIA_PROGRESSIVE_RESULT callbacks=$(node.owner.process_count)")
end

main()
