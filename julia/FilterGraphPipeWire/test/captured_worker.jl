module CapturedWorkerNodeTests

using FilterGraphAlgorithms, FilterGraphs, FilterGraphPipeWire, Test

const FG = FilterGraphs
const PW = FilterGraphPipeWire
@enum Rejection LowFlux

mutable struct FakeGraph{F,E}
    input_formats::F
    output_formats::F
    host_outputs::NamedTuple{(:x,),Tuple{Vector{Float32}}}
    default_input_metadata::NamedTuple{(:x,),Tuple{Nothing}}
    executable::E
    availability::NamedTuple{(:x,),Tuple{Bool}}
    result_types::Nothing
end

function FG._process_captured_admitted!(out, g::FakeGraph, input, metadata, ::Nothing)
    input.x[1] < 0 && return LowFlux
    copyto!(out.x, input.x)
    return g.availability
end

function read_signal(fd)
    event = Ref(UInt64(0))
    status = timedwait(10.0; pollint=0.001) do
        result = @ccall eventfd_read(fd::Cint, event::Ref{UInt64})::Cint
        result == 0 && return true
        Base.Libc.errno() in (Base.Libc.EAGAIN, Base.Libc.EINTR) || error("eventfd read failed")
        return false
    end
    status === :ok || error("worker notification timed out")
    @test event[] == 1
end

@testset "PipeWire worker reservation and acceptance" begin
    # Linux EFD_NONBLOCK prevents a lost notification from hanging CI.
    fd = @ccall eventfd(UInt32(0)::Cuint, Cint(0x800)::Cint)::Cint
    fd >= 0 || error("eventfd creation failed")
    format = AlgorithmFormat(Float32, (2,), "test.signal.f32/1")
    formats = (; x=format)
    executions = ((; host_inputs=(; x=zeros(Float32, 2))), (; host_inputs=(; x=zeros(Float32, 2))))
    graph = FakeGraph(formats, formats, (; x=zeros(Float32, 2)), (; x=nothing),
        first(executions), (; x=true), nothing)
    worker = FG.CapturedWorker(graph, (; recorded=executions), current_task(), FG._Idle,
        false, false, NamedTuple(), NamedTuple(), nothing, nothing, PW.CapturedCompletionSignal(fd))
    worker.task = Threads.@spawn FG._run_captured_worker!(worker)
    try
        sample = (; x=Float32[2, 3])
        @test_throws ErrorException FG._submit_captured_admitted!(() -> error("no lease"),
            FG._worker_copy!, worker, sample, graph.default_input_metadata)
        @test FG._worker_phase(worker) === FG._Idle
        @test FG._submit_captured_admitted!(() -> begin
                @test FG._worker_phase(worker) === FG._Idle
                @test graph.executable.host_inputs.x == sample.x
            end, FG._worker_copy!, worker, sample, graph.default_input_metadata)
        fill!(sample.x, Inf32)
        read_signal(fd)
        @test_throws DimensionMismatch FG.try_take_captured!(Returns(true), (; x=Float32[0]), worker)
        @test FG._worker_phase(worker) === FG._Complete
        out = (; x=zeros(Float32, 2))
        @test FG.try_take_captured!(Returns(true), out, worker) === graph.availability
        @test out.x == Float32[2, 3]
        @test graph.executable === last(executions)

        @test FG.try_submit_captured!(worker, (; x=Float32[4, 5]))
        read_signal(fd)
        owner = PW.CapturedWorkerOwner(worker, formats, formats,
            PW._metadata_snapshots(formats), PW._metadata_snapshots(formats),
            (1,), true, fd, true, true, false)
        no_inputs = PW.NdArrayFilterBuffers{false}(C_NULL, 0)
        no_outputs = PW.NdArrayFilterBuffers{true}(C_NULL, 0)
        native = PW.PipeWireAO
        filter = PW.NdArrayFilter(C_NULL, "smoke", nothing, Ref{Any}(nothing),
            ReentrantLock(), Threads.threadid(), false, false, native.Pod[],
            nothing, UInt32[], UInt32[], false,
            IdDict{native.AbstractCommandReceiver,Nothing}())
        PW._deactivate_owner(owner)
        @test !(@atomic :acquire owner.active)
        @test_throws FilterGraphs.CapturedGraphBusy PW._reset_owner!(owner)
        PW.GraphProcessCallback(owner)(filter, no_inputs, no_outputs)
        @test !owner.pending
        @test graph.executable === last(executions)
        @test FG._worker_phase(worker) === FG._Idle

        @test FG.try_submit_captured!(worker, (; x=Float32[-1, 0]))
        read_signal(fd)
        @test FG.try_take_captured!(Returns(true), out, worker) === LowFlux
        @test graph.executable === last(executions)
        @test out.x == Float32[2, 3]
    finally
        close(worker)
        @ccall close(fd::Cint)::Cint
    end
end

end
