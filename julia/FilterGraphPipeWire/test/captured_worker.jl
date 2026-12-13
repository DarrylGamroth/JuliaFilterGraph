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

function submission_bytes(graph, executions, types, sample, metadata)
    # Measure the frontend in isolation. No concurrent worker consumes this slot.
    slot = FG._captured_worker(graph, (; recorded=executions), nothing, types)
    return @allocated FG._submit_captured_admitted!(
        Returns(nothing), FG._worker_copy!, slot, sample, metadata)
end

function read_signal(ready)
    timedwait(() -> isready(ready), 10.0; pollint=0.001) === :ok ||
        error("worker notification timed out")
    @test take!(ready) === nothing
end

@testset "PipeWire worker reservation and acceptance" begin
    ready = Channel{Nothing}(1)
    format = AlgorithmFormat(Float32, (2,), "test.signal.f32/1")
    formats = (; x=format)
    executions = ((; host_inputs=(; x=zeros(Float32, 2))), (; host_inputs=(; x=zeros(Float32, 2))))
    graph = FakeGraph(formats, formats, (; x=zeros(Float32, 2)), (; x=nothing),
        first(executions), (; x=true), nothing)
    types = FG.GraphResultTypes{typeof(graph.availability),Rejection}()
    frame = (; x=Float32[2, 3])
    metadata = (; x=FilterGraphAlgorithms._admitted_sample_metadata(SampleMetadata(17)))
    submission_bytes(graph, executions, types, frame, metadata)
    @test submission_bytes(graph, executions, types, frame, metadata) == 0

    worker = FG._captured_worker(graph, (; recorded=executions), () -> put!(ready, nothing), types)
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
        read_signal(ready)
        @test_throws DimensionMismatch FG.try_take_captured!(Returns(true), (; x=Float32[0]), worker)
        @test FG._worker_phase(worker) === FG._Complete
        out = (; x=zeros(Float32, 2))
        @test FG.try_take_captured!(Returns(true), out, worker) === graph.availability
        @test out.x == Float32[2, 3]
        @test graph.executable === last(executions)
        @test !worker.metadata.x.present

        facts = SampleMetadata(17; terminal=true)
        @test FG.try_submit_captured!(worker, (; x=Float32[4, 5]), (; x=facts))
        read_signal(ready)
        @test worker.metadata.x.present && worker.metadata.x.value === facts
        @test worker.inputs.x === last(executions).host_inputs.x
        owner = PW.CapturedWorkerOwner(worker, formats, formats,
            PW._metadata_snapshots(formats), PW._metadata_snapshots(formats),
            (1,), true, true, true, false)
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
        read_signal(ready)
        @test !worker.metadata.x.present
        @test FG.try_take_captured!(Returns(true), out, worker) === LowFlux
        @test graph.executable === last(executions)
        @test out.x == Float32[2, 3]
    finally
        close(worker)
        close(ready)
    end
end

end
