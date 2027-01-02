module CapturedWorkerNodeTests

using FilterGraphAlgorithms, FilterGraphs, FilterGraphPipeWire, Test

include("data/support/native_callback.jl")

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

function worker_fixture()
    formats = (; x=AlgorithmFormat(Float32, (2,), "test.signal.f32/1"))
    executions = ntuple(_ -> (; host_inputs=(; x=zeros(Float32, 2))), 2)
    graph = FakeGraph(formats, formats, (; x=zeros(Float32, 2)), (; x=nothing),
        first(executions), (; x=true), nothing)
    types = FG.GraphResultTypes{typeof(graph.availability),Rejection}()
    return graph, executions, types, formats
end

@testset "PipeWire worker reservation and acceptance" begin
    ready = Channel{Nothing}(1)
    graph, executions, types, formats = worker_fixture()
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
        profile = hasfield(PW.NdArrayFilter, :profile_buffer) ? (nothing,) : ()
        filter = PW.NdArrayFilter(C_NULL, "smoke", nothing, Ref{Any}(nothing),
            ReentrantLock(), Threads.threadid(), false, false, native.Pod[],
            nothing, UInt32[], UInt32[], false,
            IdDict{native.AbstractCommandReceiver,Nothing}(), profile...)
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
# The native callback owns these two decisions. Keep the actual worker,
# callback buffers and metadata copies in the loop.
mutable struct CompletionLease
    reservations::Int
    allowed::Bool
end
PipeWireAO.defer_completion!(lease::CompletionLease) = (lease.reservations += 1)
PipeWireAO.claim_publication!(lease::CompletionLease) = lease.allowed
FG._captured_output_metadata_admitted(::FakeGraph, metadata::NamedTuple) = metadata
FG.reset!(graph::FakeGraph) = fill!(graph.host_outputs.x, 0)

@testset "worker publishes metadata and advances feedback only on acceptance" begin
    ready = Channel{Nothing}(1)
    graph, executions, types, formats = worker_fixture()
    worker = FG._captured_worker(graph, (; recorded=executions), nothing, types)
    bindings = PW._port_bindings(formats)
    owner = PW.CapturedWorkerOwner(worker, bindings, bindings,
        PW._metadata_snapshots(bindings), PW._metadata_snapshots(bindings),
        (1,), true, false, false, false)
    lease = CompletionLease(0, false)
    notify_ready = () -> put!(ready, nothing)
    worker.task = Threads.@spawn FG._run_captured_worker!(worker)
    try
        PW._warm_worker_node!(owner)
        worker.on_ready = notify_ready
        PW._prepare_owner(owner)
        data, result = Float32[4, 5], zeros(Float32, 2)
        header = BufferHeader(UInt32(0), UInt32(0), Int64(7), Int64(0), UInt64(13))
        src = native_callback_buffer(data; header, extra_property=Int64(91))
        dst = native_callback_buffer(result)
        GC.@preserve data result src dst begin
            inputs = NdArrayFilterBuffers{false}(Ptr{Cvoid}(pointer(src)), UInt32(1))
            outputs = NdArrayFilterBuffers{true}(Ptr{Cvoid}(pointer(dst)), UInt32(1))
            unavailable() = !iszero(native_callback_flags(dst) &
                PipeWireAO.LibPipeWire.PW_NDARRAY_FILTER_BUFFER_FLAG_OUTPUT_UNAVAILABLE)
            function submit()
                PW._set_outputs_unavailable!(values(bindings), outputs, 1)
                PW._submit_worker_frame!(owner, lease, inputs, outputs)
                read_signal(ready)
                @test owner.pending
            end
            submit()
            @test_throws FG.CapturedGraphBusy PW._submit_worker_frame!(owner, lease, inputs, outputs)
            PW._complete_worker_frame!(owner, lease, outputs)
            @test graph.executable === first(executions)
            @test unavailable()
            @test !owner.pending && !owner.rejected
            lease.allowed = true
            data .= (7, 8)
            submit()
            fill!(data, -1)
            PW._complete_worker_frame!(owner, lease, outputs)
            @test result == [7, 8]
            @test !unavailable()
            @test native_callback_header(dst, 1) == header
            @test native_callback_custom_value(dst) == 91
            @test graph.executable === last(executions)
            submit()
            PW._complete_worker_frame!(owner, lease, outputs)
            @test unavailable()
            @test owner.rejected && !owner.pending
            @test result == [7, 8]
            PW._submit_worker_frame!(owner, lease, inputs, outputs)
            @test lease.reservations == 3
            PW._reset_owner!(owner)
            @test !owner.rejected && graph.executable === first(executions)
            fill!(data, 2)
            submit()
            PW._complete_worker_frame!(owner, lease, outputs)
            @test result == [2, 2]
        end
    finally
        close(worker)
        close(ready)
    end
end

end
