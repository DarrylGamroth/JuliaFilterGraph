# Run with the package project on LOAD_PATH and a test environment with PipeWireAO.
using Test, PipeWireAO, FilterGraphAlgorithms, FilterGraphPipeWire

include(joinpath(@__DIR__, "../examples/multirate-exposure/live-driver.jl"))

const FGPW = FilterGraphPipeWire
const DIAGNOSTIC_NAME = "test.filtergraph.diagnostic.detector"
const DIAGNOSTIC_SCHEMA = "test.diagnostic.detector/1"
const DIAGNOSTIC_RECORD = MetadataRequirement(0x0340, sizeof(UInt32); required=true)
const DIAGNOSTIC_DOMAIN = AcquisitionDomain(ntuple(UInt8, 16))

function diagnostic_wait(predicate)
    timedwait(predicate, 10; pollint=0.005) == :ok ||
        error("the diagnostic test deadline expired")
    return nothing
end

function diagnostic_metadata(sequence; extra=())
    header = BufferHeader(SPA.META_HEADER_FLAG_MARKER, 0, 100 * sequence, 0, sequence)
    records = MetadataSnapshot((
        MetadataRequirement(SPA.META_ACQUISITION_IDENTITY),
        MetadataRequirement(SPA.META_EXPOSURE_TIMING),
        DIAGNOSTIC_RECORD,
        extra...,
    ))
    writable = writable_metadata_records(records)
    set_acquisition_identity!(writable, AcquisitionIdentity(DIAGNOSTIC_DOMAIN, 9, sequence))
    set_exposure_timing!(writable, ExposureTiming(; duration_nanoseconds=120))
    set_metadata_bytes!(writable, DIAGNOSTIC_RECORD.type, [0x10, 0x20, 0x30, 0x40])
    return header, records
end

function offer_diagnostic!(publisher, sequence; extra=())
    slot = FGPW._acquire_diagnostic!(publisher)
    slot === nothing && return false
    slot.payload .= Float64(sequence) .+ [1 2 3; 4 5 6]
    header, records = diagnostic_metadata(sequence; extra)
    slot.snapshot.metadata = FGPW._buffer_metadata(header, PipeWireAO.metadata_records(records))
    PipeWireAO.capture_metadata!(slot.snapshot.records, records)
    slot.snapshot.present = true
    FGPW._complete_diagnostic!(publisher, slot)
    return true
end

function diagnostic_private_sink(f, remote, publisher)
    loop = ThreadLoop("diagnostic sink")
    context = core = registry = sink = link = nothing
    receipts = []
    try
        context, core, registry, sink = with_thread_loop_lock(loop) do _
            context = Context(loop)
            core = CoreConnection(context; properties=("remote.name" => remote,))
            registry = Registry(core)
            buffer = StreamBuffer()
            parameters = FGPW._diagnostic_buffer_parameters(publisher)
            function on_process(stream)
                dequeue_buffer!(buffer, stream) || return nothing
                try
                    data = buffer_data(buffer)
                    chunk_info(data).size == payload_size(publisher.format) || return nothing
                    records = metadata_records(buffer)
                    opaque = metadata_record(records, DIAGNOSTIC_RECORD.type)
                    push!(receipts, (; header=buffer_header(buffer), identity=acquisition_identity(records),
                        timing=exposure_timing(records), opaque=collect(metadata_bytes(opaque)),
                        data=copy(reinterpret(Float64, buffer_memory(data, payload_size(publisher.format))))))
                finally
                    queue_buffer!(buffer, stream)
                end
                return nothing
            end
            function on_param_changed(stream, id, parameter)
                id == SPA.PARAM_FORMAT && parameter !== nothing || return nothing
                ndarray_schema(parameter) == DIAGNOSTIC_SCHEMA ||
                    error("the sink negotiated a different scientific schema")
                NdArrayFormat(parameter; expected_rank=2) == publisher.format ||
                    error("the sink negotiated a different format")
                update_params!(stream, parameters)
                return nothing
            end
            sink = Stream(core, "test.filtergraph.diagnostic.sink";
                properties=("node.name" => "test.filtergraph.diagnostic.sink",
                    "media.type" => "Application", "node.reliable" => "true"),
                on_process, on_param_changed)
            precompile(on_process, (typeof(sink),))
            precompile(on_param_changed, (typeof(sink), UInt32, Pod))
            connect!(sink, :input; flags=STREAM_MAP_BUFFERS | STREAM_NO_CONVERT,
                params=(ndarray_format(publisher.format; schema=DIAGNOSTIC_SCHEMA), parameters...))
            return context, core, registry, sink
        end
        start!(loop)
        ports = Ref{NTuple{4,UInt32}}()
        diagnostic_wait() do
            with_thread_loop_lock(loop) do _
                nodes = find_globals(registry; interface="PipeWire:Interface:Node",
                    properties=("node.name" => DIAGNOSTIC_NAME,))
                isempty(nodes) && return false
                output_node = only(nodes).id
                input_node = node_id(sink)
                input_node === nothing && return false
                outputs = find_globals(registry; interface="PipeWire:Interface:Port",
                    properties=("node.id" => string(output_node), "port.direction" => "out",
                        "port.name" => "detector"))
                inputs = find_globals(registry; interface="PipeWire:Interface:Port",
                    properties=("node.id" => string(input_node), "port.direction" => "in"))
                (isempty(outputs) || isempty(inputs)) && return false
                ports[] = (output_node, input_node, only(outputs).id, only(inputs).id)
                return true
            end
        end
        output_node, input_node, output_port, input_port = ports[]
        link = with_thread_loop_lock(loop) do _
            create_object(core, "link-factory", Link; properties=(
                "link.output.node" => string(output_node), "link.output.port" => string(output_port),
                "link.input.node" => string(input_node), "link.input.port" => string(input_port),
                "object.linger" => "false",
            ))
        end
        return f(loop, link, sink, receipts)
    finally
        stop!(loop)
        with_thread_loop_lock(loop) do _
            for resource in (link, sink, registry, core, context)
                resource === nothing || close(resource)
            end
        end
        close(loop)
    end
end

@testset "independent diagnostic publisher" begin
    LiveDriver.with_private_core() do remote
        format = AlgorithmFormat(Float64, (2, 3), DIAGNOSTIC_SCHEMA)
        released = Threads.Atomic{Int}(0)
        allow_publish = Threads.Atomic{Bool}(false)
        publisher = FGPW.DiagnosticPublisher(DIAGNOSTIC_NAME, :detector, format, nothing;
            remote, boundary_layout=RowMajorLayout(), metadata=(DIAGNOSTIC_RECORD,), capacity=2,
            prepare_transfer=(_ -> allow_publish), ready=transfer -> transfer[],
            drain=(_ -> Threads.atomic_add!(released, 1)))
        try
            start!(publisher)
            @test !offer_diagnostic!(publisher, 1)
            @test FGPW._diagnostic_status(publisher).overruns == 0
            diagnostic_private_sink(remote, publisher) do loop, link, sink, receipts
                diagnostic_wait(() -> FGPW._diagnostic_status(publisher).subscribed)
                @test offer_diagnostic!(publisher, 2)
                @test offer_diagnostic!(publisher, 3)
                @test !offer_diagnostic!(publisher, 4)
                @test FGPW._diagnostic_status(publisher).overruns == 1

                # Reset invalidates both pending transfers. The producer can
                # use the slots again only after the consumer polls retirement.
                FGPW._reset_diagnostic!(publisher)
                allow_publish[] = true
                diagnostic_wait(() -> FGPW._diagnostic_status(publisher).discarded == 2)
                @test offer_diagnostic!(publisher, 5)
                @test offer_diagnostic!(publisher, 6)
                diagnostic_wait() do
                    with_thread_loop_lock(loop) do _
                        PipeWireAO._check_callback_error(sink)
                        length(receipts) >= 2
                    end
                end
                with_thread_loop_lock(loop) do _
                    @test length(receipts) == 2
                    for (sequence, receipt) in zip(5:6, receipts)
                        @test receipt.header.sequence == sequence
                        @test receipt.header.pts == 100 * sequence
                        @test receipt.identity == AcquisitionIdentity(DIAGNOSTIC_DOMAIN, 9, sequence)
                        @test receipt.timing.duration_nanoseconds == 120
                        @test receipt.opaque == [0x10, 0x20, 0x30, 0x40]
                        @test receipt.data == sequence .+ [1, 2, 3, 4, 5, 6]
                    end
                end
                # This record has no negotiated transport storage. The offer
                # must fail atomically, then a later offer must still arrive.
                extra = (MetadataRequirement(0x0341, sizeof(UInt32)),)
                @test offer_diagnostic!(publisher, 7; extra)
                diagnostic_wait(() -> FGPW._diagnostic_status(publisher).discarded == 3)
                @test offer_diagnostic!(publisher, 8)
                diagnostic_wait() do
                    with_thread_loop_lock(loop) do _
                        PipeWireAO._check_callback_error(sink)
                        length(receipts) == 3
                    end
                end
                with_thread_loop_lock(loop) do _
                    @test last(receipts).identity == AcquisitionIdentity(DIAGNOSTIC_DOMAIN, 9, 8)
                    close(link)
                end
                diagnostic_wait(() -> !FGPW._diagnostic_status(publisher).subscribed)
                @test !offer_diagnostic!(publisher, 9)
            end
        finally
            close(publisher)
        end
        @test released[] == 2
        status = FGPW._diagnostic_status(publisher)
        @test status.offered == 6
        @test status.published == 3
        @test status.errors == 1
    end
end

@testset "latest diagnostic cadence and failed transfer" begin
    LiveDriver.with_private_core() do remote
        format = AlgorithmFormat(Float64, (2, 3), DIAGNOSTIC_SCHEMA)
        allow_publish = Threads.Atomic{Bool}(false)
        publisher = FGPW.DiagnosticPublisher(DIAGNOSTIC_NAME, :detector, format, 2;
            remote, boundary_layout=RowMajorLayout(), metadata=(DIAGNOSTIC_RECORD,),
            prepare_transfer=(_ -> allow_publish), ready=transfer -> transfer[], drain=(_ -> nothing))
        try
            @test publisher.format.rate == SPA.Fraction(2, 1)
            start!(publisher)
            diagnostic_private_sink(remote, publisher) do loop, link, sink, receipts
                diagnostic_wait(() -> FGPW._diagnostic_status(publisher).subscribed)
                accepted = (offer_diagnostic!(publisher, 11), offer_diagnostic!(publisher, 12))
                @test accepted == (true, false)
                sleep(0.55)
                @test offer_diagnostic!(publisher, 13)
                allow_publish[] = true
                diagnostic_wait(() -> FGPW._diagnostic_status(publisher).published == 1)
                diagnostic_wait() do
                    with_thread_loop_lock(loop) do _
                        PipeWireAO._check_callback_error(sink)
                        length(receipts) == 1
                    end
                end
                with_thread_loop_lock(loop) do _
                    @test only(receipts).identity == AcquisitionIdentity(DIAGNOSTIC_DOMAIN, 9, 13)
                end
                @test FGPW._diagnostic_status(publisher).discarded == 1
                diagnostic_wait() do
                    time_ns() - publisher.last_capture_ns >= publisher.interval_ns
                end
                slot = FGPW._acquire_diagnostic!(publisher)
                @test slot !== nothing
                FGPW._cancel_diagnostic!(publisher, slot; failed=true)
                @test !offer_diagnostic!(publisher, 14)
                @test FGPW._diagnostic_status(publisher).failed
                @test FGPW._diagnostic_status(publisher).errors == 1
            end
        finally
            close(publisher)
        end
    end
end

@testset "diagnostic cleanup" begin
    format = AlgorithmFormat(Float32, (1,), "test.diagnostic.scalar/1")
    prepared = Ref(0)
    drained = Int[]
    function prepare(_)
        prepared[] += 1
        prepared[] == 3 && error("injected transfer preparation error")
        return prepared[]
    end
    function drain(index)
        push!(drained, index)
        index == 1 && error("injected partial cleanup error")
        return nothing
    end
    @test_throws CompositeException FGPW.DiagnosticPublisher(DIAGNOSTIC_NAME, :detector, format, 20;
        capacity=3, prepare_transfer=prepare, drain)
    @test drained == [1, 2]

    failure = Ref(true)
    prepared[] = 0
    empty!(drained)
    function retryable_drain(index)
        push!(drained, index)
        if index == 2 && failure[]
            failure[] = false
            error("injected transfer drain error")
        end
        return nothing
    end
    publisher = FGPW.DiagnosticPublisher(DIAGNOSTIC_NAME, :detector, format, 20;
        capacity=2, prepare_transfer=prepare, drain=retryable_drain)
    @test_throws CompositeException close(publisher)
    @test !publisher.closed
    @test FGPW._acquire_diagnostic!(publisher) === nothing
    close(publisher)
    close(publisher)
    @test drained == [1, 2, 2]

    LiveDriver.with_private_core() do remote
        unavailable = FGPW.DiagnosticPublisher(DIAGNOSTIC_NAME, :detector, format, 20;
            remote=remote * "-missing")
        try
            @test_throws PipeWireAO.PipeWireError start!(unavailable)
            @test unavailable.transport === nothing
        finally
            close(unavailable)
        end

        publisher = FGPW.DiagnosticPublisher(DIAGNOSTIC_NAME, :detector, format, 20; remote)
        event = nothing
        try
            start!(publisher)
            transport = publisher.transport
            outcome = Channel{Any}(1)
            event = PipeWireAO.EventSource(transport.loop, (_, _) -> begin
                try
                    close(publisher)
                    put!(outcome, nothing)
                catch error
                    put!(outcome, error)
                end
                nothing
            end)
            PipeWireAO.signal!(event)
            diagnostic_wait(() -> isready(outcome))
            @test take!(outcome) isa InvalidStateException
            @test publisher.transport === transport && isopen(transport.timer) &&
                isopen(transport.filter) && isopen(transport.core)
        finally
            event === nothing || close(event)
            close(publisher)
        end
        @test publisher.closed
    end
end

@testset "diagnostic channel declarations" begin
    LiveDriver.with_private_core() do remote
        format = AlgorithmFormat(Float32, (8,), SHACK_HARTMANN_SUMMARY_V1)
        publisher = FGPW.DiagnosticPublisher(DIAGNOSTIC_NAME, :summary, format, 20;
            remote, channel_units=(summary=(mean_flux="ADC count",),))
        registry = node = nothing
        try
            start!(publisher)
            transport = publisher.transport
            loop = transport.loop
            registry = with_thread_loop_lock(_ -> Registry(transport.core), loop)
            entries = Ref{Any}()
            diagnostic_wait() do
                with_thread_loop_lock(loop) do _
                    entries[] = find_globals(registry; interface="PipeWire:Interface:Node",
                        properties=("node.name" => DIAGNOSTIC_NAME,))
                    return length(entries[]) == 1
                end
            end
            parameters = Dict{UInt32,Pod}()
            node = with_thread_loop_lock(loop) do _
                bind(registry, only(entries[]), Node; on_param=(_, _, id, _, _, value) -> begin
                    value === nothing || (parameters[id] = value)
                    nothing
                end)
            end
            roundtrip(transport.core)
            with_thread_loop_lock(loop) do _
                enum_params!(node, SPA.PARAM_PROP_INFO)
                enum_params!(node, SPA.PARAM_PROPS)
            end
            diagnostic_wait() do
                with_thread_loop_lock(loop) do _
                    haskey(parameters, SPA.PARAM_PROP_INFO) && haskey(parameters, SPA.PARAM_PROPS)
                end
            end
            with_thread_loop_lock(loop) do _
                declaration = SPA.PropInfo(parameters[SPA.PARAM_PROP_INFO])
                @test declaration.name == FGPW._CHANNELS_PROPERTY
                @test declaration.flags & SPA.PROPERTY_READONLY != 0
                values = SPA.Props(parameters[SPA.PARAM_PROPS]).values
                channels = PipeWireAO.pod_value(String, only(values).second)
                @test only(values).first == FGPW._CHANNELS_PROPERTY
                @test occursin("\"name\":\"mean_flux\"", channels) &&
                    occursin("\"units\":\"ADC count\"", channels)
            end
        finally
            if publisher.transport !== nothing
                with_thread_loop_lock(publisher.transport.loop) do _
                    node === nothing || close(node)
                    registry === nothing || close(registry)
                end
            end
            close(publisher)
        end
    end
end
