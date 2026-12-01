module LiveDriver

using PipeWireAO

const DRIVER_NAME = "example.multirate.driver"
const RATE = 2_000
const COMMAND_SCHEMA = "example.multirate.command.f32/1"
const COMMAND_CUTOFF = MetadataRequirement(0x900, sizeof(UInt64); required=true)

function with_private_core(f)
    artifact = PipeWireAO.LibPipeWire.PipeWireAO_jll.artifact_dir
    libraries = joinpath(artifact, "lib")
    executable = joinpath(artifact, "bin", "pipewire-ao")
    mktempdir("/tmp"; prefix="filtergraph-multirate-") do directory
        remote = "multirate"
        write(joinpath(directory, "core.conf"), """
        context.properties = {
            core.daemon = true
            core.name = $remote
            support.dbus = false
            library.use-fallback = false
            default.clock.rate = $RATE
            default.clock.allowed-rates = [ $RATE ]
            default.clock.quantum = 1
            default.clock.min-quantum = 1
            default.clock.max-quantum = 1
            default.clock.quantum-floor = 1
        }
        context.spa-libs = { support.* = support/libspa-support }
        context.modules = [
            { name = libpipewire-module-scheduler-v1 }
            { name = libpipewire-module-protocol-native }
            { name = libpipewire-module-spa-node-factory }
            { name = libpipewire-module-client-node }
            { name = libpipewire-module-link-factory }
            { name = libpipewire-module-metadata }
            { name = libpipewire-module-access }
        ]
        context.objects = [
            {
                factory = spa-node-factory
                args = {
                    factory.name = support.node.driver
                    node.name = $DRIVER_NAME
                    node.group = example.multirate
                    node.sync-group = sync.example.multirate
                    priority.driver = 200000
                }
            }
        ]
        """)
        write(joinpath(directory, "client.conf"), """
        context.properties = { support.dbus = false }
        context.spa-libs = { support.* = support/libspa-support }
        context.modules = [
            { name = libpipewire-module-protocol-native }
            { name = libpipewire-module-client-node }
            { name = libpipewire-module-metadata }
        ]
        """)
        environment = (
            "PIPEWIREAO_RUNTIME_DIR" => directory,
            "PIPEWIREAO_REMOTE" => nothing,
            "PIPEWIREAO_CORE" => nothing,
            "PIPEWIREAO_CONFIG_PREFIX" => directory,
            "PIPEWIREAO_CONFIG_NAME" => nothing,
            "PIPEWIREAO_PROPS" => nothing,
            "PIPEWIREAO_QUANTUM" => nothing,
            "PIPEWIREAO_LATENCY" => nothing,
            "PIPEWIREAO_RATE" => nothing,
            "PIPEWIREAO_SPA_SUPPORT_LIB" => nothing,
            "PIPEWIREAO_MODULE_DIR" => joinpath(libraries, "pipewire-ao-0.3"),
            "PIPEWIREAO_SPA_PLUGIN_DIR" => joinpath(libraries, "spa-ao-0.2"),
        )
        open(joinpath(directory, "core.log"), "w+") do log
            daemon = nothing
            try
                Base.disable_sigint() do
                    daemon = run(pipeline(addenv(`$executable -c core.conf`, environment...);
                        stdout=log, stderr=log); wait=false)
                end
                timedwait(10; pollint=0.01) do
                    ispath(joinpath(directory, remote)) || Base.process_exited(daemon)
                end == :ok && !Base.process_exited(daemon) || error("private PipeWire daemon failed to start")
                return withenv(() -> f(joinpath(directory, remote)), environment...)
            catch
                seekstart(log)
                print(stderr, read(log, String))
                rethrow()
            finally
                Base.disable_sigint() do
                    if daemon !== nothing
                        Base.process_exited(daemon) || kill(daemon)
                        wait(daemon)
                    end
                end
            end
        end
    end
end

function endpoint_ports(loop, registry, source, sink)
    ports(node, direction) = find_globals(registry; interface="PipeWire:Interface:Port",
        properties=("node.id" => string(node_id(node)), "port.direction" => direction))
    timedwait(10; pollint=0.01) do
        with_thread_loop_lock(loop) do _
            !isempty(ports(source, "out")) && !isempty(ports(sink, "in"))
        end
    end == :ok || error("PipeWire command ports did not appear")
    return with_thread_loop_lock(loop) do _
        return only(ports(source, "out")).id, only(ports(sink, "in")).id
    end
end

function with_endpoints(f, remote, extent, send, receive)
    loop = context = core = registry = source = sink = link = nothing
    try
        Base.disable_sigint() do
            loop = ThreadLoop("multirate exposure")
        end
        with_thread_loop_lock(loop) do _
            context = Context(loop)
            core = CoreConnection(context; properties=["remote.name" => remote])
            registry = Registry(core)
        end
        Base.disable_sigint(() -> start!(loop))
        format = NdArrayFormat(NdArray.F32_LE, (extent,);
            layout=NdArray.ROW_MAJOR, rate=SPA.Fraction(RATE, 1))
        buffer_params = (
            Pod(buffers_param(buffers=4, blocks=1, size=extent * sizeof(Float32),
                metadata_types=Int32(1 << SPA.META_HEADER))),
            Pod(header_metadata_param()),
            Pod(metadata_param(COMMAND_CUTOFF)),
        )
        port_params = (ndarray_format(format; schema=COMMAND_SCHEMA), buffer_params...)
        function endpoint(direction, name, process)
            node_name = "example.multirate.$name"
            filter = Filter(core, node_name;
                properties=("node.name" => node_name, "media.type" => "Application",
                    "node.want-driver" => "true", "node.always-process" => "true",
                    "node.latency" => "1/$RATE", "node.rate" => "1/$RATE"),
                on_process=process)
            try
                add_port!(filter, direction; flags=FILTER_PORT_MAP_BUFFERS,
                    properties=("port.name" => "command",), params=port_params)
                return connect!(filter; flags=FILTER_INACTIVE)
            catch
                close(filter)
                rethrow()
            end
        end
        with_thread_loop_lock(loop) do _
            source = endpoint(:output, "controller", send)
            sink = endpoint(:input, "actuator", receive)
        end
        output_port, input_port = endpoint_ports(loop, registry, source, sink)
        with_thread_loop_lock(loop) do _
            link = create_object(core, "link-factory", Link; properties=(
                "link.output.node" => string(node_id(source)),
                "link.output.port" => string(output_port),
                "link.input.node" => string(node_id(sink)),
                "link.input.port" => string(input_port),
                "object.linger" => "false",
            ))
            set_active!(sink)
            set_active!(source)
        end
        drivers = find_globals(registry; interface="PipeWire:Interface:Node",
            properties=("node.name" => DRIVER_NAME,))
        return f(loop, source, sink, only(drivers).id)
    finally
        Base.disable_sigint() do
            if loop !== nothing
                stop!(loop)
                with_thread_loop_lock(loop) do _
                    for resource in (link, sink, source, registry, core, context)
                        resource === nothing || close(resource)
                    end
                end
                close(loop)
            end
        end
    end
end

function send_command!(port, buffer, command, identity, presentation_ns, valid_until_ns)
    if !dequeue_buffer!(buffer, port)
        return filter_nsec(port.filter), UInt64(0), :no_buffer
    end
    data = buffer_data(buffer)
    local handoff_ns, expired
    try
        count = sizeof(Float32) * length(command)
        memory = buffer_memory(data, count)
        copyto!(memory, reinterpret(UInt8, command))
        set_buffer_header!(buffer, BufferHeader(0, 0, Int64(presentation_ns), 0, identity))
        # The private link's cutoff record is one little-endian UInt64.
        cutoff_bytes = ntuple(i -> UInt8((valid_until_ns >> (8 * (i - 1))) & 0xff), 8)
        set_metadata_bytes!(writable_metadata_records(buffer), COMMAND_CUTOFF.type, cutoff_bytes)
        set_chunk!(data; size=count, stride=sizeof(Float32))
        handoff_ns = filter_nsec(port.filter)
        expired = handoff_ns >= valid_until_ns
        expired && set_chunk!(data; size=0, stride=sizeof(Float32))
    catch
        try
            set_chunk!(data; size=0, stride=sizeof(Float32))
            queue_buffer!(buffer, port)
        catch
            # Preserve the preparation error. Teardown releases the pool
            # if its buffer could not be returned safely.
        end
        rethrow()
    end
    queue_buffer!(buffer, port)
    return handoff_ns, filter_nsec(port.filter), expired ? :expired : :published
end

function record_command!(port, buffer, receipt_ids, receipt_ns, receipt_deadlines_ns, receipt_commands, index)
    dequeue_buffer!(buffer, port) || return false
    try
        received_ns = filter_nsec(port.filter)
        data = buffer_data(buffer)
        payload = bytes(data)
        isempty(payload) && return false
        size(receipt_commands, 1) * sizeof(Float32) == length(payload) ||
            error("invalid PipeWire command payload size")
        index <= length(receipt_ids) || error("more PipeWire receipts than requested cycles")
        header = buffer_header(buffer)
        header === nothing && error("missing PipeWire command identity")
        copyto!(view(receipt_commands, :, index), reinterpret(Float32, payload))
        header.sequence == 0 && return false  # a transport warmup frame
        cutoff = metadata_record(buffer, COMMAND_CUTOFF.type)
        cutoff === nothing && error("missing PipeWire command cutoff")
        cutoff_bytes = metadata_bytes(cutoff)
        length(cutoff_bytes) == sizeof(UInt64) || error("invalid PipeWire command cutoff size")
        receipt_ids[index] = header.sequence
        receipt_ns[index] = received_ns
        receipt_deadlines_ns[index] = sum(UInt64(byte) << (8 * (i - 1)) for (i, byte) in enumerate(cutoff_bytes))
        return true
    finally
        queue_buffer!(buffer, port)
    end
end

"""
    run_live_driver(on_cycle, cycles; extent, warmup_cycles=200, timeout_seconds=30,
                    drain_timeout_seconds=0.25)

Call `on_cycle(cycle, wake_ns, command)` once for each captured PipeWire process
callback driven by a private core's native 2 kHz timer. `command` is a reusable
FP32 vector. Return `nothing` or fill it and return `(; identity, valid_until_ns)`
with a strictly increasing nonzero UInt64 identity and an exclusive absolute
CLOCK_MONOTONIC deadline in UInt64 nanoseconds. A separate linked
PipeWire input port records command identity, payload and receipt time and
accepts only fresh commands newer than all previously received commands.
Warmup cycles exercise only the transport. Publication and suppression arrays
are indexed by controller callback. Receipt and application arrays are indexed
by receipt. `published_ns` samples the exclusive cutoff check just before
queueing. `published_returned_ns` records when the queue call returned.
A zero ID denotes the absence of an event in an array position. The receiver
continues until all queued frames arrive or its bounded drain window ends.
The drain window extends through the latest queued cutoff, with at least
5 ms for in-flight frames and a ceiling of `drain_timeout_seconds`.
"""
function run_live_driver(on_cycle, cycles::Integer; extent::Integer,
                         warmup_cycles::Integer=200, timeout_seconds::Real=30,
                         drain_timeout_seconds::Real=0.25)
    cycles > 0 || throw(ArgumentError("cycles must be positive"))
    extent > 0 || throw(ArgumentError("extent must be positive"))
    warmup_cycles >= 0 || throw(ArgumentError("warmup_cycles must be nonnegative"))
    isfinite(drain_timeout_seconds) && drain_timeout_seconds > 0 ||
        throw(ArgumentError("drain_timeout_seconds must be positive and finite"))
    max_drain_ns = round(UInt64, drain_timeout_seconds * 1_000_000_000)
    wakes_ns = zeros(UInt64, cycles)
    scheduled_ns = zeros(UInt64, cycles)
    driver_cycles = zeros(UInt32, cycles)
    driver_xruns = zeros(UInt64, cycles)
    driver_ids = zeros(UInt32, cycles)
    published_ids = zeros(UInt64, cycles)
    published_ns = zeros(UInt64, cycles)
    published_returned_ns = zeros(UInt64, cycles)
    latest_cutoff_ns = Ref(UInt64(0))
    suppressed_ids = zeros(UInt64, cycles)
    suppressed_ns = zeros(UInt64, cycles)
    suppression_reasons = fill(:none, cycles)
    receipt_ids = zeros(UInt64, cycles)
    receipt_ns = zeros(UInt64, cycles)
    receipt_deadlines_ns = zeros(UInt64, cycles)
    receipt_checked_ns = zeros(UInt64, cycles)
    receipt_outcomes = fill(:none, cycles)
    applied_ids = zeros(UInt64, cycles)
    applied_ns = zeros(UInt64, cycles)
    last_seen = Ref(UInt64(0))
    active_receipt = Ref(0)
    receipt_commands = zeros(Float32, extent, cycles)
    command = zeros(Float32, extent)
    output_buffer, input_buffer = FilterBuffer(), FilterBuffer()
    waking = Threads.Atomic{Int}(0)
    received = Threads.Atomic{Int}(0)
    faulted = Ref(false)  # Both callbacks run on the same ThreadLoop.

    function guarded(callback)
        return function (filter, position)
            faulted[] && return nothing
            try
                return callback(filter, position)
            catch
                faulted[] = true
                rethrow()
            end
        end
    end

    function send(filter, position)
        wake_ns = filter_nsec(filter)
        tick = waking[] + 1
        cycle = tick - warmup_cycles
        cycle > cycles && return nothing
        position === nothing && error("PipeWire process callback lacks a driver clock")
        clock = position_snapshot(position).clock
        clock.rate.num == 1 && clock.rate.denom == RATE && clock.duration == 1 ||
            error("PipeWire did not negotiate a one-frame 2 kHz graph clock ($(clock.rate), quantum $(clock.duration))")
        if cycle <= 0
            send_command!(only(filter.ports), output_buffer, command, UInt64(0), wake_ns, typemax(UInt64))
        else
            wakes_ns[cycle] = wake_ns
            scheduled_ns[cycle] = clock.nsec
            driver_cycles[cycle] = clock.cycle
            driver_xruns[cycle] = clock.xrun
            driver_ids[cycle] = clock.id
            candidate = on_cycle(cycle, wake_ns, command)
            if candidate !== nothing
                identity = UInt64(candidate.identity)
                identity != 0 || throw(ArgumentError("command identity must be nonzero"))
                valid_until_ns = UInt64(candidate.valid_until_ns)
                handoff_ns, returned_ns, status = send_command!(
                    only(filter.ports), output_buffer, command, identity, wake_ns, valid_until_ns,
                )
                if status == :published
                    published_ids[cycle] = identity
                    published_ns[cycle] = handoff_ns
                    published_returned_ns[cycle] = returned_ns
                    latest_cutoff_ns[] = max(latest_cutoff_ns[], valid_until_ns)
                else
                    suppressed_ids[cycle] = identity
                    suppressed_ns[cycle] = handoff_ns
                    suppression_reasons[cycle] = status
                end
            end
        end
        waking[] = tick
        return nothing
    end

    function receive(filter, _position)
        index = received[] + 1
        record_command!(
            only(filter.ports), input_buffer, receipt_ids, receipt_ns, receipt_deadlines_ns,
            receipt_commands, index,
        ) || return nothing
        identity = receipt_ids[index]
        now_ns = filter_nsec(filter)
        receipt_checked_ns[index] = now_ns
        if identity == last_seen[]
            receipt_outcomes[index] = :duplicate
        elseif identity < last_seen[]
            receipt_outcomes[index] = :out_of_order
        else
            last_seen[] = identity
            if now_ns >= receipt_deadlines_ns[index]
                receipt_outcomes[index] = :expired
            else
                active_receipt[] = index
                receipt_outcomes[index] = :applied
                applied_ids[index] = identity
                applied_ns[index] = now_ns
            end
        end
        received[] = index
        return nothing
    end

    driver_id, expected_receipts, drain_deadline_ns = with_private_core() do remote
        with_endpoints(remote, extent, guarded(send), guarded(receive)) do loop, source, sink, driver_id
            function check_endpoints()
                with_thread_loop_lock(loop) do _
                    filter_state(source)
                    filter_state(sink)
                end
            end
            status = timedwait(timeout_seconds; pollint=0.01) do
                check_endpoints()
                waking[] == warmup_cycles + cycles
            end
            status == :ok || error("PipeWire process deadline expired after $(waking[]) callbacks")
            expected_receipts = count(!iszero, published_ids)
            drain_start_ns = time_ns()
            drain_ns = clamp(
                max(drain_start_ns, latest_cutoff_ns[]) - drain_start_ns,
                min(UInt64(5_000_000), max_drain_ns), max_drain_ns,
            )
            drain_deadline_ns = Base.Checked.checked_add(drain_start_ns, drain_ns)
            if received[] < expected_receipts
                timedwait(drain_ns / 1_000_000_000; pollint=0.001) do
                    check_endpoints()
                    received[] >= expected_receipts || time_ns() >= drain_deadline_ns
                end
            end
            check_endpoints()
            return driver_id, expected_receipts, drain_deadline_ns
        end
    end
    all(==(driver_id), driver_ids) || error("the private timer did not drive every measured callback")
    received_receipts = received[]
    outstanding = max(0, expected_receipts - received_receipts)
    drain = (; expected_receipts, received_receipts, outstanding, timed_out=outstanding > 0,
        deadline_ns=drain_deadline_ns)
    receipts = 1:received_receipts
    return (; wakes_ns, scheduled_ns, driver_cycles, driver_xruns, driver_id, drain,
        published_ids, published_ns, published_returned_ns, suppressed_ids, suppressed_ns,
        suppression_reasons,
        receipt_ids=receipt_ids[receipts], receipt_ns=receipt_ns[receipts],
        receipt_deadlines_ns=receipt_deadlines_ns[receipts], receipt_checked_ns=receipt_checked_ns[receipts], receipt_outcomes=receipt_outcomes[receipts],
        applied_ids=applied_ids[receipts], applied_ns=applied_ns[receipts],
        active_receipt=active_receipt[], receipt_commands=receipt_commands[:, receipts])
end

end

using .LiveDriver: run_live_driver
