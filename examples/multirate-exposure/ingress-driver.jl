if !isdefined(@__MODULE__, :LiveDriver)
    include("live-driver.jl")
end

module IngressDriver

using PipeWireAO
using ..LiveDriver: DRIVER_NAME, RATE, with_private_core

const PORTS = (:left, :right, :applied, :valid)
const SAMPLE_SCHEMA = "example.multirate.sensor.f32/1"
const SOURCE_TIMEOUT_NS = UInt64(25_000_000)
const DRAIN_TIMEOUT_NS = UInt64(250_000_000)
const STREAMING = PipeWireAO.LibPipeWire.PW_FILTER_STATE_STREAMING
const ACQUISITION = MetadataRequirement(SPA.META_ACQUISITION_IDENTITY; required=true)
const WARMUP_ACQUISITION = AcquisitionIdentity(AcquisitionDomain(ntuple(_ -> UInt8(1), 16)), 1, 0)

mutable struct SensorLane
    armed::Int
    expires_ns::UInt64
    warmup_received::Threads.Atomic{Bool}
end

SensorLane() = SensorLane(0, 0, Threads.Atomic{Bool}(false))

function sensor_endpoint(core, name, direction, extent, process)
    driving = direction === :output
    properties = ("node.name" => name, "media.type" => "Application")
    if driving
        # A reliable driver/sink link uses a single synchronous I/O slot.
        properties = (properties..., "node.output-mode" => "reliable", "priority.driver" => "0")
    end
    flags = driving ? FILTER_INACTIVE | FILTER_DRIVER : FILTER_INACTIVE
    filter = Filter(core, name; properties, on_process=process)
    try
        format = NdArrayFormat(NdArray.F32_LE, (extent,); layout=NdArray.ROW_MAJOR)
        params = (
            ndarray_format(format; schema=SAMPLE_SCHEMA),
            Pod(buffers_param(buffers=4, blocks=1, size=extent * sizeof(Float32))),
            Pod(header_metadata_param()),
            Pod(metadata_param(ACQUISITION)),
        )
        add_port!(filter, direction; flags=FILTER_PORT_MAP_BUFFERS,
            properties=("port.name" => "sample",), params)
        return connect!(filter; flags)
    catch
        close(filter)
        rethrow()
    end
end

sensor_name(port) = "example.multirate.sensor.$port"
receiver_name(port) = "example.multirate.ingress.$port"

function node_global(registry, name)
    matches = find_globals(registry; interface="PipeWire:Interface:Node",
        properties=("node.name" => name,))
    return isempty(matches) ? nothing : only(matches).id
end

function link_ports(registry, sensor, receiver)
    out_node, in_node = node_global(registry, sensor), node_global(registry, receiver)
    out_node === nothing && return nothing
    in_node === nothing && return nothing
    ports(node, direction) = find_globals(registry; interface="PipeWire:Interface:Port",
        properties=("node.id" => string(node), "port.direction" => direction))
    out, inp = ports(out_node, "out"), ports(in_node, "in")
    isempty(out) && return nothing
    isempty(inp) && return nothing
    return (; out_node, in_node, out_port=only(out).id, in_port=only(inp).id)
end

function link_sensor(core, topology)
    return create_object(core, "link-factory", Link; properties=(
        "link.output.node" => string(topology.out_node),
        "link.output.port" => string(topology.out_port),
        "link.input.node" => string(topology.in_node),
        "link.input.port" => string(topology.in_port),
        "object.linger" => "false",
    ))
end

function queue_sample!(filter, buffer, payload, sequence, intended_ns, acquisition)
    port = only(filter.ports)
    dequeue_buffer!(buffer, port) || return UInt64(0), UInt64(0)
    data = buffer_data(buffer)
    local prequeue_ns
    try
        count = sizeof(Float32) * length(payload)
        copyto!(buffer_memory(data, count), reinterpret(UInt8, payload))
        set_buffer_header!(buffer, BufferHeader(0, 0, Int64(intended_ns), 0, sequence))
        set_acquisition_identity!(writable_metadata_records(buffer), acquisition)
        set_chunk!(data; size=count, stride=sizeof(Float32))
        prequeue_ns = filter_nsec(filter)
    catch
        try
            set_chunk!(data; size=0, stride=sizeof(Float32))
            queue_buffer!(buffer, port)
        catch
            # Teardown releases any buffer that could not be safely returned.
        end
        rethrow()
    end
    queue_buffer!(buffer, port)
    return prequeue_ns, filter_nsec(filter)
end

function receive_sample!(filter, buffer, payload)
    port = only(filter.ports)
    dequeue_buffer!(buffer, port) || return nothing
    try
        received_ns = filter_nsec(filter)
        data = bytes(buffer_data(buffer))
        isempty(data) && return nothing
        length(data) == sizeof(Float32) * length(payload) || error("invalid ingress payload extent")
        header = buffer_header(buffer)
        acquisition = acquisition_identity(buffer)
        header === nothing && error("ingress sample lacks its header")
        acquisition === nothing && error("ingress sample lacks acquisition identity")
        copyto!(payload, reinterpret(Float32, data))
        return (; received_ns, header, acquisition)
    finally
        queue_buffer!(buffer, port)
    end
end


"""
    run_ingress_driver(events, on_tick, on_input; cycles, extent)

Replay independently timed camera and applied-command fixtures over four real
PipeWire links. Each event supplies `offset_ns`, `port`, a unique nonzero
`sequence`, a `Vector{Float32}` payload, and `acquisition` with domain bytes,
generation and sequence. The valid port has a one-element FP32 payload.
A private 2 kHz driver establishes the epoch at the first recorded wake.
Separate, triggered PipeWire source graphs publish at absolute clock offsets
on a producer loop. The producer offers every sample at its scheduled time
independently of receiver progress. A single owner loop invokes `on_tick(i, now_ns, epoch_ns)`
and `on_input(port, sequence, payload, acquisition, now_ns, epoch_ns)`.
The input payload is borrowed for the callback. Event result arrays follow
the order of the supplied events. All reported timestamps use CLOCK_MONOTONIC.
"""
function run_ingress_driver(events, on_tick, on_input; cycles::Integer, extent::Integer,
                            warmup_cycles::Integer=200, timeout_seconds::Real=30)
    cycles > 0 || throw(ArgumentError("cycles must be positive"))
    extent > 0 || throw(ArgumentError("extent must be positive"))
    warmup_cycles >= 0 || throw(ArgumentError("warmup_cycles must be nonnegative"))
    issorted(events; by=event -> event.offset_ns) || throw(ArgumentError("events must be sorted by offset"))
    lanes = ntuple(_ -> SensorLane(), length(PORTS))
    event_rows = Dict{UInt64,Int}()
    event_slots = zeros(Int, length(events))
    acquisitions = map(enumerate(events)) do (row, event)
        slot = findfirst(==(event.port), PORTS)
        slot === nothing && throw(ArgumentError("unknown sensor port $(event.port)"))
        width = event.port == :valid ? 1 : extent
        event.payload isa Vector{Float32} && length(event.payload) == width ||
            throw(ArgumentError("$(event.port) needs a Float32 vector of extent $width"))
        event.sequence isa UInt64 && !iszero(event.sequence) && !haskey(event_rows, event.sequence) ||
            throw(ArgumentError("event sequence must be unique and a nonzero UInt64"))
        0 <= event.offset_ns <= typemax(Int64) || throw(ArgumentError("invalid event offset"))
        event_rows[event.sequence] = row
        event_slots[row] = slot
        identity = event.acquisition
        return AcquisitionIdentity(AcquisitionDomain(identity.domain), identity.generation, identity.sequence)
    end
    count = length(events)
    intended_ns, issued_ns, source_wakes_ns, prequeue_ns, queue_returned_ns,
        receipt_ns = ntuple(_ -> zeros(UInt64, count), 6)
    receipt_driver_ids = zeros(UInt32, count)
    receipt_driver_cycles = zeros(UInt32, count)
    source_driver_ids = zeros(UInt32, count)
    event_outcomes = fill(:not_issued, count)
    queued_counts = zeros(Int, length(PORTS))
    receipt_counts = zeros(Int, length(PORTS))
    completed_counts = [Threads.Atomic{Int}(0) for _ in PORTS]
    last_flush = zeros(Int, length(PORTS))
    native_flushes = zeros(Int, length(PORTS))
    native_flush_errors = zeros(Int, length(PORTS))
    received = [Threads.Atomic{Bool}(false) for _ in events]
    wakes_ns, scheduled_ns = zeros(UInt64, cycles), zeros(UInt64, cycles)
    driver_cycles = zeros(UInt32, cycles)
    driver_xruns = zeros(UInt64, cycles)
    driver_ids = zeros(UInt32, length(PORTS))
    source_filters = Filter[]
    receiver_filters = Filter[]
    fast_driver_id = Ref(UInt32(0))
    epoch_ns = Threads.Atomic{UInt64}(0)
    captured = Threads.Atomic{Int}(0)
    warmup_count = Ref(0)
    drain_started_ns = Ref(UInt64(0))
    drain_finished_ns = Ref(UInt64(0))
    drain_wait = Ref(:pending)
    producer_done = Threads.Atomic{Bool}(false)
    timer_ready = Threads.Atomic{Bool}(false)
    next_event = Ref(1)
    faulted = Threads.Atomic{Bool}(false)
    fault_lock = ReentrantLock()
    failure = Ref{Any}(nothing)
    dispatch_event = Ref{EventSource}()
    return_event = Ref{EventSource}()
    issue_timer = Ref{TimerSource}()
    warmup_payload = (zeros(Float32, extent), zeros(Float32, extent),
        zeros(Float32, extent), zeros(Float32, 1))

    function guard(callback)
        return function (endpoint, state)
            faulted[] && return nothing
            try
                return callback(endpoint, state)
            catch err
                lock(fault_lock) do
                    failure[] === nothing && (failure[] = err)
                    faulted[] = true
                end
                rethrow()
            end
        end
    end

    function check_fault()
        faulted[] && lock(fault_lock) do
            throw(failure[])
        end
        return nothing
    end

    function dispatch(endpoint, _state)
        if iszero(epoch_ns[])
            if endpoint isa TimerSource
                timer_ready[] = true
            else
                update_timer!(issue_timer[]; delay=0.001)
            end
            return nothing
        end
        while next_event[] <= count
            row = next_event[]
            now_ns = time_ns()
            intended_ns[row] <= now_ns || break
            next_event[] += 1
            slot = event_slots[row]
            lane = lanes[slot]
            if lane.armed > 0 && now_ns >= lane.expires_ns
                event_outcomes[lane.armed] = :source_timeout
                lane.armed = 0
            end
            issued_ns[row] = now_ns
            if lane.armed != 0
                event_outcomes[row] = :source_busy
                continue
            end
            lane.armed = row
            lane.expires_ns = now_ns + SOURCE_TIMEOUT_NS
            try
                trigger_process!(source_filters[slot])
            catch e
                e isa PipeWireError || rethrow()
                lane.armed = 0
                event_outcomes[row] = :trigger_error
            end
        end
        for slot in eachindex(lanes)
            returned = completed_counts[slot][]
            returned > last_flush[slot] || continue
            last_flush[slot] = returned
            returned < queued_counts[slot] && iszero(lanes[slot].armed) || continue
            # Advance the native output queue after the receiver released an
            # earlier buffer. No scheduled event is reissued by this cycle.
            native_flushes[slot] += 1
            try
                trigger_process!(source_filters[slot])
            catch e
                e isa PipeWireError || rethrow()
                native_flush_errors[slot] += 1
            end
        end
        next_wake_ns = next_event[] <= count ? intended_ns[next_event[]] : typemax(UInt64)
        now_ns = time_ns()
        for lane in lanes
            lane.armed > 0 || continue
            if now_ns >= lane.expires_ns
                event_outcomes[lane.armed] = :source_timeout
                lane.armed = 0
            else
                next_wake_ns = min(next_wake_ns, lane.expires_ns)
            end
        end
        producer_done[] = next_wake_ns == typemax(UInt64)
        update_timer!(issue_timer[]; delay=producer_done[] ? nothing : next_wake_ns / 1_000_000_000,
            absolute=true)
        return nothing
    end

    function make_source(slot, loop)
        lane = lanes[slot]
        buffer = FilterBuffer()
        return guard() do filter, position
            row = lane.armed
            iszero(row) && return nothing
            lane.armed = 0
            in_thread(loop) || error("sensor source processed outside its producer loop")
            position === nothing && error("sensor source lacks native graph position")
            clock_id = position_snapshot(position).clock.id
            clock_id == driver_ids[slot] || error("sensor source ran under an unexpected driver")
            if row < 0
                queue_sample!(filter, buffer, warmup_payload[slot], UInt64(0), time_ns(), WARMUP_ACQUISITION)
                return nothing
            end
            event = events[row]
            source_wakes_ns[row] = filter_nsec(filter)
            source_driver_ids[row] = clock_id
            prequeue_ns[row], queue_returned_ns[row] = queue_sample!(
                filter, buffer, event.payload, event.sequence, intended_ns[row], acquisitions[row],
            )
            event_outcomes[row] = iszero(prequeue_ns[row]) ? :no_buffer : :queued
            event_outcomes[row] === :queued && (queued_counts[slot] += 1)
            next_event[] > count && signal!(dispatch_event[])
            return nothing
        end
    end

    function make_receiver(slot, loop)
        port = PORTS[slot]
        buffer = FilterBuffer()
        payload = similar(warmup_payload[slot])
        return guard() do filter, position
            receipt = receive_sample!(filter, buffer, payload)
            receipt === nothing && return nothing
            in_thread(loop) || error("sensor receipt processed outside its owner loop")
            position === nothing && error("sensor receiver lacks native graph position")
            clock = position_snapshot(position).clock
            clock.id == driver_ids[slot] || error("sensor receiver ran under an unexpected driver")
            sequence = receipt.header.sequence
            if iszero(sequence)
                lanes[slot].warmup_received[] = true
                return nothing
            end
            row = get(event_rows, sequence, 0)
            iszero(row) && error("unknown ingress event $sequence")
            received[row][] && error("PipeWire delivered the same ingress event twice")
            event = events[row]
            event.port === port || error("PipeWire delivered an event on the wrong port")
            isequal(payload, event.payload) || error("PipeWire changed the ingress payload")
            receipt.acquisition == acquisitions[row] || error("PipeWire changed ingress acquisition identity")
            receipt.header.pts == intended_ns[row] || error("PipeWire changed the ingress presentation timestamp")
            receipt_ns[row] = receipt.received_ns
            receipt_driver_ids[row] = clock.id
            receipt_driver_cycles[row] = clock.cycle
            received[row][] = true
            receipt_counts[slot] += 1
            signal!(return_event[])
            id = receipt.acquisition
            wire_identity = (; domain=id.domain.bytes, id.generation, id.sequence)
            on_input(port, sequence, payload, wire_identity, receipt.received_ns, epoch_ns[])
            return nothing
        end
    end

    function relay_returns(_, _state)
        # Run after the native input process callback has returned to PipeWire.
        # Buffer return advances transport, independently of future offers.
        for slot in eachindex(lanes)
            completed_counts[slot][] = receipt_counts[slot]
        end
        signal!(dispatch_event[])
        return nothing
    end

    function fast_callback(loop)
        return guard() do filter, position
            now_ns = filter_nsec(filter)
            warmup_count[] += 1
            i = warmup_count[] - warmup_cycles
            1 <= i <= cycles || return nothing
            in_thread(loop) || error("fast tick processed outside its owner loop")
            position === nothing && error("fast callback lacks native graph position")
            clock = position_snapshot(position).clock
            clock.id == fast_driver_id[] || error("fast tick ran under an unexpected driver")
            clock.rate.num == 1 && clock.rate.denom == RATE && clock.duration == 1 ||
                error("fast callback did not negotiate a one-frame 2 kHz clock")
            if i == 1
                for (row, event) in enumerate(events)
                    intended_ns[row] = Base.Checked.checked_add(now_ns, UInt64(event.offset_ns))
                end
                epoch_ns[] = now_ns
                signal!(dispatch_event[])
            end
            wakes_ns[i], scheduled_ns[i], driver_cycles[i], driver_xruns[i] =
                now_ns, clock.nsec, clock.cycle, clock.xrun
            on_tick(i, now_ns, epoch_ns[])
            captured[] = i
            return nothing
        end
    end

    with_private_core() do remote
        owner_loop = producer_loop = nothing
        owner_resources = Any[]
        producer_resources = Any[]
        try
            Base.disable_sigint() do
                owner_loop = ThreadLoop("multirate ingress owner")
                producer_loop = ThreadLoop("multirate synthetic sensors")
            end
            owner_core, registry = with_thread_loop_lock(owner_loop) do _
                context = Context(owner_loop)
                push!(owner_resources, context)
                core = CoreConnection(context; properties=("remote.name" => remote,))
                push!(owner_resources, core)
                registry = Registry(core)
                push!(owner_resources, registry)
                for (slot, port) in enumerate(PORTS)
                    filter = sensor_endpoint(core, receiver_name(port), :input,
                        length(warmup_payload[slot]), make_receiver(slot, owner_loop))
                    push!(owner_resources, filter)
                    push!(receiver_filters, filter)
                end
                return core, registry
            end
            fast = with_thread_loop_lock(owner_loop) do _
                filter = Filter(owner_core, "example.multirate.ingress.fast";
                    properties=("node.name" => "example.multirate.ingress.fast", "media.type" => "Application",
                        "node.always-process" => "true", "node.want-driver" => "true"),
                    on_process=fast_callback(owner_loop))
                push!(owner_resources, filter)
                connect!(filter; flags=FILTER_INACTIVE)
            end
            with_thread_loop_lock(owner_loop) do _
                return_event[] = EventSource(owner_loop, guard(relay_returns))
                push!(owner_resources, return_event[])
            end
            with_thread_loop_lock(producer_loop) do _
                context = Context(producer_loop)
                push!(producer_resources, context)
                core = CoreConnection(context; properties=("remote.name" => remote,))
                push!(producer_resources, core)
                for (slot, port) in enumerate(PORTS)
                    filter = sensor_endpoint(core, sensor_name(port), :output,
                        length(warmup_payload[slot]), make_source(slot, producer_loop))
                    push!(producer_resources, filter)
                    push!(source_filters, filter)
                end
                issue_timer[] = TimerSource(producer_loop, guard(dispatch))
                push!(producer_resources, issue_timer[])
                dispatch_event[] = EventSource(producer_loop, guard(dispatch))
                push!(producer_resources, dispatch_event[])
            end
            Base.disable_sigint() do
                start!(owner_loop)
                start!(producer_loop)
            end
            status = timedwait(10; pollint=0.005) do
                with_thread_loop_lock(owner_loop) do _
                    node_global(registry, DRIVER_NAME) !== nothing && all(PORTS) do port
                        link_ports(registry, sensor_name(port), receiver_name(port)) !== nothing
                    end
                end
            end
            status == :ok || error("private ingress ports did not appear")
            with_thread_loop_lock(owner_loop) do _
                fast_driver_id[] = node_global(registry, DRIVER_NAME)
                for (slot, port) in enumerate(PORTS)
                    topology = link_ports(registry, sensor_name(port), receiver_name(port))
                    driver_ids[slot] = topology.out_node
                    push!(owner_resources, link_sensor(owner_core, topology))
                    set_active!(receiver_filters[slot])
                end
            end
            with_thread_loop_lock(producer_loop) do _
                foreach(set_active!, source_filters)
            end
            status = timedwait(10; pollint=0.005) do
                check_fault()
                senders_running = with_thread_loop_lock(producer_loop) do _
                    all(filter -> filter_state(filter) == STREAMING && is_driving(filter), source_filters)
                end
                senders_running || return false
                return with_thread_loop_lock(owner_loop) do _
                    all(filter -> filter_state(filter) == STREAMING, receiver_filters)
                end
            end
            status == :ok || error("private ingress links did not become active")
            status = timedwait(5; pollint=0.02) do
                check_fault()
                all(lane -> lane.warmup_received[], lanes) && return true
                # Warmup is outside the recorded schedule and uses a reserved sequence.
                with_thread_loop_lock(producer_loop) do _
                    for (slot, lane) in enumerate(lanes)
                        lane.warmup_received[] && continue
                        lane.armed = -1
                        trigger_process!(source_filters[slot])
                    end
                end
                return false
            end
            status == :ok || error("private ingress links did not deliver their warmup samples")
            signal!(dispatch_event[])
            status = timedwait(5; pollint=0.005) do
                check_fault()
                timer_ready[]
            end
            status == :ok || error("native sensor timer did not warm up")
            with_thread_loop_lock(owner_loop) do _
                set_active!(fast)
            end
            status = timedwait(timeout_seconds; pollint=0.005) do
                check_fault()
                captured[] == cycles
            end
            status == :ok || error("fast driver stopped after $(captured[]) captured callbacks")
            drain_started_ns[] = time_ns()
            drain_wait[] = timedwait(DRAIN_TIMEOUT_NS / 1_000_000_000; pollint=0.005) do
                check_fault()
                with_thread_loop_lock(producer_loop) do _
                    producer_done[] && all(eachindex(events)) do row
                        event_outcomes[row] !== :queued || received[row][]
                    end
                end
            end
            drain_finished_ns[] = time_ns()
            check_fault()
        finally
            Base.disable_sigint() do
                owner_loop === nothing || stop!(owner_loop)
                producer_loop === nothing || stop!(producer_loop)
                if owner_loop !== nothing
                    with_thread_loop_lock(owner_loop) do _
                        foreach(close, Iterators.reverse(owner_resources))
                    end
                    close(owner_loop)
                end
                if producer_loop !== nothing
                    with_thread_loop_lock(producer_loop) do _
                        foreach(close, Iterators.reverse(producer_resources))
                    end
                    close(producer_loop)
                end
            end
        end
    end
    for row in eachindex(events)
        if received[row][]
            event_outcomes[row] = :delivered
        elseif event_outcomes[row] === :queued
            event_outcomes[row] = :unreceived
        elseif event_outcomes[row] === :not_issued && !iszero(issued_ns[row])
            event_outcomes[row] = :source_timeout
        end
    end
    offered = Base.count(!iszero, issued_ns)
    queued = Base.count(!iszero, queue_returned_ns)
    delivered = Base.count(!iszero, receipt_ns)
    drain = (; wait_status=drain_wait[], started_ns=drain_started_ns[], finished_ns=drain_finished_ns[],
        deadline_ns=drain_started_ns[]+DRAIN_TIMEOUT_NS, producer_settled=producer_done[],
        planned=count, offered, queued, delivered, unoffered=count-offered,
        outstanding=queued-delivered, native_flushes=sum(native_flushes),
        native_flush_errors=sum(native_flush_errors))
    return (; epoch_ns=epoch_ns[], wakes_ns, scheduled_ns, driver_cycles, driver_xruns, drain,
        fast_driver_id=fast_driver_id[], driver_ids=NamedTuple{PORTS}(Tuple(driver_ids)),
        intended_ns, issued_ns, source_wakes_ns, source_driver_ids, prequeue_ns, queue_returned_ns,
        receipt_ns, receipt_driver_ids, receipt_driver_cycles, event_outcomes)
end

end

using .IngressDriver: run_ingress_driver
