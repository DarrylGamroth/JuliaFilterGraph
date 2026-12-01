# Compare the same calibrated controller serviced on ticks or on ticks and input arrivals.
include("run-live.jl")
include("ingress-driver.jl")

function wire_events(plan, schedule, phase_ns)
    return map(enumerate(schedule)) do (index, event)
        e = plan[event.exposure]
        port = event.port == :old_right ? :right : event.port
        id = if event.port == :old_right
            plan[e.ordinal - 1].right_id
        elseif port == :right
            e.right_id
        elseif port == :applied
            e.mirror
        else
            e.left_id
        end
        payload = port == :left ? e.left : port == :right ? e.right : port == :applied ? e.applied : Float32[1]
        (; offset_ns=phase_ns + event.offset, port, sequence=UInt64(index), payload,
           acquisition=(; id.domain, id.generation, id.sequence))
    end
end

struct ServiceCall
    source::Symbol
    id::Int
    start_ns::UInt64
    final_poll_ns::UInt64
    end_ns::UInt64
end

function ingress_workload(bank, samples, count, policy, mode, phase_ns)
    plan = exposures(samples, count)
    schedule = arrivals(plan)
    # A repeated physical sample is a separate transmission on the same source.
    seen_right = Set{Int}()
    for event in schedule
        event.port == :right || continue
        event.exposure in seen_right && (event.offset += 100_000)
        push!(seen_right, event.exposure)
    end
    sort!(schedule; by=event -> event.offset)
    events = wire_events(plan, schedule, phase_ns)
    owner = prepare_scheduled_inputs(coefficient_graph(bank); buffer_depth=4, deadline_policy=policy)
    output = (command=zeros(Float32, length(bank)),)
    stage = zeros(Float32, length(bank), count)
    registered_ns = zeros(UInt64, count)
    source = fill(:none, count)
    source_id = zeros(Int, count)
    calls = ServiceCall[]
    sizehint!(calls, length(events) + cycle_count(count))
    accepted_ns = zeros(UInt64, length(events))
    status = fill(:unobserved, length(events))
    valid = Bool[true]
    restart = count ÷ 2 + 1
    next_booking = Ref(1)

    function book(now, origin)
        while next_booking[] <= count
            e = plan[next_booking[]]
            close = origin + e.close_offset
            (close > now + 2 * EXPOSURE_NS || (e.ordinal == restart && now < close - FAST_NS)) && break
            expected = (left=e.left_id, right=e.right_id, applied=e.mirror, valid=e.left_id)
            attempted = time_ns()
            result = schedule!(owner, e.logical, expected, close, origin + readout_end(e), attempted)
            result == :full && break
            result in (:scheduled, :expired) || error("unexpected registration result $result")
            registered_ns[e.ordinal] = attempted
            e.registration = result
            next_booking[] += 1
        end
        return nothing
    end

    function service(trigger, trigger_id, now, origin)
        # Retain the two service pauses from the driver-only experiment on both callback paths.
        first = count ÷ 4
        origin + plan[first].close_offset <= now < origin + plan[first + 1].close_offset + 2 * FAST_NS && return
        blackout = origin + plan[end - 1].close_offset
        blackout <= now < blackout + MAX_AGE_NS + FAST_NS && return
        function observe(decision)
            i = ordinal(decision.identity, restart)
            e = plan[i]
            e.outcome == :pending || error("repeated decision for exposure $i")
            e.outcome = decision.outcome
            e.decision_ns = decision.decision_ns
            m = decision.missing_ports
            e.missing = UInt8(m.left) | (UInt8(m.right) << 1) | (UInt8(m.applied) << 2) | (UInt8(m.valid) << 3)
            source[i] = trigger
            source_id[i] = trigger_id
        end
        function can_apply(decision, now_ns)
            return now_ns - decision.close_ns <= MAX_AGE_NS &&
                all(x -> isfinite(x) && abs(x) <= 0.2f0, output.command)
        end
        function publish!(output, metadata, decision, now_ns)
            i = ordinal(decision.identity, restart)
            sample_acquisition_identity(metadata.command) == plan[i].logical || error("wrong command identity")
            plan[i].staged_ns = now_ns
            copyto!(view(stage, :, i), output.command)
            return true
        end
        # service_scheduled_inputs! takes an extra clock reading for an available final output.
        previous, last = Ref(UInt64(0)), Ref(UInt64(0))
        function clock_ns()
            previous[] = last[]
            return last[] = time_ns()
        end
        start = time_ns()
        result = service_scheduled_inputs!(output, owner, clock_ns, publish!; can_apply, on_decision=observe)
        final_poll = result in (:inhibited, :published) ? previous[] : last[]
        push!(calls, ServiceCall(trigger, trigger_id, start, final_poll, time_ns()))
        return nothing
    end

    function on_tick(cycle, now, epoch)
        origin = epoch + phase_ns
        book(now, origin)
        service(:tick, cycle, now, origin)
    end
    function on_input(port, sequence, payload, physical, now, epoch)
        # The transport checked this buffer's source, payload, and physical identity.
        iszero(accepted_ns[sequence]) || error("repeated wire event $sequence")
        # The shutter schedule associates each source publication with a logical exposure.
        # The physical acquisition identity and numerical input come from the received buffer.
        logical = plan[schedule[sequence].exposure].logical
        id = SampleAcquisitionIdentity(physical.domain, physical.generation, physical.sequence)
        meta = SampleMetadata(sequence; acquisition_identity=id)
        if port == :valid
            valid[1] = only(payload) == 1f0
        end
        observed = time_ns()
        observed >= now || error("inconsistent ingress clocks")
        accepted_ns[sequence] = observed
        status[sequence] = accept!(owner, port, logical, port == :valid ? valid : payload, meta, observed)
        if mode == :arrival && status[sequence] == :accepted
            service(:arrival, sequence, observed, epoch + phase_ns)
        end
        return nothing
    end
    return (; on_tick, on_input, plan, schedule, events, stage, registered_ns, source, source_id, accepted_ns, status, calls)
end

function save_ingress(directory, trial, native, phase_ns)
    mkpath(directory)
    origin = native.epoch_ns + phase_ns
    write_rows(joinpath(directory, "ticks.tsv"), (:cycle, :scheduled_ns, :wake_ns, :driver_cycle),
        ((i, native.scheduled_ns[i], native.wakes_ns[i], native.driver_cycles[i]) for i in eachindex(native.wakes_ns)))
    write_rows(joinpath(directory, "events.tsv"),
        (:id, :ordinal, :port, :scenario_port, :planned_ns, :issued_ns, :prequeue_ns, :queue_returned_ns,
         :received_ns, :accepted_ns, :status, :wire, :driver_id),
        ((i, a.exposure, trial.events[i].port, a.port, native.intended_ns[i], native.issued_ns[i],
          native.prequeue_ns[i], native.queue_returned_ns[i], native.receipt_ns[i], trial.accepted_ns[i],
          trial.status[i], native.event_outcomes[i], native.receipt_driver_ids[i])
         for (i, a) in enumerate(trial.schedule)))
    write_rows(joinpath(directory, "exposures.tsv"),
        (:ordinal, :generation, :sequence, :scenario, :close_ns, :deadline_ns, :registration, :registered_ns,
         :outcome, :decision_ns, :source, :source_id, :missing, :stage_ns, :command),
        ((i, e.logical.generation, e.logical.sequence, e.scenario, origin + e.close_offset, origin + readout_end(e),
          e.registration, trial.registered_ns[i], e.outcome, e.decision_ns, trial.source[i], trial.source_id[i], Int(e.missing),
          e.staged_ns, iszero(e.staged_ns) ? "" : join(view(trial.stage, :, i), ','))
         for (i, e) in enumerate(trial.plan)))
    write_rows(joinpath(directory, "service.tsv"), (:source, :source_id, :start_ns, :final_poll_ns, :end_ns),
        ((c.source, c.id, c.start_ns, c.final_poll_ns, c.end_ns) for c in trial.calls))
    write_rows(joinpath(directory, "topology.tsv"), (:port, :driver_id), pairs(native.driver_ids))
    write_rows(joinpath(directory, "sources.tsv"), (:id, :source_wake_ns, :source_driver_id, :receipt_driver_cycle),
        ((i, native.source_wakes_ns[i], native.source_driver_ids[i], native.receipt_driver_cycles[i])
         for i in eachindex(trial.events)))
    write_rows(joinpath(directory, "drain.tsv"), keys(native.drain), (values(native.drain),))
    write_rows(joinpath(directory, "driver.tsv"), (:fast_driver_id, :epoch_ns), ((native.fast_driver_id, native.epoch_ns),))
end

function run_ingress_trial(directory, bank, samples, count, policy, mode, phase_ns)
    ispath(directory) && error("choose a new trace directory")
    mode in (:tick, :arrival) || error("choose tick or arrival")
    policy in (:hold_last, :predict_only) || error("choose hold_last or predict_only")
    count >= 32 && phase_ns < FAST_NS || error("invalid count or shutter phase")
    trial = ingress_workload(bank, samples, count, policy, mode, phase_ns)
    native = run_ingress_driver(trial.events, trial.on_tick, trial.on_input; cycles=cycle_count(count), extent=length(bank))
    save_ingress(directory, trial, native, phase_ns)
    return nothing
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    Base.exit_on_sigint(false)
    length(ARGS) in (3, 7) || error("usage: run-ingress.jl OUTDIR tick|arrival hold_last|predict_only [BANK.tsv SAMPLES.tsv EXPOSURES PHASE_NS]")
    bank, samples = fixture_inputs(length(ARGS) == 7 ? ARGS[4:5] : String[])
    count, phase = length(ARGS) == 7 ? (parse(Int, ARGS[6]), parse(UInt64, ARGS[7])) : (1024, UInt64(0))
    mktempdir() do tmp
        run_ingress_trial(joinpath(tmp, "warmup"), bank, samples, 32, Symbol(ARGS[3]), Symbol(ARGS[2]), phase)
    end
    run_ingress_trial(ARGS[1], bank, samples, count, Symbol(ARGS[3]), Symbol(ARGS[2]), phase)
end
