# Exercise a scheduled modal graph from a native PipeWire clock on an isolated core.
include("live-driver.jl")

using FilterGraphAlgorithms, FilterGraphs, FilterGraphPipeWire
using FilterGraphs: prepare_scheduled_inputs, schedule!, accept!
using FilterGraphPipeWire: service_scheduled_inputs!

const EXPOSURE_NS = UInt64(2_000_000)
const READOUT_NS = UInt64(750_000)
const MAX_AGE_NS = UInt64(100_000_000)
const FAST_NS = UInt64(500_000)

function coefficient_graph(bank)
    modes = length(bank)
    coefficients = join((row[column] for column in 1:11 for row in bank), ' ')
    config = """
        filter.graph = {
            nodes = [
                { type = ndarray name = sensors label = vector-linear-combination-f32
                  config = { extent = $modes left_scale = 1 right_scale = 1 schema = "$CONTROLLER_RESIDUAL_ERROR_V1" } }
                { type = ndarray name = law label = modal-lqg-f32
                config = { mode_count = $modes initial_coefficients = [ $coefficients ] } } ]
            links = [ { output = "sensors:output" input = "law:residual" } ]
            inputs = [ "sensors:left" "sensors:right" { name = applied endpoint = "law:applied-command" }
                { name = valid endpoint = "law:measurement-valid" } "law:coefficients" ]
            outputs = [ "law:command" ]
        }
        """
    return mktemp() do path, io
        write(io, config)
        close(io)
        prepare_graph(path; algorithms=algorithms())
    end
end

identity_for(domain, generation, sequence) =
    SampleAcquisitionIdentity(ntuple(_ -> UInt8(domain), 16), generation, sequence)

Base.@kwdef mutable struct Exposure
    ordinal::Int
    scenario::Symbol
    close_offset::UInt64
    logical::SampleAcquisitionIdentity
    left_id::SampleAcquisitionIdentity
    right_id::SampleAcquisitionIdentity
    mirror::SampleAcquisitionIdentity
    left::Vector{Float32}
    right::Vector{Float32}
    applied::Vector{Float32}
    registration::Symbol = :unbooked
    outcome::Symbol = :pending
    cycle::Int = 0
    decision_ns::UInt64 = 0
    staged_ns::UInt64 = 0
    guard::Symbol = :not_checked
    guard_ns::UInt64 = 0
    missing::UInt8 = 0
end

function exposures(samples, count)
    modes = length(first(samples)) ÷ 2
    restart = count ÷ 2 + 1
    return map(1:count) do i
        # Pause the host at the penultimate exposure, then leave a gap before recovery.
        close_offset = 4 * EXPOSURE_NS + (i - 1) * EXPOSURE_NS + (i == count ? MAX_AGE_NS + 8 * FAST_NS : 0)
        scenario = if i == count - 1
            :blackout
        elseif i == restart - 1
            :restart_pending
        elseif i in (count ÷ 4, count ÷ 4 + 1)
            :coalesced
        elseif i == count ÷ 3
            :sensor_restart
        elseif i in (1, restart, count)
            :normal
        else
            (:normal, :reverse, :late, :missing_residual, :silent, :duplicate, :near_deadline, :normal)[mod1(i, 8)]
        end
        sequence = i < restart ? i : i - restart + 1
        generation = i < restart ? 1 : 2
        data = samples[mod1(i, length(samples))]
        Exposure(; ordinal=i, scenario, close_offset,
            logical=identity_for(1, generation, sequence),
            left_id=identity_for(2, generation, sequence),
            right_id=i < count ÷ 3 ? identity_for(4, 1, i) : identity_for(4, 2, i - count ÷ 3),
            mirror=identity_for(3, 1, i), left=[isodd(j) ? data[j] : 0f0 for j in 1:modes],
            right=[iseven(j) ? data[j] : 0f0 for j in 1:modes], applied=data[modes+1:end])
    end
end

mutable struct Arrival
    offset::UInt64
    exposure::Int
    port::Symbol
    delivered_ns::UInt64
    disposition::Symbol
    cycle::Int
    domain::UInt8
    generation::UInt64
    sequence::UInt64
end

Arrival(offset, exposure, port) = Arrival(offset, exposure, port, 0, :pending, 0, 0, 0, 0)

struct Booking
    ordinal::Int
    cycle::Int
    attempted_ns::UInt64
    status::Symbol
end

function arrivals(plan)
    events = Arrival[]
    for e in plan
        e.scenario in (:silent, :blackout) && continue
        a, m = e.scenario == :reverse ? (200_000, 100_000) : (100_000, 200_000)
        push!(events, Arrival(e.close_offset + a, e.ordinal, :applied))
        push!(events, Arrival(e.close_offset + 50_000, e.ordinal, :left))
        e.scenario == :missing_residual && continue
        e.scenario == :late && (m = 1_000_000)
        e.scenario == :near_deadline && (m = 700_000)
        e.scenario == :restart_pending && (m = EXPOSURE_NS + 200_000)
        if e.scenario == :sensor_restart
            push!(events, Arrival(e.close_offset + 50_000, e.ordinal, :old_right))
        end
        for port in (:right, :valid)
            push!(events, Arrival(e.close_offset + m, e.ordinal, port))
        end
        e.scenario == :duplicate && push!(events, Arrival(e.close_offset + m, e.ordinal, :right))
    end
    return sort!(events; by=event -> event.offset)
end

readout_end(e) = e.close_offset + READOUT_NS + (e.scenario == :restart_pending ? EXPOSURE_NS : 0)
ordinal(id, restart) = Int(id.sequence) + (id.generation == 1 ? 0 : restart - 1)

cycle_count(n) = Int(cld(4 * EXPOSURE_NS + n * EXPOSURE_NS + MAX_AGE_NS + 16 * FAST_NS, FAST_NS)) + 32

function workload(bank, samples, count, policy, phase_ns)
    graph = coefficient_graph(bank)
    owner = prepare_scheduled_inputs(graph; buffer_depth=4, deadline_policy=policy)
    outputs = (command=zeros(Float32, length(bank)),)
    command = similar(outputs.command)
    plan = exposures(samples, count)
    events = arrivals(plan)
    proposed = zeros(Float32, length(bank), count)
    restart = count ÷ 2 + 1
    next_booking, next_arrival, epoch = Ref(1), Ref(1), Ref(UInt64(0))
    valid = Bool[true]
    poll_start = zeros(UInt64, cycle_count(count))
    poll_end = zeros(UInt64, length(poll_start))
    final_poll = zeros(UInt64, length(poll_start))
    # At most one full booking per callback in addition to the final status of each exposure.
    bookings = Vector{Booking}(undef, count + cycle_count(count))
    attempts = Ref(0)
    current_cycle, latest = Ref(0), Ref(0)
    last_read, previous_read = Ref(UInt64(0)), Ref(UInt64(0))

    @inline function record(decision)
        exposure = plan[ordinal(decision.identity, restart)]
        exposure.outcome == :pending || error("decided exposure twice")
        exposure.outcome = decision.outcome
        exposure.cycle = current_cycle[]
        exposure.decision_ns = decision.decision_ns
        m = decision.missing_ports
        exposure.missing = UInt8(m.left) | (UInt8(m.right) << 1) |
            (UInt8(m.applied) << 2) | (UInt8(m.valid) << 3)
        latest[] = exposure.ordinal
    end
    @inline function can_apply(decision, now)
        exposure = plan[ordinal(decision.identity, restart)]
        exposure.guard_ns = now
        exposure.guard = if now - decision.close_ns > MAX_AGE_NS
            :age
        elseif !all(x -> isfinite(x) && abs(x) <= 0.2f0, outputs.command)
            :range
        else
            :accepted
        end
        return exposure.guard == :accepted
    end
    @inline function stage(output, metadata, decision, now)
        sample_acquisition_identity(metadata.command) == decision.identity || error("wrong command origin")
        exposure = plan[latest[]]
        exposure.staged_ns = now
        copyto!(command, output.command)
        copyto!(view(proposed, :, exposure.ordinal), output.command)
        return true
    end
    @inline function clock_ns()
        previous_read[] = last_read[]
        return last_read[] = time_ns()
    end

    # Compile the handlers for an ordinary decision without stepping the graph.
    missing = map(_ -> false, FilterGraphs.input_formats(graph))
    availability = map(_ -> false, outputs)
    decision = typeof(FilterGraphs._scheduled_decision(
        graph.result_types, first(owner.windows), UInt64(0), :measurement, missing, availability, nothing))
    precompile(values, (typeof(availability),))
    precompile(any, (typeof(values(availability)),))
    precompile(record, (decision,))
    precompile(can_apply, (decision, UInt64))
    precompile(stage, (typeof(outputs), @NamedTuple{command::SampleMetadata}, decision, UInt64))

    function on_cycle(cycle, wake_ns)
        iszero(epoch[]) && (epoch[] = wake_ns + phase_ns)
        origin = epoch[]
        first_coalesced = count ÷ 4
        if origin + plan[first_coalesced].close_offset <= wake_ns < origin + plan[first_coalesced+1].close_offset + 2 * FAST_NS
            return nothing
        end
        blocked_from = origin + plan[end-1].close_offset
        blocked_from <= wake_ns < blocked_from + MAX_AGE_NS + FAST_NS && return nothing

        # Absolute shutter schedule. A slow callback cannot move a shutter or its deadline.
        while next_booking[] <= count
            e = plan[next_booking[]]
            close = origin + e.close_offset
            (close > wake_ns + 2 * EXPOSURE_NS ||
                (e.ordinal == restart && wake_ns < close - FAST_NS)) && break
            expected = (left=e.left_id, right=e.right_id, applied=e.mirror, valid=e.left_id)
            attempted = time_ns()
            status = schedule!(owner, e.logical, expected, close, origin + readout_end(e), attempted)
            attempts[] += 1
            bookings[attempts[]] = Booking(e.ordinal, cycle, attempted, status)
            status == :full && break
            status in (:scheduled, :expired) || error("unexpected booking result $status")
            e.registration = status
            next_booking[] += 1
        end

        # The fixture models independent contributors becoming available at specified times.
        # Stage them with the actual host time when the fast callback first observes them.
        while next_arrival[] <= length(events)
            event = events[next_arrival[]]
            origin + event.offset > wake_ns && break
            e = plan[event.exposure]
            port = event.port == :old_right ? :right : event.port
            physical = if event.port == :old_right
                plan[e.ordinal-1].right_id
            elseif port == :right
                e.right_id
            elseif port == :applied
                e.mirror
            else
                e.left_id
            end
            data = port == :applied ? e.applied : port == :left ? e.left : port == :right ? e.right : valid
            meta = SampleMetadata(e.ordinal; acquisition_identity=physical)
            event.cycle = cycle
            event.domain = first(physical.domain)
            event.generation = physical.generation
            event.sequence = physical.sequence
            event.delivered_ns = time_ns()
            event.disposition = accept!(owner, port, e.logical, data, meta, event.delivered_ns)
            next_arrival[] += 1
        end

        current_cycle[] = cycle
        latest[] = 0
        poll_start[cycle] = time_ns()
        status = service_scheduled_inputs!(outputs, owner, clock_ns, stage; can_apply, on_decision=record)
        checked = latest[] != 0 && plan[latest[]].guard != :not_checked
        final_poll[cycle] = checked ? previous_read[] : last_read[]
        poll_end[cycle] = time_ns()
        status == :published || return nothing
        e = plan[latest[]]
        return (; identity=UInt64(e.ordinal), valid_until_ns=origin + e.close_offset + MAX_AGE_NS + 1)
    end
    return (; on_cycle, command, plan, events, epoch, proposed, poll_start, poll_end, final_poll, attempts, bookings)
end

function write_rows(path, header, rows)
    open(path, "w") do io
        println(io, join(header, '\t'))
        for row in rows
            println(io, join(row, '\t'))
        end
    end
end

function run_trial(directory, bank, samples, count, policy, phase_ns)
    trial = workload(bank, samples, count, policy, phase_ns)
    result = LiveDriver.run_live_driver(trial.on_cycle, trial.command, cycle_count(count))
    mkpath(directory)
    epoch = trial.epoch[]
    write_rows(joinpath(directory, "exposures.tsv"),
        (:ordinal, :generation, :sequence, :scenario, :close_ns, :deadline_ns, :booking,
         :outcome, :cycle, :decision_ns, :missing, :staged_ns, :guard, :guard_ns),
        ((e.ordinal, e.logical.generation, e.logical.sequence, e.scenario, epoch + e.close_offset,
          epoch + readout_end(e), e.registration, e.outcome, e.cycle, e.decision_ns, e.missing,
          e.staged_ns, e.guard, e.guard_ns) for e in trial.plan))
    write_rows(joinpath(directory, "bookings.tsv"), (:ordinal, :cycle, :attempted_ns, :status),
        ((b.ordinal, b.cycle, b.attempted_ns, b.status) for b in view(trial.bookings, 1:trial.attempts[])))
    write_rows(joinpath(directory, "arrivals.tsv"),
        (:ordinal, :port, :planned_ns, :observed_ns, :status, :cycle, :domain, :generation, :sequence),
        ((a.exposure, a.port, epoch + a.offset, a.delivered_ns, a.disposition, a.cycle,
          a.domain, a.generation, a.sequence) for a in trial.events))
    write_rows(joinpath(directory, "wakes.tsv"),
        (:cycle, :driver_cycle, :scheduled_ns, :wake_ns, :xrun_ns, :poll_start_ns, :poll_end_ns,
         :final_poll_ns, :sender_done_ns),
        ((i, result.driver_cycles[i], result.scheduled_ns[i], result.wakes_ns[i], result.driver_xruns[i],
          trial.poll_start[i], trial.poll_end[i], trial.final_poll[i], result.sender_done_ns[i])
          for i in eachindex(result.wakes_ns)))
    drain = result.drain
    write_rows(joinpath(directory, "drain.tsv"), keys(drain), (values(drain),))
    write_rows(joinpath(directory, "handoffs.tsv"), (:ordinal, :handoff_ns, :return_ns),
        ((result.published_ids[i], result.published_ns[i], result.published_returned_ns[i])
         for i in eachindex(result.published_ids) if !iszero(result.published_ids[i])))
    write_rows(joinpath(directory, "receipts.tsv"),
        (:ordinal, :receipt_ns, :checked_ns, :applied_ns, :cutoff_ns, :outcome, :payload_exact),
        ((id, result.receipt_ns[i], result.receipt_checked_ns[i], result.applied_ns[i],
          result.receipt_deadlines_ns[i], result.receipt_outcomes[i],
          isequal(view(result.receipt_commands, :, i), view(trial.proposed, :, Int(id))))
         for (i, id) in enumerate(result.receipt_ids)))
    write_rows(joinpath(directory, "suppressed.tsv"), (:ordinal, :suppressed_ns, :reason),
        ((result.suppressed_ids[i], result.suppressed_ns[i], result.suppression_reasons[i])
         for i in eachindex(result.suppressed_ids) if !iszero(result.suppressed_ids[i])))
end

function fixture_inputs(files)
    rows(path) = [parse.(Float32, split(line)) for line in eachline(path) if !isempty(strip(line))]
    bank, samples = if !isempty(files)
        rows(files[1]), rows(files[2])
    else
        [Float32[0.5, 0, 0, 0, 1, 0, 0.5, 0, -0.01, 0, 1] for _ in 1:2], [Float32[1, 2, 0, 0]]
    end
    length(bank) >= 2 && all(x -> length(x) == 11 && all(isfinite, x), bank) ||
        error("expected at least two modes with eleven finite coefficients each")
    !isempty(samples) && all(x -> length(x) == 2 * length(bank) && all(isfinite, x), samples) ||
        error("expected residual then applied command for every mode")
    return bank, samples
end

function main(args)
    length(args) in (2,4,5,6) || error("usage: run-live.jl OUTDIR hold_last|predict_only [BANK.tsv SAMPLES.tsv [EXPOSURES [PHASE_NS]]]")
    directory, mode = args[1:2]
    ispath(directory) && error("choose a new output directory")
    policy = Symbol(mode)
    policy in (:hold_last,:predict_only) || error("unknown expiry policy")
    bank, samples = fixture_inputs(length(args) >= 4 ? args[3:4] : String[])
    count = length(args) >= 5 ? parse(Int, args[5]) : 1024
    count >= 32 || error("need at least 32 exposures for the fault sequence")
    phase = length(args) == 6 ? parse(UInt64, args[6]) : UInt64(0)
    phase < FAST_NS || error("phase must be less than one fast period")
    run_trial(directory, bank, samples, count, policy, phase)
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    Base.exit_on_sigint(false)  # Let the private daemon shut down on Ctrl-C.
    main(ARGS)
end
