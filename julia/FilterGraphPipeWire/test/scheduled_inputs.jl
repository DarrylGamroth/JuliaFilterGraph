module ScheduledInputHostTests

using FilterGraphAlgorithms, FilterGraphPipeWire, FilterGraphs, Test
using FilterGraphs: accept!, prepare_scheduled_inputs, schedule!

function controller_owner(policy=:hold_last)
    graph = mktemp() do path, io
        write(io, """
        filter.graph = {
            nodes = [
                { type = ndarray name = law label = modal-lqg-f32
                  config = { mode_count = 1
                         initial_coefficients = [ 0.5 0 0 0 1 0 0.5 0 -1 0 1 ] } }
            ]
            inputs = [
                "law:residual"
                { name = applied endpoint = "law:applied-command" }
                { name = valid endpoint = "law:measurement-valid" }
                "law:coefficients"
            ]
            outputs = [ "law:command" ]
        }
        """)
        flush(io)
        prepare_graph(path; algorithms=(ModalLqgF32,))
    end
    return prepare_scheduled_inputs(graph; buffer_depth=2, deadline_policy=policy)
end

acquisition(domain, sequence) = SampleAcquisitionIdentity(ntuple(_ -> UInt8(domain), Val(16)), 1, sequence)

function schedule_exposure!(owner, sequence, now, close, deadline, inputs=nothing)
    logical = acquisition(1, sequence)
    sensor = acquisition(2, sequence)
    expected = (residual=sensor, applied=acquisition(3, sequence), valid=sensor)
    @test schedule!(owner, logical, expected, close, deadline, now) == :scheduled
    if inputs !== nothing
        for (port, data) in pairs(inputs)
            sample = SampleMetadata(sequence; acquisition_identity=expected[port])
            @test accept!(owner, port, logical, data, sample, now) == :accepted
        end
    end
    return logical
end

const MEASUREMENT = (residual=Float32[7], applied=Float32[3], valid=[true])
const REACQUISITION = (residual=Float32[19], applied=Float32[13], valid=[true])

function capture_publication!(publications, outputs, metadata, decision, handoff_ns)
    @test decision.availability.command
    @test sample_acquisition_identity(metadata.command) == decision.identity
    push!(publications, (decision.identity, only(outputs.command), handoff_ns))
    return true
end

@testset "scheduled driver publishes only the final due exposure" begin
    owner = controller_owner()
    outputs = (command=Float32[0],)
    publications = Tuple{SampleAcquisitionIdentity,Float32,Int}[]
    decisions = []
    clock = Ref(9)
    clock_ns() = clock[]
    observe(decision) = push!(decisions, decision)
    publish!(args...) = capture_publication!(publications, args...)
    service() = service_scheduled_inputs!(outputs, owner, clock_ns, publish!;
        can_apply=Returns(true), on_decision=observe)

    first = schedule_exposure!(owner, 1, 0, 10, 20, MEASUREMENT)
    second = schedule_exposure!(owner, 2, 0, 11, 20, REACQUISITION)
    @test service() == :idle
    clock[] = 11
    @test service() == :published
    @test [decision.identity for decision in decisions] == [first, second]
    @test [decision.decision_ns for decision in decisions] == [11, 11]
    @test publications == [(second, -3.5f0, 11)]
    @test service() == :idle

    earlier = schedule_exposure!(owner, 3, 11, 21, 40, MEASUREMENT)
    missing = schedule_exposure!(owner, 4, 11, 22, 23)
    clock[] = 23
    @test service() == :unavailable
    @test decisions[end - 1].identity == earlier && decisions[end - 1].outcome == :measurement
    @test decisions[end].identity == missing && decisions[end].outcome == :hold_last
    @test all(values(decisions[end].missing_ports))
    @test publications == [(second, -3.5f0, 11)]
    @test service() == :idle

    complete = schedule_exposure!(owner, 5, 23, 24, 25, MEASUREMENT)
    clock[] = 25
    @test service() == :unavailable
    @test decisions[end].identity == complete && decisions[end].outcome == :hold_last
    @test !any(values(decisions[end].missing_ports))

    schedule_exposure!(owner, 6, 25, 26, 30, MEASUREMENT)
    rejected = schedule_exposure!(owner, 7, 25, 26, 30, merge(MEASUREMENT, (residual=Float32[NaN],)))
    clock[] = 26
    @test service() == :unavailable
    @test decisions[end].identity == rejected && decisions[end].outcome == :rejected
    @test decisions[end].failure == ModalLqgNonFiniteInput
    @test publications == [(second, -3.5f0, 11)]
end

@testset "actuation eligibility uses a fresh handoff time" begin
    owner = controller_owner()
    outputs = (command=Float32[0],)
    logical = schedule_exposure!(owner, 1, 0, 10, 20, MEASUREMENT)
    times = (19, 19, 20)
    reads = Ref(0)
    clock_ns() = times[reads[] += 1]
    function can_apply(decision, handoff_ns)
        @test decision.identity == logical && decision.outcome == :measurement
        @test decision.decision_ns == 19 && handoff_ns == 20
        return handoff_ns < decision.deadline_ns
    end
    publish!(args...) = error("an inhibited command reached publication")
    @test service_scheduled_inputs!(outputs, owner, clock_ns, publish!; can_apply) == :inhibited
    @test reads[] == 3
    @test only(outputs.command) == -2f0
    @test service_scheduled_inputs!(outputs, owner, Returns(20), publish!; can_apply) == :idle

    schedule_exposure!(owner, 2, 20, 24, 26, REACQUISITION)
    @test service_scheduled_inputs!(outputs, owner, Returns(24), Returns(false);
        can_apply=Returns(true)) == :inhibited
    @test service_scheduled_inputs!(outputs, owner, Returns(24), publish!;
        can_apply=Returns(true)) == :idle

    schedule_exposure!(owner, 3, 24, 25, 30, MEASUREMENT)
    @test_throws ErrorException service_scheduled_inputs!(outputs, owner, Returns(25), publish!;
        can_apply=Returns(true))
    @test service_scheduled_inputs!(outputs, owner, Returns(25), publish!;
        can_apply=Returns(true)) == :idle

    schedule_exposure!(owner, 4, 25, 26, 30, MEASUREMENT)
    reads[] = 0
    backward_clock_ns() = (26, 27, 26)[reads[] += 1]
    @test_throws ArgumentError service_scheduled_inputs!(outputs, owner, backward_clock_ns, publish!;
        can_apply=Returns(true))
    @test service_scheduled_inputs!(outputs, owner, Returns(27), publish!;
        can_apply=Returns(true)) == :idle
end

@testset "completely silent exposures advance prediction once" begin
    owner = controller_owner(:predict_only)
    outputs = (command=Float32[0],)
    publications = Tuple{SampleAcquisitionIdentity,Float32,Int}[]
    decisions = []
    function service(now)
        return service_scheduled_inputs!(outputs, owner, Returns(now),
            (args...) -> capture_publication!(publications, args...);
            can_apply=Returns(true), on_decision=decision -> push!(decisions, decision))
    end

    first = schedule_exposure!(owner, 1, 0, 10, 20, MEASUREMENT)
    @test service(10) == :published
    missing = schedule_exposure!(owner, 2, 10, 21, 30)
    last_missing = schedule_exposure!(owner, 3, 10, 22, 31)
    @test service(29) == :idle
    @test service(31) == :published
    @test [decision.identity for decision in decisions] == [first, missing, last_missing]
    @test all(decision -> decision.outcome == :predict_only && all(values(decision.missing_ports)),
        decisions[2:3])
    @test service(32) == :idle
    reacquired = schedule_exposure!(owner, 4, 32, 45, 50, REACQUISITION)
    @test service(45) == :published
    @test publications == [(first, -2f0, 10), (last_missing, -0.5f0, 31), (reacquired, -3f0, 45)]
end

function measured_service_allocations(outputs, owner, now, observed, published)
    clock_ns = Returns(now)
    observe(decision) = (observed[] = decision.identity.sequence)
    function publish!(outputs, metadata, decision, handoff_ns)
        published[] = (metadata.command.sequence, only(outputs.command), handoff_ns)
        return true
    end
    return @allocated service_scheduled_inputs!(outputs, owner, clock_ns, publish!;
        can_apply=Returns(true), on_decision=observe)
end

@testset "warmed scheduled driver dispatch allocates no Julia heap memory" begin
    for policy in (:hold_last, :predict_only)
        owner = controller_owner(policy)
        outputs = (command=Float32[0],)
        observed = Ref(UInt64(0))
        published = Ref((UInt64(0), 0f0, 0))
        # Warm and measure the same concrete callback with due, expired, and empty queues.
        for sequence in 1:4
            now = 10 * sequence
            complete = isodd(sequence)
            schedule_exposure!(owner, sequence, now, now + 1, now + 2, complete ? MEASUREMENT : nothing)
            bytes = measured_service_allocations(outputs, owner, now + (complete ? 1 : 2), observed, published)
            sequence > 2 && @test bytes == 0
        end
        @test observed[] == 4
        @test published[][1] == (policy == :hold_last ? 3 : 4)
        @test measured_service_allocations(outputs, owner, 45, observed, published) == 0
    end
end

# Include registration and arrival-order dispatch in the allocation budget.
function correction_allocations!(outputs, owner, sequence, ports, inputs, published)
    status = :idle
    bytes = @allocated begin
        logical = acquisition(1, sequence)
        sensor = acquisition(2, sequence)
        expected = (residual=sensor, applied=acquisition(3, sequence), valid=sensor)
        now = UInt64(10 * sequence)
        schedule!(owner, logical, expected, now + 1, now + 2, now) == :scheduled ||
            error("exposure registration failed")
        for port in ports
            metadata = SampleMetadata(sequence; acquisition_identity=expected[port])
            accept!(owner, port, logical, inputs[port], metadata, now) == :accepted ||
                error("input admission failed")
        end
        function publish!(out, metadata, decision, _)
            sample_acquisition_identity(metadata.command) == decision.identity ||
                error("wrong command identity")
            published[] = (decision.identity.sequence, only(out.command), decision.outcome)
            return true
        end
        clock = Returns(now + (isempty(ports) ? 2 : 1))
        status = service_scheduled_inputs!(outputs, owner, clock, publish!; can_apply=Returns(true))
    end
    return bytes, status
end

@testset "allocation-free scheduled correction, rejection and recovery" begin
    owner = controller_owner(:predict_only)
    outputs = (command=Float32[0],)
    published = Ref((UInt64(0), 0f0, :idle))
    # A run-time port name selects either Bool or Float32 storage.
    measured = [:valid, :residual, :applied]
    silent = Symbol[]
    bad = merge(MEASUREMENT, (residual=Float32[NaN],))
    cycle(seq, ports, inputs) =
        correction_allocations!(outputs, owner, seq, ports, inputs, published)
    cycle(1, measured, MEASUREMENT)
    cycle(2, silent, MEASUREMENT)
    @test cycle(3, measured, MEASUREMENT) == (0, :published)
    @test published[] == (3, -2f0, :measurement)
    @test cycle(4, measured, bad) == (0, :unavailable)
    @test published[] == (3, -2f0, :measurement)
    @test cycle(5, silent, MEASUREMENT) == (0, :published)
    @test published[] == (5, -1f0, :predict_only)
    @test cycle(6, reverse(measured), REACQUISITION) == (0, :published)
    @test published[] == (6, -3f0, :measurement)
end

end
