module ScheduledInputTests

using FilterGraphAlgorithms, FilterGraphs, Test
using FilterGraphs: accept!, next_poll_ns, poll!, prepare_scheduled_inputs, reset!, schedule!

acquisition(domain, generation, sequence) =
    SampleAcquisitionIdentity(ntuple(_ -> UInt8(domain), 16), generation, sequence)

function prepare_test_graph(text, algorithms)
    return mktemp() do path, io
        write(io, text)
        flush(io)
        prepare_graph(path; algorithms)
    end
end

@testset "scheduled single input and exclusive deadline" begin
    graph = prepare_test_graph("""
    filter.graph = {
      nodes = [ { type = ndarray name = integrator label = leaky-integrator-f32
                  config = { extent = 1 initial_state = 0.0 input_schema = test.signal.f32/1
                             output_schema = test.signal.f32/1 }
                  props = { gain = 1.0 pole = 0.5 } } ]
      inputs = [ "integrator:input" ]
      outputs = [ "integrator:output" ]
    }
    """, (LeakyIntegratorF32,))
    @test_throws ArgumentError prepare_scheduled_inputs(graph; deadline_policy=:predict_only)
    @test_throws ArgumentError prepare_scheduled_inputs(graph; buffer_depth=0)
    @test_throws ArgumentError prepare_scheduled_inputs(graph; deadline_policy=:unknown)
    owner = prepare_scheduled_inputs(graph; buffer_depth=2)
    workspace = only(graph.nodes).prepared.workspace
    outputs = (output=Float32[-9],)
    logical, missing, delayed = (acquisition(50, 1, k) for k in 1:3)
    physical = acquisition(2, 8, 15)
    sample = SampleMetadata(220; acquisition_identity=physical, timestamp_nanoseconds=77)

    @test next_poll_ns(owner) === nothing
    @test accept!(owner, :input, logical, Float32[2], sample, 0) == :unplanned
    @test_throws ArgumentError schedule!(owner, logical, (other=physical,), 10, 20, 0)
    @test_throws ArgumentError schedule!(owner, logical, (input=physical,), 10, 10, 0)
    @test schedule!(owner, logical, (input=physical,), 10, 20, 0) == :scheduled
    @test next_poll_ns(owner) == 20
    # A bad port must not advance the owner clock past the valid arrival.
    @test_throws ArgumentError accept!(owner, :unknown, logical, Float32[2], sample, 20)
    @test accept!(owner, :input, logical, Float32[2], SampleMetadata(220), 4) == :wrong_identity
    @test accept!(owner, :input, logical, Float32[2], sample, 5) == :accepted
    @test next_poll_ns(owner) == 10
    @test accept!(owner, :input, logical, Float32[9], sample, 6) == :duplicate
    @test poll!(outputs, owner, 9) === nothing
    @test only(outputs.output) == -9f0
    @test_throws DimensionMismatch poll!((output=Float32[],), owner, 10)
    @test poll!(outputs, owner, 10) == (identity=logical, close_ns=10, deadline_ns=20,
        decision_ns=10, outcome=:measurement,
        missing_ports=(input=false,), availability=(output=true,), failure=nothing)
    @test only(outputs.output) == only(leaky_integrator_state(workspace)) == 2f0
    retained = FilterGraphs.output_metadata(owner)
    @test retained.output == SampleMetadata(sample; acquisition_identity=logical, terminal=true)
    @test schedule!(owner, logical, (input=physical,), 10, 20, 10) == :stale

    @test schedule!(owner, missing, (input=acquisition(2, 8, 17),), 22, 30, 10) == :scheduled
    @test poll!(outputs, owner, 29) === nothing
    @test poll!(outputs, owner, 30) == (identity=missing, close_ns=22, deadline_ns=30,
        decision_ns=30, outcome=:hold_last,
        missing_ports=(input=true,), availability=(output=false,), failure=nothing)
    @test poll!(outputs, owner, 30) === nothing
    @test only(outputs.output) == only(leaky_integrator_state(workspace)) == 2f0
    @test FilterGraphs.output_metadata(owner) == retained

    # Fully staged data can be too late to apply if the host missed its poll.
    next_physical = acquisition(3, 1, 0)
    @test schedule!(owner, delayed, (input=next_physical,), 33, 40, 30) == :scheduled
    @test accept!(owner, :input, delayed, Float32[99],
        SampleMetadata(999; acquisition_identity=next_physical), 39) == :accepted
    @test poll!(outputs, owner, 41) == (identity=delayed, close_ns=33, deadline_ns=40,
        decision_ns=41, outcome=:hold_last,
        missing_ports=(input=false,), availability=(output=false,), failure=nothing)
    @test only(outputs.output) == only(leaky_integrator_state(workspace)) == 2f0
    @test FilterGraphs.output_metadata(owner) == retained
    @test_throws ArgumentError poll!(outputs, owner, 40)

    # The younger exposure can expire behind the incomplete oldest exposure.
    oldest, younger = (acquisition(50, 1, k) for k in 4:5)
    @test schedule!(owner, oldest, (input=physical,), 44, 55, 41) == :scheduled
    @test schedule!(owner, younger, (input=physical,), 45, 50, 41) == :scheduled
    @test accept!(owner, :input, younger, Float32[99], sample, 45) == :accepted
    @test next_poll_ns(owner) == 55
    @test poll!(outputs, owner, 50) === nothing
    @test poll!(outputs, owner, 55).identity == oldest
    @test next_poll_ns(owner) == 45
    expired = poll!(outputs, owner, 55)
    @test expired.identity == younger && expired.outcome == :hold_last && expired.decision_ns == 55
    @test outputs.output == Float32[2]

    canceled = acquisition(50, 1, 6)
    @test schedule!(owner, canceled, (input=physical,), 60, 65, 55) == :scheduled
    @test accept!(owner, :input, canceled, Float32[99], sample, 57) == :accepted
    @test reset!(owner) === owner
    @test next_poll_ns(owner) === nothing
    @test only(leaky_integrator_state(workspace)) == 0f0
    @test outputs.output == Float32[2] && FilterGraphs.output_metadata(owner) == retained
    @test_throws ArgumentError poll!(outputs, owner, 56)
    @test accept!(owner, :input, canceled, Float32[99], sample, 57) == :late
    @test schedule!(owner, canceled, (input=physical,), 60, 65, 57) == :stale

    held = acquisition(50, 1, 7)
    @test schedule!(owner, held, (input=physical,), 60, 65, 57) == :scheduled
    @test poll!(outputs, owner, 65).outcome == :hold_last
    for (sequence, close, expected) in ((8, 70, 6f0), (9, 80, 9f0))
        current = acquisition(50, 1, sequence)
        @test schedule!(owner, current, (input=physical,), close, close+4, close-1) == :scheduled
        @test accept!(owner, :input, current, Float32[6], sample, close-1) == :accepted
        @test poll!(outputs, owner, close).outcome == :measurement
        @test only(outputs.output) == expected
        @test FilterGraphs.output_metadata(owner).output.discontinuity == (sequence == 8)
    end
end

@algorithm ScheduledSumF32 begin
    label = "test-scheduled-sum-f32"
    @configuration ScheduledSumF32Configuration begin
        extent::Int => graph_rebuild
    end
    ports(configuration) = (
        input(:a, Float32, (configuration.extent,), "test.signal.f32/1"),
        input(:b, Float32, (configuration.extent,), "test.signal.f32/1"),
        input(:c, Float32, (configuration.extent,), "test.signal.f32/1"),
        input(:d, Float32, (configuration.extent,), "test.signal.f32/1"),
        input(:e, Float32, (configuration.extent,), "test.signal.f32/1"; sample=:e_sample),
        output(:sum, Float32, (configuration.extent,), "test.signal.f32/1"; metadata_from=:e),
    )
    prepare(configuration) = configuration.extent
    process!(plan) = begin
        # The scheduled owner associates the set without replacing physical input metadata.
        @test sample_acquisition_identity(e_sample).domain == ntuple(_ -> UInt8(5), 16)
        sum .= a .+ b .+ c .+ d .+ e
        nothing
    end
end

@testset "five scheduled inputs with different physical domains" begin
    graph = prepare_test_graph("""
    filter.graph = {
      nodes = [ { type = ndarray name = sum label = test-scheduled-sum-f32 config = { extent = 1 } } ]
      inputs = [ "sum:a" "sum:b" "sum:c" "sum:d" "sum:e" ]
      outputs = [ "sum:sum" ]
    }
    """, (ScheduledSumF32,))
    owner = prepare_scheduled_inputs(graph; buffer_depth=2)
    @test FilterGraphs.output_formats(owner) == FilterGraphs.output_formats(graph)
    @test FilterGraphs.parameter_formats(owner) == FilterGraphs.parameter_formats(graph)
    outputs = (sum=Float32[-9],)
    first, second, third = (acquisition(50, 1, k) for k in 1:3)
    ports = (:a, :b, :c, :d, :e)
    expected(logical) = NamedTuple{ports}(ntuple(i -> acquisition(i, i + 1, logical.sequence + i), 5))
    packet(logical, i; flags...) = SampleMetadata(100i + logical.sequence;
        acquisition_identity=expected(logical)[i], flags...)

    @test FilterGraphs.required_input_sample_metadata(owner) ==
        map(_ -> (:acquisition_identity,), FilterGraphs.input_formats(owner))
    @test schedule!(owner, first, expected(first), 10, 20, 0) == :scheduled
    @test schedule!(owner, second, expected(second), 10, 30, 0) == :scheduled
    @test schedule!(owner, third, expected(third), 32, 40, 0) == :full
    values = Float32[0]
    for (i, port) in enumerate(ports)
        values[1] = i
        @test accept!(owner, port, second, values, packet(second, i), 4) == :accepted
    end
    values[1] = 999
    @test poll!(outputs, owner, 10) === nothing
    @test accept!(owner, :c, first, values, packet(first, 2), 12) == :wrong_identity
    @test accept!(owner, :c, first, values, packet(first, 3; corrupted=true), 12) == :corrupted
    @test accept!(owner, :c, first, values, packet(first, 3), 12) == :accepted
    @test accept!(owner, :e, first, values, packet(first, 5), 20) == :late
    @test schedule!(owner, third, expected(third), 32, 40, 20) == :full
    held = poll!(outputs, owner, 20)
    @test held.identity == first && held.outcome == :hold_last
    @test held.missing_ports == (a=true, b=true, c=false, d=true, e=true)
    @test outputs.sum == Float32[-9]
    @test schedule!(owner, third, expected(third), 32, 40, 20) == :scheduled
    measured = poll!(outputs, owner, 20)
    @test measured.identity == second && measured.outcome == :measurement
    @test outputs.sum == Float32[15]
    metadata = FilterGraphs.output_metadata(owner).sum
    @test metadata.sequence == 502
    @test sample_acquisition_identity(metadata) == second
    @test accept!(owner, :e, first, values, packet(first, 5; discontinuity=true), 20) == :late
    @test poll!(outputs, owner, 20) === nothing
    @test poll!(outputs, owner, 40).identity == third
end

@testset "Modal LQG deadlines predict once and reacquire" begin
    path = joinpath(@__DIR__, "data", "examples", "multirate-exposure", "controller.conf")
    graph = prepare_graph(path; algorithms=algorithms())
    workspace = only(graph.nodes).prepared.workspace
    owner = prepare_scheduled_inputs(graph; buffer_depth=2, deadline_policy=:predict_only)
    outputs = (command=Float32[-9],)
    expected(logical) = (residual=acquisition(1, 5, logical.sequence + 5),
        applied=acquisition(2, 3, logical.sequence + 50), valid=acquisition(1, 5, logical.sequence + 5))
    function arrivals(logical, residual, applied, now)
        for (port, data) in pairs((residual=Float32[residual], applied=Float32[applied], valid=[true]))
            @test accept!(owner, port, logical, data,
                SampleMetadata(900; acquisition_identity=expected(logical)[port]), now) == :accepted
        end
    end
    first, missing, delayed, reacquired, canceled = (acquisition(50, 1, k) for k in 1:5)
    @test schedule!(owner, first, expected(first), 10, 20, 0) == :scheduled
    arrivals(first, 7, 3, 5)
    @test poll!(outputs, owner, 10).outcome == :measurement
    @test only(outputs.command) == -2f0

    @test schedule!(owner, missing, expected(missing), 21, 30, 10) == :scheduled
    @test schedule!(owner, delayed, expected(delayed), 31, 40, 10) == :scheduled
    predicted = poll!(outputs, owner, 30)
    @test predicted.outcome == :predict_only && predicted.identity == missing
    @test (predicted.close_ns, predicted.deadline_ns, predicted.decision_ns) == (21, 30, 30)
    @test predicted.missing_ports == (residual=true, applied=true, valid=true)
    @test only(outputs.command) == -1f0
    @test sample_acquisition_identity(FilterGraphs.output_metadata(owner).command) == missing
    @test poll!(outputs, owner, 30) === nothing
    arrivals(delayed, NaN, NaN, 39)
    @test poll!(outputs, owner, 41).outcome == :predict_only
    @test only(outputs.command) == -0.5f0
    @test poll!(outputs, owner, 41) === nothing

    @test schedule!(owner, reacquired, expected(reacquired), 45, 50, 41) == :scheduled
    arrivals(reacquired, 19, 13, 44)
    @test poll!(outputs, owner, 45).outcome == :measurement
    @test only(outputs.command) == -3f0
    @test schedule!(owner, canceled, expected(canceled), 55, 60, 45) == :scheduled
    last_old = acquisition(50, 1, 6)
    @test schedule!(owner, last_old, expected(last_old), 61, 70, 45) == :scheduled

    restarted = acquisition(50, 2, 0)
    new_sample = SampleMetadata(2; acquisition_identity=expected(restarted).residual, discontinuity=true)
    @test accept!(owner, :residual, restarted, Float32[7], new_sample, 46) == :unplanned
    @test modal_lqg_state(workspace) == Float32[3 0]
    @test schedule!(owner, acquisition(51, 2, 0), expected(restarted), 55, 60, 46) == :domain_mismatch
    @test schedule!(owner, acquisition(50, 3, 0), expected(restarted), 40, 46, 46) == :expired
    @test modal_lqg_state(workspace) == Float32[3 0]
    @test schedule!(owner, restarted, expected(restarted), 55, 60, 46) == :scheduled
    @test modal_lqg_state(workspace) == Float32[0 0]
    @test accept!(owner, :residual, canceled, Float32[999],
        SampleMetadata(999; acquisition_identity=expected(canceled).residual, discontinuity=true), 47) == :late
    arrivals(restarted, 7, 3, 49)
    @test poll!(outputs, owner, 55).identity == restarted
    @test only(outputs.command) == -2f0
    @test FilterGraphs.output_metadata(owner).command.discontinuity
    @test poll!(outputs, owner, 60) === nothing
    @test accept!(owner, :applied, last_old, Float32[999],
        SampleMetadata(999; acquisition_identity=expected(last_old).applied), 60) == :late

    rejected = acquisition(50, 2, 1)
    @test schedule!(owner, rejected, expected(rejected), 62, 70, 60) == :scheduled
    arrivals(rejected, NaN, 3, 61)
    decision = poll!(outputs, owner, 62)
    @test decision.outcome == :rejected && decision.failure === ModalLqgNonFiniteInput
    @test (decision.close_ns, decision.deadline_ns, decision.decision_ns) == (62, 70, 62)
    @test only(outputs.command) == -2f0 && modal_lqg_state(workspace) == Float32[2 0]
    @test poll!(outputs, owner, 70) === nothing
end

mutable struct ScheduledResidualWorkspace
    calls::Int
end

FilterGraphAlgorithms.commit!(workspace::ScheduledResidualWorkspace) = workspace
FilterGraphAlgorithms.discard!(workspace::ScheduledResidualWorkspace) = workspace
function FilterGraphAlgorithms.reset!(workspace::ScheduledResidualWorkspace)
    workspace.calls = 0
    return workspace
end

@algorithm ScheduledResidualF32 begin
    label = "test-scheduled-residual-f32"
    @configuration ScheduledResidualF32Configuration begin
        weights::Vector{Float32} => construction
    end
    ports(configuration) = (
        input(:a, Float32, (1,), "test.signal.f32/1"),
        input(:b, Float32, (1,), "test.signal.f32/1"),
        input(:c, Float32, (1,), "test.signal.f32/1"),
        input(:d, Float32, (1,), "test.signal.f32/1"),
        input(:valid, Bool, (1,), MODAL_MEASUREMENT_VALID_V1),
        output(:residual, Float32, (1,), CONTROLLER_RESIDUAL_ERROR_V1; metadata_from=:a),
        output(:measurement_valid, Bool, (1,), MODAL_MEASUREMENT_VALID_V1; metadata_from=:valid),
    )
    prepare(configuration) = (plan=Tuple(configuration.weights), workspace=ScheduledResidualWorkspace(0))
    process!(plan, workspace) = begin
        workspace.calls += 1
        residual[1] = plan[1]*a[1] + plan[2]*b[1] + plan[3]*c[1] + plan[4]*d[1]
        measurement_valid[1] = valid[1]
        nothing
    end
end

function scheduled_sensor_controller(; pole=0.5f0)
    return prepare_test_graph("""
    filter.graph = {
      nodes = [
        { type = ndarray name = sensors label = test-scheduled-residual-f32
          config = { weights = [ 1 1 1 1 ] } }
        { type = ndarray name = law label = modal-lqg-f32
          config = { mode_count = 1
                     initial_coefficients = [ $(Float64(pole)) 0 0 0 1 0 0.5 0 -1 0 1 ] } }
      ]
      links = [
        { output = "sensors:residual" input = "law:residual" }
        { output = "sensors:measurement_valid" input = "law:measurement-valid" }
      ]
      inputs = [ "sensors:a" "sensors:b" "sensors:c" "sensors:d" "sensors:valid"
                 { name = applied endpoint = "law:applied-command" } "law:coefficients" ]
      outputs = [ "law:command" ]
    }
    """, (ScheduledResidualF32, ModalLqgF32))
end

function schedule_sensors!(owner, sequence, now; missing=nothing, valid=true)
    logical = acquisition(50, 1, sequence)
    # Sensor d restarts independently of the other sources and logical clock.
    d = sequence < 3 ? acquisition(4, 11, sequence) : acquisition(4, 12, sequence - 3)
    expected = (a=acquisition(1, 4, sequence), b=acquisition(2, 7, 100+sequence),
        c=acquisition(3, 9, 800+sequence), d=d, valid=acquisition(5, 2, sequence),
        applied=acquisition(6, 3, sequence))
    @test schedule!(owner, logical, expected, now+4, now+8, now) == :scheduled
    for (port, data) in pairs((a=Float32[1], b=Float32[2], c=Float32[3], d=Float32[4],
            valid=[valid], applied=Float32[0]))
        port === missing && continue
        metadata = SampleMetadata(1000; acquisition_identity=expected[port])
        @test accept!(owner, port, logical, data, metadata, now+1) == :accepted
    end
    return logical, expected
end

@testset "four independent sensors with a terminal Modal LQG ($policy)" for policy in (:hold_last, :predict_only)
    graph = scheduled_sensor_controller()
    owner = prepare_scheduled_inputs(graph; deadline_policy=policy)
    outputs = (command=Float32[-99],)
    frontend = graph.nodes[1].prepared.workspace
    first, _ = schedule_sensors!(owner, 1, 0)
    @test poll!(outputs, owner, 4).outcome == :measurement
    @test only(outputs.command) == -5f0
    @test frontend.calls == 1
    original = FilterGraphs.output_metadata(owner).command
    @test sample_acquisition_identity(original) == first

    second, _ = schedule_sensors!(owner, 2, 10; missing=:d)
    @test poll!(outputs, owner, 14) === nothing
    miss = poll!(outputs, owner, 18)
    @test miss.identity == second
    @test miss.missing_ports == (a=false, b=false, c=false, d=true, valid=false, applied=false)
    @test miss.outcome == policy
    @test only(outputs.command) == (policy == :hold_last ? -5f0 : -2.5f0)
    @test frontend.calls == 1
    if policy == :predict_only
        @test sample_acquisition_identity(FilterGraphs.output_metadata(owner).command) == second
    else
        @test FilterGraphs.output_metadata(owner).command == original
    end

    third, _ = schedule_sensors!(owner, 3, 20)
    @test poll!(outputs, owner, 24).outcome == :measurement
    @test only(outputs.command) == (policy == :hold_last ? -6.25f0 : -5f0)
    @test frontend.calls == 2
    @test sample_acquisition_identity(FilterGraphs.output_metadata(owner).command) == third

    fourth, _ = schedule_sensors!(owner, 4, 30; valid=false)
    timely_prediction = poll!(outputs, owner, 34)
    @test timely_prediction.identity == fourth && timely_prediction.outcome == :predict_only
    @test timely_prediction.decision_ns < timely_prediction.deadline_ns
    @test !any(values(timely_prediction.missing_ports))
    @test only(outputs.command) == (policy == :hold_last ? -3.125f0 : -2.5f0)
end

@testset "terminal prediction rejection keeps external source diagnostics" begin
    graph = scheduled_sensor_controller(; pole=floatmax(Float32))
    owner = prepare_scheduled_inputs(graph; deadline_policy=:predict_only)
    outputs = (command=Float32[-99],)
    schedule_sensors!(owner, 1, 0)
    @test poll!(outputs, owner, 4).outcome == :measurement
    @test only(outputs.command) == -5f0
    _, expected = schedule_sensors!(owner, 2, 10; missing=:d)
    rejection = poll!(outputs, owner, 18)
    @test rejection.outcome == :rejected && rejection.failure == ModalLqgNonFiniteOutput
    @test only(outputs.command) == -5f0
    context = FilterGraphs.rejection_context(graph)
    @test context.node == :law
    @test context.inputs.d === nothing
    @test sample_acquisition_identity(context.inputs.a) == expected.a
    @test poll!(outputs, owner, 18) === nothing

    # Both paths share the prepared LQG node and adopt the same replacement bank.
    bank = reshape(Float32[0.75, 0, 0, 0, 1, 0, 0.5, 0, -1, 0, 1], 1, 11)
    replace_parameters!(graph, :coefficients => bank)
    schedule_sensors!(owner, 3, 20)
    @test poll!(outputs, owner, 24).outcome == :measurement
    @test only(outputs.command) == -5f0
    schedule_sensors!(owner, 4, 30; missing=:d)
    @test poll!(outputs, owner, 38).outcome == :predict_only
    @test only(outputs.command) == -3.75f0
end

end
