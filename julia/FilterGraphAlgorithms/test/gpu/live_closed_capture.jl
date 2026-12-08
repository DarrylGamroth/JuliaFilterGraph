using FilterGraphAlgorithms, Test
import FilterGraphAlgorithms: captured_closed_buffer, complete!, enqueue!,
    prepare_capture, prepare_properties, prepare_validation, reset!

function run_live_closed_capture_tests(device, device_zeros, synchronize, record)
    function capture(prepared, outputs, inputs, status)
        adapter = prepare_capture(CompleteTransition(), device, prepared,
            outputs, inputs, status, Int32(1))
        closed = captured_closed_buffer(adapter)
        @test size(closed) == (1,)
        @test eltype(closed) === Bool
        @test !only(Array(closed))
        fill!(status, Int32(1))
        enqueue!(adapter)
        synchronize()
        replay = record(() -> enqueue!(adapter))
        return (; adapter, closed, replay)
    end

    @testset "native replay holds and resumes leaky integration" begin
        prepared = prepare_algorithm(LeakyIntegratorF32, LeakyIntegratorF32Configuration(
            extent=257, initial_state=2f0, input_schema="test.signal/1", output_schema="test.signal/1"))
        prepared.plan = prepare_properties(prepared.plan,
            (PropertyAssignment(0, 2f0), PropertyAssignment(1, 0.5f0), PropertyAssignment(2, false)))
        input, output = ntuple(_ -> device_zeros(Float32, 257), 2)
        status = device_zeros(Int32, 1)
        case = capture(prepared, (output,), (input,), status)

        function step(closed, value, held, failure=nothing)
            fill!(case.closed, closed)
            fill!(input, value)
            fill!(status, Int32(0))
            case.replay()
            synchronize()
            @test complete!(case.adapter, only(Array(status))) === failure
            @test all(==(held), Array(case.adapter.committed_state))
            isnothing(failure) && @test all(==(held), Array(output))
        end

        step(false, 1f0, 2f0)
        step(true, 1f0, 3f0)
        step(false, floatmax(Float32), 3f0)
        step(false, NaN32, 3f0, LeakyIntegratorNonFiniteInput)
        step(true, -1f0, -0.5f0)
        fill!(case.closed, false)
        reset!(case.adapter)
        synchronize()
        @test captured_closed_buffer(case.adapter) === case.closed
        @test !only(Array(case.closed))
        step(false, floatmax(Float32), 2f0)
    end

    @testset "native replay holds and resumes feedback controllers" begin
        controllers = (
            prepare_algorithm(ClosedLoopIntegratorF32,
                ClosedLoopIntegratorF32Configuration(state_length=2)),
            prepare_algorithm(ClosedLoopCorrectionF32,
                ClosedLoopCorrectionF32Configuration(state_length=2, hidden_mode_count=2)),
            prepare_algorithm(ValidityGatedClosedLoopIntegratorF32,
                ValidityGatedClosedLoopIntegratorF32Configuration(
                    state_length=2, validity_length=2, validity_schema="test.valid/1")),
        )
        for prepared in controllers
            hidden = prepared.plan.hidden_mode_count > 0
            if hidden
                replace_parameter!(prepared, "shape-to-hidden", fill(0.25f0, 2, 2))
                replace_parameter!(prepared, "hidden-to-shape", fill(0.5f0, 2, 2))
            end
            prepared.plan = prepare_properties(prepared.plan, (
                PropertyAssignment(0, 2f0), PropertyAssignment(1, 0.5f0), PropertyAssignment(2, 0.5f0),
                PropertyAssignment(3, 0.5f0), PropertyAssignment(4, false),
            ))
            residual, feedback, correction, state = ntuple(_ -> device_zeros(Float32, 2), 4)
            validity = prepared === last(controllers) ? device_zeros(Bool, 2) : nothing
            inputs = isnothing(validity) ? (residual, feedback) : (residual, feedback, validity)
            status = device_zeros(Int32, 1)
            case = capture(prepared, (correction, state), inputs, status)
            refined = prepare_validation(case.adapter, (true, false))
            @test captured_closed_buffer(refined) === case.closed

            function step(closed, error, constraint, expected; failure=nothing, valid=true)
                fill!(case.closed, closed)
                fill!(residual, error)
                fill!(feedback, constraint)
                isnothing(validity) || fill!(validity, valid)
                fill!(status, Int32(0))
                case.replay()
                synchronize()
                @test complete!(case.adapter, only(Array(status))) === failure
                @test (Array(correction), Array(state)) == map(x -> fill(x, 2), expected)
            end

            step(false, 1f0, NaN32, (0f0, 0f0))
            step(true, 1f0, 0f0, (2f0, 0f0))
            held = hidden ? (0.6875f0, 1.375f0) : (0.875f0, 1.75f0)
            step(true, 0f0, 0.5f0, held)
            step(false, floatmax(Float32), -floatmax(Float32), held)
            step(false, NaN32, NaN32, held; failure=ClosedLoopCorrectionNonFiniteInput)
            step(false, 1f0, NaN32, held; failure=ClosedLoopCorrectionNonFiniteFeedback)
            isnothing(validity) || step(true, NaN32, NaN32, held; valid=false)
            resumed = hidden ? (2.1953125f0, 0.390625f0) : (2.3125f0, 0.625f0)
            step(true, 1f0, 0.5f0, resumed)
            fill!(case.closed, false)
            reset!(case.adapter)
            synchronize()
            @test captured_closed_buffer(case.adapter) === case.closed
            @test !only(Array(case.closed))
            step(false, floatmax(Float32), NaN32, (0f0, 0f0))
        end
    end
end
