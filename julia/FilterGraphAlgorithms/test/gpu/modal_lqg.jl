using FilterGraphAlgorithms, Test
import FilterGraphAlgorithms: complete!, enqueue!, prepare_capture, process!, reset!

function run_modal_lqg_device_tests(device, to_device, device_zeros, synchronize, record)
    @testset "Resident modal LQG on $device" begin
        modes = 257
        coefficients = repeat(reshape(Float32[0.5, 0.125, -0.25, 0.25, 1, 0.125,
            0.75, -0.25, -1, 0.5, 0.25], 1, :), modes, 1)
        coefficients[end, 9] = floatmax(Float32)
        config = ModalLqgF32Configuration(mode_count=modes, initial_coefficients=vec(coefficients))
        cpu = prepare_algorithm(ModalLqgF32, config)
        eager = prepare_algorithm(cpu, device)
        inputs = (device_zeros(Float32, modes), device_zeros(Float32, modes), device_zeros(Bool, 1))
        captured_output, eager_output = to_device(fill(77f0, modes)), to_device(fill(77f0, modes))
        cpu_output = fill(77f0, modes)
        status = device_zeros(Int32, 1)
        adapter = prepare_capture(CompleteTransition(), device, cpu, (captured_output,), inputs, status, Int32(2))

        fill!(status, Int32(77))
        enqueue!(adapter)
        synchronize()
        @test only(Array(status)) == 77
        @test Array(captured_output) == cpu_output
        fill!(status, Int32(0))
        enqueue!(adapter)
        synchronize()
        replay = record(() -> enqueue!(adapter))
        reset!(adapter)
        synchronize()
        fill!(captured_output, 77f0)

        residual, applied, valid = zeros(Float32, modes), zeros(Float32, modes), Bool[true]
        residual .= sin.(1:modes)
        residual[end] = 0.125f0
        fill!(applied, 0.0625f0)
        function step!(expected_failure)
            foreach(copyto!, inputs, (residual, applied, valid))
            fill!(status, Int32(0))
            @test process!(cpu_output, cpu, residual, applied, valid) === expected_failure
            @test process!(eager_output, eager, inputs...) === expected_failure
            replay()
            synchronize()
            @test complete!(adapter, only(Array(status))) === expected_failure
            @test Array(captured_output) ≈ cpu_output rtol=2f-6 atol=2f-7
            @test Array(eager_output) ≈ cpu_output rtol=2f-6 atol=2f-7
            @test Array(modal_lqg_state(eager.workspace)) ≈ modal_lqg_state(cpu.workspace)
        end

        step!(nothing)
        residual[end] = 8f0
        step!(ModalLqgNonFiniteOutput)
        applied[1] = NaN32
        step!(ModalLqgNonFiniteInput)
        valid[1] = false
        fill!(residual, NaN32)
        step!(nothing)
        valid[1] = true
        step!(ModalLqgNonFiniteInput)
        fill!(residual, 0.125f0)
        fill!(applied, 0f0)
        step!(nothing)
        @test first(Array(eager_output)) == -0.109375f0

        valid[1] = false
        step!(nothing)
        reset!(adapter)
        reset!(cpu)
        reset!(eager)
        step!(nothing)
        @test all(iszero, Array(captured_output))

        replacement = copy(coefficients)
        replacement[end, 9] = -0.3f0
        replace_parameter!(eager, :coefficients, replacement)
        valid[1] = true
        fill!(residual, 2f0)
        fill!(applied, 0f0)
        foreach(copyto!, inputs, (residual, applied, valid))
        @test process!(eager_output, eager, inputs...) === nothing
        @test last(Array(eager_output)) ≈ -0.7f0
        before = Array(modal_lqg_state(eager.workspace))
        replacement[end] = Inf32
        @test_throws ArgumentError replace_parameter!(eager, :coefficients, replacement)
        @test Array(modal_lqg_state(eager.workspace)) == before
    end
end
