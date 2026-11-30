module ModalLqgTests

using FilterGraphAlgorithms, LinearAlgebra, Test
import FilterGraphAlgorithms: commit!, discard!, process!, reset!

const COEFFICIENTS = Float32[
    0.5 0 0 0.25 1 0 1 0.5 -1 0 0.5
    0 -0.5 0.5 0 0 1 0.25 1 0 -2 -1
]

step_bytes(args...) = @allocated process!(args...)

@testset "Prepared modal LQG declaration and parameter adoption" begin
    initial = vec(copy(COEFFICIENTS))
    prepared = prepare_algorithm(ModalLqgF32,
        ModalLqgF32Configuration(mode_count=2, initial_coefficients=initial))
    description = algorithm_description(prepared)
    @test description.label == "modal-lqg-f32"
    @test getproperty.(description.ports, :name) ==
        (:residual, Symbol("applied-command"), Symbol("measurement-valid"), :command, :coefficients)
    @test algorithm_format(prepared, :coefficients).shape == (2, 11)
    @test algorithm_format(prepared, :coefficients).schema == MODAL_LQG_COEFFICIENTS_V1
    @test algorithm_format(prepared, "measurement-valid").element_type === Bool
    @test_throws ArgumentError prepare_algorithm(ModalLqgF32, ModalLqgF32Configuration(mode_count=0))
    @test_throws DimensionMismatch prepare_algorithm(ModalLqgF32,
        ModalLqgF32Configuration(mode_count=2, initial_coefficients=Float32[1]))

    residual, applied = Float32[6, 3], Float32[2, -2]
    valid, output = [true], fill(77f0, 2)
    fill!(initial, Inf32)
    @test process!(output, prepared, residual, applied, valid) === nothing
    @test output == Float32[-5, -2]
    @test modal_lqg_state(prepared.workspace) == Float32[5 2.5; 0.25 1]

    bank = prepared.plan
    before = copy(modal_lqg_state(prepared.workspace))
    invalid = copy(COEFFICIENTS)
    invalid[end] = NaN32
    @test_throws ArgumentError replace_parameter!(prepared, :coefficients, invalid)
    @test_throws DimensionMismatch replace_parameter!(prepared, :coefficients, permutedims(COEFFICIENTS))
    @test prepared.plan === bank
    @test modal_lqg_state(prepared.workspace) == before

    missing = fill(NaN32, 2)
    valid[1] = false
    @test process!(output, prepared, missing, missing, valid) === nothing
    @test output == Float32[-2.5, -0.25]
    @test modal_lqg_state(prepared.workspace) == Float32[2.5 0.625; -0.5 0.125]
    valid[1] = true
    retained = copy(modal_lqg_state(prepared.workspace))
    @test process!(output, prepared, residual, missing, valid) === ModalLqgNonFiniteInput
    @test output == Float32[-2.5, -0.25]
    @test modal_lqg_state(prepared.workspace) == retained

    replacement = copy(COEFFICIENTS)
    replacement[:, 9:10] .*= 2
    @test replace_parameter!(prepared, :coefficients, replacement) === prepared
    @test all(iszero, modal_lqg_state(prepared.workspace))
    fill!(replacement, NaN32)
    @test process!(output, prepared, residual, applied, valid) === nothing
    @test output == Float32[-10, -4]
    reset!(prepared)
    @test all(iszero, modal_lqg_state(prepared.workspace))
    step_bytes(output, prepared, residual, applied, valid)
    @test step_bytes(output, prepared, residual, applied, valid) == 0
    valid[1] = false
    @test step_bytes(output, prepared, missing, missing, valid) == 0
end

@testset "Direct modal LQG agrees with independent matrix recurrence" begin
    for T in (Float32, Float64), modes in (1, 17, 257)
        coefficients = T[
            COEFFICIENTS[mod1(mode, 2), coefficient] * (1 + (mode % 7) / 32)
            for mode in 1:modes, coefficient in 1:11
        ]
        plan = ModalLqgPlan(coefficients)
        workspace = ModalLqgWorkspace(plan)
        expected_state = zeros(T, modes, 2)
        output = zeros(T, modes)
        reacquire = false
        for frame in 1:25
            valid = frame % 3 != 0
            residual = valid ? T[sin(0.3 * frame + mode) for mode in 1:modes] : fill(T(NaN), modes)
            applied = valid ? T[0.3cos(0.2 * frame + mode) for mode in 1:modes] : fill(T(Inf), modes)
            @test process!(output, workspace, plan, residual, applied, valid) === output
            @test modal_lqg_state(workspace) ≈ expected_state
            for mode in 1:modes
                row = coefficients[mode, :]
                A = [row[1] row[2]; row[3] row[4]]
                prior = valid && reacquire ? zeros(T, 2) : A * expected_state[mode, :]
                posterior = if valid
                    prior + row[7:8] * (residual[mode] - row[11] * applied[mode] - dot(row[5:6], prior))
                else
                    prior
                end
                expected_state[mode, :] .= posterior
                @test output[mode] ≈ dot(row[9:10], posterior) atol=16eps(T)
            end
            commit!(workspace)
            @test modal_lqg_state(workspace) ≈ expected_state
            reacquire = !valid
        end
    end
end

@testset "Direct staging, overlapping views and complete rejection" begin
    plan = ModalLqgPlan(COEFFICIENTS)
    workspace = ModalLqgWorkspace(plan)
    storage = Float32[6, 3, 99]
    output, residual = view(storage, 2:3), view(storage, 1:2)
    applied = Float32[2, -2]
    @test process!(output, workspace, plan, residual, applied, true) === output
    @test output == Float32[-5, -2]
    discard!(workspace)
    commit!(workspace)
    @test all(iszero, modal_lqg_state(workspace))
    @test_throws ArgumentError process!(view(modal_lqg_state(workspace), :, 1),
        workspace, plan, residual, applied, true)

    coefficients = copy(COEFFICIENTS)
    coefficients[2, 10] = floatmax(Float32)
    overflow_plan = ModalLqgPlan(coefficients)
    restored_residual = Float32[6, 3]
    @test process!(output, workspace, overflow_plan, restored_residual, applied, true) === output
    commit!(workspace)
    before = copy(modal_lqg_state(workspace))
    previous_output = copy(output)
    restored_residual[2] = 12
    @test process!(output, workspace, overflow_plan, restored_residual, applied, true) === ModalLqgNonFiniteOutput
    commit!(workspace)
    @test modal_lqg_state(workspace) == before
    @test output == previous_output
    restored_residual[1] = Inf32
    @test process!(output, workspace, overflow_plan, restored_residual, applied, true) === ModalLqgNonFiniteInput
    @test output == previous_output
end

@testset "Reacquisition follows only successfully committed prediction" begin
    coefficients = reshape(Float32[0.5, 0, 0, 0.5, 1, 0, 0.5, 0, 1, 0, 0], 1, :)
    plan = ModalLqgPlan(coefficients)
    workspace = ModalLqgWorkspace(plan)
    output = zeros(Float32, 1)
    residual, applied = Float32[2], Float32[0]
    missing = Float32[NaN32]
    process!(output, workspace, plan, residual, applied, true)
    commit!(workspace)
    @test only(output) == 1f0

    process!(output, workspace, plan, missing, missing, false)
    @test only(output) == 0.5f0
    discard!(workspace)
    process!(output, workspace, plan, residual, applied, true)
    commit!(workspace)
    @test only(output) == 1.25f0

    process!(output, workspace, plan, missing, missing, false)
    commit!(workspace)
    @test only(output) == 0.625f0
    @test process!(output, workspace, plan, missing, applied, true) === ModalLqgNonFiniteInput
    commit!(workspace)
    @test only(output) == 0.625f0
    process!(output, workspace, plan, residual, applied, true)
    @test only(output) == 1f0
    discard!(workspace)
    residual[1] = 6f0
    process!(output, workspace, plan, residual, applied, true)
    commit!(workspace)
    @test only(output) == 3f0
    process!(output, workspace, plan, residual, applied, true)
    commit!(workspace)
    @test only(output) == 3.75f0
end

@testset "Reacquisition interrupts unstable periodic dropout" begin
    A = [0.72 -0.54; 0.54 0.72]
    H = [1 0]
    K = [0.5, -2.0]
    @test maximum(abs, eigvals(A)) < 1
    @test maximum(abs, eigvals((I - K * H) * A)) < 1
    @test maximum(abs, eigvals((I - K * H) * A^4)) > 1
    coefficients = reshape(Float32[0.72, -0.54, 0.54, 0.72, 1, 0, 0.5, -2, 1, 0, 0], 1, :)
    prepared = prepare_algorithm(ModalLqgF32,
        ModalLqgF32Configuration(mode_count=1, initial_coefficients=vec(coefficients)))
    out, residual, applied, valid = zeros(Float32, 1), ones(Float32, 1), zeros(Float32, 1), Bool[true]
    missing = Float32[NaN32]
    for _ in 1:100
        valid[1] = true
        @test process!(out, prepared, residual, applied, valid) === nothing
        @test modal_lqg_state(prepared.workspace) == Float32[0.5 -2]
        valid[1] = false
        for _ in 1:3
            @test process!(out, prepared, missing, missing, valid) === nothing
        end
        @test vec(modal_lqg_state(prepared.workspace)) ≈ A^3 * K
    end
    valid[1] = true
    step_bytes(out, prepared, residual, applied, valid)
    valid[1] = false
    process!(out, prepared, missing, missing, valid)
    valid[1] = true
    @test step_bytes(out, prepared, residual, applied, valid) == 0
end

end
