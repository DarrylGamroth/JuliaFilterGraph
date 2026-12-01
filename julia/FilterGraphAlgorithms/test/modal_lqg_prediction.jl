module ModalLqgPredictionTests

using FilterGraphAlgorithms, LinearAlgebra, Test
using FilterGraphAlgorithms: ModalLqgPrediction, predict_modal_lqg_command!, commit!, process!

const BANK = [
    0.75 -0.25 0.25 0.75 1 0 0.5 -0.2 -1 0.3 1
    0.5 0.5 -0.5 0.5 0 1 0.3 0.7 0.3 -1 0.8
]

function reference_command(coefficients, posterior, periods)
    return map(axes(posterior, 1)) do i
        z = log(complex(Float64(coefficients[i, 1]), Float64(coefficients[i, 3])))
        generator = [real(z) -imag(z); imag(z) real(z)]
        dot(coefficients[i, 9:10], exp(periods * generator) * posterior[i, :])
    end
end

projection_bytes(args...) = @allocated predict_modal_lqg_command!(args...)

@testset "Application projection of the committed modal posterior" begin
    for T in (Float32, Float64)
        coefficients = T.(repeat(BANK, 9, 1)[1:17, :])
        plan = ModalLqgPlan(coefficients)
        workspace = ModalLqgWorkspace(plan)
        prediction = ModalLqgPrediction(plan; model_period_ns=200, max_horizon_ns=400)
        ordinary, command = zeros(T, 17), zeros(T, 17)
        residual, applied = T.(1:17), T.(17:-1:1) ./ 13
        for valid in (true, false, true, true)
            @test process!(ordinary, workspace, plan, residual, applied, valid) === ordinary
            commit!(workspace)
            posterior = modal_lqg_state(workspace)
            snapshot = copy(posterior)
            reacquire = workspace.reacquire

            @test predict_modal_lqg_command!(command, prediction, posterior, 1000, 1000, 1000) == :projected
            @test isequal(command, ordinary)
            @test predict_modal_lqg_command!(command, prediction, posterior, 1000, 1010, 1075) == :projected
            @test command ≈ reference_command(coefficients, snapshot, 0.375) rtol=8eps(T)
            first_projection = copy(command)
            @test predict_modal_lqg_command!(command, prediction, posterior, 1000, 1020, 1200) == :projected
            expected = map(axes(snapshot, 1)) do i
                A = [coefficients[i, 1] coefficients[i, 2]; coefficients[i, 3] coefficients[i, 4]]
                dot(coefficients[i, 9:10], A * snapshot[i, :])
            end
            @test command ≈ expected rtol=8eps(T)
            @test predict_modal_lqg_command!(command, prediction, posterior, 1000, 1030, 1075) == :projected
            @test isequal(command, first_projection)
            @test isequal(posterior, snapshot)
            @test workspace.reacquire == reacquire
        end

        for application_ns in (1000, 1100, 1400)
            args = (command, prediction, modal_lqg_state(workspace), 1000, 1000, application_ns)
            projection_bytes(args...)
            @test projection_bytes(args...) == 0
        end
    end
end

@testset "Timestamp and calibration limits" begin
    plan = ModalLqgPlan(BANK)
    prediction = ModalLqgPrediction(plan; model_period_ns=1, max_horizon_ns=4)
    command = zeros(2)
    posterior = [1.0 2.0; 3.0 4.0]
    for (timestamps, status) in (
        ((-1, 0, 0), :invalid_time), ((0, 0, -1), :invalid_time),
        ((5, 4, 10), :invalid_time), ((0, 1, Int128(typemax(UInt64)) + 1), :invalid_time),
        ((2, 4, 3), :stale), ((2, 3, 7), :out_of_range),
    )
        @test predict_modal_lqg_command!(command, prediction, posterior, timestamps...) == status
        @test iszero(command)
    end
    last_ns = typemax(UInt64)
    @test predict_modal_lqg_command!(command, prediction, posterior, last_ns - 1, last_ns, last_ns) == :projected
    @test command ≈ reference_command(BANK, posterior, 1)
    @test predict_modal_lqg_command!(command, prediction, posterior, 0, 4, 4) == :projected
    @test command ≈ reference_command(BANK, posterior, 4)
    @test_throws ArgumentError ModalLqgPrediction(plan; model_period_ns=0, max_horizon_ns=4)
    @test_throws ArgumentError ModalLqgPrediction(plan; model_period_ns=1, max_horizon_ns=-1)
    for rotation in ([1.1 0 0 1.1], [-1 0 0 -1], [0 0 0 0], [0.75 -0.25 0.25 0.5])
        invalid = copy(BANK)
        invalid[1:1, 1:4] .= rotation
        @test_throws ArgumentError ModalLqgPrediction(ModalLqgPlan(invalid); model_period_ns=1, max_horizon_ns=4)
    end
    invalid = copy(posterior)
    invalid[2, 2] = Inf
    @test predict_modal_lqg_command!(command, prediction, invalid, 0, 1, 1) == :nonfinite
    @test_throws DimensionMismatch predict_modal_lqg_command!(command, prediction, posterior[:, 1:1], 0, 1, 1)
    @test_throws ArgumentError predict_modal_lqg_command!(view(posterior, :, 2), prediction, posterior, 0, 1, 1)
end

struct OffsetModalArray{T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
    array::A
    offset::NTuple{N,Int}
end
Base.size(a::OffsetModalArray) = size(a.array)
Base.axes(a::OffsetModalArray) = map(axes(a.array), a.offset) do axis, offset
    Base.IdentityUnitRange((first(axis) + offset):(last(axis) + offset))
end
Base.getindex(a::OffsetModalArray{T,N}, indices::Vararg{Int,N}) where {T,N} =
    a.array[map(-, indices, a.offset)...]
Base.setindex!(a::OffsetModalArray{T,N}, value, indices::Vararg{Int,N}) where {T,N} =
    setindex!(a.array, value, map(-, indices, a.offset)...)
Base.dataids(a::OffsetModalArray) = Base.dataids(a.array)

@testset "Offset and strided projection buffers" begin
    plan = ModalLqgPlan(BANK)
    prediction = ModalLqgPrediction(plan; model_period_ns=2, max_horizon_ns=4)
    values = [1.0 2.0; -3.0 4.0]
    state = zeros(4, 2)
    posterior = view(state, 2:2:4, :)
    posterior .= values
    storage = fill(999.0, 4)
    command = view(storage, 1:2:3)
    expected = reference_command(BANK, values, 0.5)
    @test predict_modal_lqg_command!(command, prediction, posterior, 0, 1, 1) == :projected
    @test command ≈ expected
    @test storage[2:2:4] == [999, 999]
    shifted_command = OffsetModalArray(command, (-3,))
    shifted_state = OffsetModalArray(posterior, (-3, 6))
    @test predict_modal_lqg_command!(shifted_command, prediction, shifted_state, 0, 1, 1) == :projected
    @test command ≈ expected
    @test_throws DimensionMismatch predict_modal_lqg_command!(command, prediction, shifted_state, 0, 1, 1)
end

end
