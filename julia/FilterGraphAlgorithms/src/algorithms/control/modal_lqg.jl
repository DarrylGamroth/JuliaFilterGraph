"""
    ModalLqgPlan(coefficients::AbstractMatrix)

Copy a finite coefficient bank for independent two-state modal estimators and
their signed command gains. Rows follow mode order and the eleven columns are
`a11, a12, a21, a22, h1, h2, k1, k2, l1, l2, g`. At least one mode is
required. Direct CPU plans accept Float32 and Float64. Treat the owned
coefficients as read-only.

Each frame predicts with `prior = A * previous_posterior`. With a valid
measurement, `innovation = (residual - g * applied_command) - H * prior` and
`posterior = prior + K * innovation`. Otherwise the posterior is the prior.
On the first valid tick after a committed predict-only tick, the prior is zero.
The command uses the supplied signs and is `L * posterior`. The applied
command must be the one associated with the measured exposure. The caller owns
that association, timing, and qualification of the supplied gains and model.
"""
struct ModalLqgPlan{T<:Union{Float32,Float64}} <: AbstractAlgorithmPlan
    coefficients::Matrix{T}

    function ModalLqgPlan(coefficients::AbstractMatrix{T}) where {T<:Union{Float32,Float64}}
        Base.require_one_based_indexing(coefficients)
        size(coefficients, 1) > 0 || throw(ArgumentError("modal LQG requires at least one mode"))
        size(coefficients, 2) == 11 ||
            throw(DimensionMismatch("modal LQG coefficients must have eleven columns"))
        owned = copyto!(Matrix{T}(undef, size(coefficients)), coefficients)
        all(isfinite, owned) || throw(ArgumentError("modal LQG coefficients must be finite"))
        return new{T}(owned)
    end
end

"""
    ModalLqgWorkspace(plan)

Allocate zero posterior state and scratch storage for staging an update. Give
each independently advancing controller its own workspace.
"""
mutable struct ModalLqgWorkspace{T<:Union{Float32,Float64}}
    committed_state::Matrix{T}
    candidate_state::Matrix{T}
    candidate_command::Vector{T}
    reacquire::Bool
    candidate_reacquire::Bool
    staged::Bool
end

function ModalLqgWorkspace(plan::ModalLqgPlan{T}) where {T}
    modes = size(plan.coefficients, 1)
    return ModalLqgWorkspace(zeros(T, modes, 2), zeros(T, modes, 2), zeros(T, modes),
        false, false, false)
end

"""
    modal_lqg_state(workspace::ModalLqgWorkspace)

Borrow the committed posterior in `(mode, state_component)` order. Treat the
returned matrix as read-only and copy it to retain a snapshot across updates.
"""
modal_lqg_state(workspace::ModalLqgWorkspace) = workspace.committed_state

function commit!(workspace::ModalLqgWorkspace)
    if workspace.staged
        workspace.committed_state, workspace.candidate_state =
            workspace.candidate_state, workspace.committed_state
        workspace.reacquire = workspace.candidate_reacquire
        workspace.staged = false
    end
    return workspace
end

function discard!(workspace::ModalLqgWorkspace)
    workspace.staged = false
    return workspace
end

function reset!(workspace::ModalLqgWorkspace)
    fill!(workspace.committed_state, zero(eltype(workspace.committed_state)))
    workspace.reacquire = false
    return discard!(workspace)
end

_plan_adopted!(workspace::ModalLqgWorkspace) = reset!(workspace)
recover!(workspace::ModalLqgWorkspace) = reset!(workspace)

"""Numerical rejection from a modal LQG update."""
@enum ModalLqgFailure::UInt8 begin
    ModalLqgNonFiniteInput = 1
    ModalLqgNonFiniteOutput = 2
end

@doc "Reject nonfinite residual or applied-command values on a measurement update." ModalLqgNonFiniteInput
@doc "Reject a nonfinite estimate or command from a modal LQG update." ModalLqgNonFiniteOutput

# Caller checks all extents before entering the CPU loop or launching a device
# kernel. The predict-only specialization does not load input vector contents.
@inline function _modal_lqg_step(coefficients, previous, residual, applied, mode,
    ::Val{Measure}, ::Val{Reacquire},
) where {Measure,Reacquire}
    @inbounds begin
        if Reacquire
            p1 = p2 = zero(eltype(coefficients))
        else
            x1, x2 = previous[mode, 1], previous[mode, 2]
            p1 = coefficients[mode, 1] * x1 + coefficients[mode, 2] * x2
            p2 = coefficients[mode, 3] * x1 + coefficients[mode, 4] * x2
        end
        inputs_finite = true
        if Measure
            value, applied_value = residual[mode], applied[mode]
            inputs_finite = isfinite(value) & isfinite(applied_value)
            predicted_measurement = coefficients[mode, 5] * p1 + coefficients[mode, 6] * p2
            innovation = (value - coefficients[mode, 11] * applied_value) - predicted_measurement
            p1 += coefficients[mode, 7] * innovation
            p2 += coefficients[mode, 8] * innovation
        end
        command = coefficients[mode, 9] * p1 + coefficients[mode, 10] * p2
    end
    return p1, p2, command, inputs_finite
end

@inline function _aliases_modal_lqg_storage(buffer, owned)
    coefficients, committed, candidate, staged_command = owned
    return Base.mightalias(buffer, coefficients) || Base.mightalias(buffer, committed) ||
        Base.mightalias(buffer, candidate) || Base.mightalias(buffer, staged_command)
end

function _validate_modal_lqg_storage(workspace, plan)
    coefficients = plan.coefficients
    modes = size(coefficients, 1)
    committed, candidate = workspace.committed_state, workspace.candidate_state
    staged_command = workspace.candidate_command
    size(committed) == size(candidate) == (modes, 2) && length(staged_command) == modes ||
        throw(DimensionMismatch("modal LQG workspace must match the coefficient mode count"))
    if Base.mightalias(coefficients, committed) || Base.mightalias(coefficients, candidate) ||
       Base.mightalias(committed, candidate) ||
       any(buffer -> Base.mightalias(staged_command, buffer), (coefficients, committed, candidate))
        throw(ArgumentError("modal LQG plan and workspace buffers overlap"))
    end
    return (coefficients, committed, candidate, staged_command)
end

function _validate_modal_lqg_buffers(command, workspace, plan, residual, applied)
    Base.require_one_based_indexing(command, residual, applied)
    modes = size(plan.coefficients, 1)
    length(command) == length(residual) == length(applied) == modes ||
        throw(DimensionMismatch("modal LQG vector lengths must match the coefficient mode count"))
    owned = _validate_modal_lqg_storage(workspace, plan)
    if _aliases_modal_lqg_storage(command, owned) || _aliases_modal_lqg_storage(residual, owned) ||
       _aliases_modal_lqg_storage(applied, owned)
        throw(ArgumentError("modal LQG input or output aliases plan or workspace storage"))
    end
    return nothing
end

function _stage_modal_lqg!(
    candidate, staged_command, coefficients, previous, residual, applied, measure::Val,
    reacquire::Val,
)
    inputs_finite, outputs_finite = true, true
    # Each lane reads and writes a separate mode. Validated ownership keeps all
    # writes disjoint from the inputs, and publication occurs after this loop.
    @inbounds @simd ivdep for mode in axes(coefficients, 1)
        p1, p2, command, finite = _modal_lqg_step(coefficients, previous, residual, applied, mode, measure, reacquire)
        candidate[mode, 1] = p1
        candidate[mode, 2] = p2
        staged_command[mode] = command
        inputs_finite &= finite
        outputs_finite &= isfinite(p1) & isfinite(p2) & isfinite(command)
    end
    inputs_finite || return ModalLqgNonFiniteInput
    outputs_finite || return ModalLqgNonFiniteOutput
    return nothing
end

function _process_modal_lqg!(
    command::AbstractVector{T}, workspace::ModalLqgWorkspace{T}, plan::ModalLqgPlan{T},
    residual::AbstractVector{T}, applied::AbstractVector{T}, valid::Bool,
) where {T}
    discard!(workspace)
    _validate_modal_lqg_buffers(command, workspace, plan, residual, applied)
    arguments = (workspace.candidate_state, workspace.candidate_command, plan.coefficients,
        workspace.committed_state, residual, applied)
    failure = if !valid
        _stage_modal_lqg!(arguments..., Val(false), Val(false))
    elseif workspace.reacquire
        _stage_modal_lqg!(arguments..., Val(true), Val(true))
    else
        _stage_modal_lqg!(arguments..., Val(true), Val(false))
    end
    isnothing(failure) || return failure
    copyto!(command, workspace.candidate_command)
    workspace.candidate_reacquire = !valid
    workspace.staged = true
    return nothing
end

_process_modal_lqg!(command, workspace::ModalLqgWorkspace, plan::ModalLqgPlan,
    residual, applied, valid::AbstractVector{Bool}) =
    _process_modal_lqg!(command, workspace, plan, residual, applied, only(valid))

"""
    process!(command, workspace::ModalLqgWorkspace, plan::ModalLqgPlan,
             residual, applied_command, measurement_valid::Bool)

Stage a full modal update and return the populated command on success.
Call [`commit!`](@ref) to adopt the staged posterior, or [`discard!`](@ref)
to abandon it. Either numerical failure preserves committed state and caller
output. The output can overlap the input vectors. Vectors must be one-based
with one element per mode, even during predict-only updates.
"""
function process!(
    command::AbstractVector{T}, workspace::ModalLqgWorkspace{T}, plan::ModalLqgPlan{T},
    residual::AbstractVector{T}, applied::AbstractVector{T}, measurement_valid::Bool,
) where {T}
    result = _process_modal_lqg!(command, workspace, plan, residual, applied, measurement_valid)
    return isnothing(result) ? command : result
end

"""
    ModalLqgF32

Float32 modal LQG declaration with residual, exposure-associated applied
command, and one frame-wide validity flag as inputs. The output command inherits
residual metadata. A complete `coefficients` Parameter update copies and
validates the whole bank before resetting the posterior at adoption. A failed
Parameter update preserves the current bank and posterior.
"""
@algorithm ModalLqgF32 begin
    label = "modal-lqg-f32"
    failure = ModalLqgFailure

    """
        ModalLqgF32Configuration(; mode_count, initial_coefficients=nothing)

    Declare the positive mode count. Optional construction coefficients are a
    flat Float32 vector in column-major order for a `(mode_count, 11)` bank.
    An omitted bank initializes to zero.
    """
    @configuration ModalLqgF32Configuration begin
        mode_count::Int => graph_rebuild
        (initial_coefficients::Union{Nothing,Vector{Float32}} = nothing) => construction
    end

    ports(configuration) = (
        input(:residual, Float32, (configuration.mode_count,), CONTROLLER_RESIDUAL_ERROR_V1),
        input(:applied_command, Float32, (configuration.mode_count,), APPLIED_MODAL_COMMAND_V1;
            name="applied-command"),
        input(:measurement_valid, Bool, (1,), MODAL_MEASUREMENT_VALID_V1; name="measurement-valid"),
        output(:command, Float32, (configuration.mode_count,), CONTROLLER_COMMAND_V1; metadata_from=:residual),
        parameter(:coefficients, Float32, (configuration.mode_count, 11), MODAL_LQG_COEFFICIENTS_V1;
            replace=(plan, values) -> ModalLqgPlan(values)),
    )

    prepare(configuration) = begin
        modes = configuration.mode_count
        0 < modes <= typemax(UInt32) ÷ (11 * sizeof(Float32)) ||
            throw(ArgumentError("modal LQG coefficient byte extent must be positive and fit UInt32"))
        initial = configuration.initial_coefficients
        coefficients = isnothing(initial) ? zeros(Float32, modes, 11) : reshape(initial, modes, 11)
        plan = ModalLqgPlan(coefficients)
        (plan=plan, workspace=ModalLqgWorkspace(plan))
    end

    process!(plan, workspace) = begin
        _process_modal_lqg!(command, workspace, plan, residual, applied_command, measurement_valid)
    end
end
