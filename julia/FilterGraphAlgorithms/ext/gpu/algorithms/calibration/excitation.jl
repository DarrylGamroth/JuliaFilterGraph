const DocrimeExcitation = Union{DocrimeExcitationF32,DocrimeBinaryExcitationF32}

@kernel function _calibration_excitation!(output, status, amplitudes, state, excite)
    index = @index(Global, Linear)
    if @inbounds iszero(status[1])
        draw_index = UInt64(index - 1)
        @inbounds output[index] = excite(eltype(output), amplitudes[index], state[1], draw_index)
    end
end

@kernel function _calibration_excitation_advance!(status, state, count)
    index = @index(Global, Linear)
    if index == 1 && @inbounds(iszero(status[1]))
        @inbounds state[1] = splitmix64_advance(state[1], count)
    end
end

# Keep one draw per lane until every candidate has passed validation.
# All lanes read the same initial state before lane one advances it.
@inline function _excitation_lane(output, amplitudes, seed, active, lane)
    value = zero(eltype(output))
    if active && lane <= length(output)
        value = _docrime_continuous_value(
            eltype(output), @inbounds(amplitudes[lane]), seed, UInt64(lane - 1),
        )
    end
    return value
end

@inline function _commit_excitation!(output, status, state, seed, failure, lane, value, valid)
    if valid
        if lane <= length(output)
            @inbounds output[lane] = value
        end
        if lane == 1
            @inbounds state[1] = splitmix64_advance(seed, UInt64(length(output)))
        end
    elseif lane == 1
        @inbounds status[1] = failure
    end
end

@kernel function _excitation_block!(output, status, amplitudes, state, failure)
    lane = @index(Local, Linear)
    invalid = @localmem Int32 (VALIDATION_WORKGROUP_SIZE,)
    @uniform active = @inbounds iszero(status[1])
    @uniform seed = @inbounds state[1]
    value = _excitation_lane(output, amplitudes, seed, active, lane)
    @inbounds invalid[lane] = Int32(!isfinite(value))
    @synchronize
    for stride in (128, 64, 32, 16, 8, 4, 2, 1)
        _reduce_validation!(invalid, Int(lane), stride)
        @synchronize
    end
    if active
        valid = @inbounds iszero(invalid[1])
        _commit_excitation!(output, status, state, seed, failure, lane, value, valid)
    end
end

capture_support(::Type{<:DocrimeExcitation}, ::DeviceType) = SupportsCapture()

function _prepare_calibration_excitation(
    ::DocrimeBinaryExcitationPlan, backend, compute!, output, status, amplitudes, state, node,
)
    excitation = () -> compute!(
        output, status, amplitudes, state, _docrime_binary_value; ndrange=length(output),
    )
    return excitation, ()
end

function _prepare_calibration_excitation(
    ::DocrimeExcitationPlan, backend, compute!, output, status, amplitudes, state, node,
)
    staged = similar(output)
    failures = _calibration_failures(node, DocrimeExcitationNonFiniteCalculation)
    validate = _validate_projection_values!(backend, VALIDATION_WORKGROUP_SIZE)
    publish = _identity_projection!(backend, PROJECTION_WORKGROUP_SIZE)
    excitation = function ()
        compute!(staged, status, amplitudes, state, _docrime_continuous_value; ndrange=length(output))
        _calibration_validate!(validate, status, staged, first(only(failures)))
        _calibration_publish!(publish, status, output, staged)
    end
    return excitation, failures
end

_excitation_kernel(device, backend) = _excitation_block!(backend, VALIDATION_WORKGROUP_SIZE)

function prepare_capture(
    ::CompleteTransition, device::DeviceType,
    prepared::PreparedAlgorithm{<:DocrimeExcitation},
    outputs::Tuple, inputs::Tuple, status, node::Int32, workgroups=nothing,
)
    backend = _calibration_bind(device, prepared, outputs, inputs, status)
    output = only(outputs)
    plan, workspace = prepared.plan, prepared.workspace
    FilterGraphAlgorithms._validate_docrime_execution(output, workspace, plan)
    amplitudes = _capture_array(device, plan.amplitudes)
    state = _capture_array(device, UInt64[workspace.committed_random_state])
    initial_state = workspace.initial_random_state
    if plan isa DocrimeExcitationPlan && length(output) <= VALIDATION_WORKGROUP_SIZE
        failures = _calibration_failures(node, DocrimeExcitationNonFiniteCalculation)
        code = first(only(failures))
        block! = _excitation_kernel(device, backend)
        submit = () -> block!(output, status, amplitudes, state, code;
            ndrange=VALIDATION_WORKGROUP_SIZE)
        return CalibrationTransition(submit, () -> fill!(state, initial_state), failures)
    end
    compute! = _calibration_excitation!(backend, PROJECTION_WORKGROUP_SIZE)
    excitation, failures = _prepare_calibration_excitation(
        plan, backend, compute!, output, status, amplitudes, state, node,
    )
    advance! = _calibration_excitation_advance!(backend, 1)
    enqueue = function ()
        excitation()
        advance!(status, state, UInt64(length(output)); ndrange=1)
        return nothing
    end
    return CalibrationTransition(enqueue, () -> fill!(state, initial_state), failures)
end
