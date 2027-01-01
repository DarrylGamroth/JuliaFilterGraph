import FilterGraphAlgorithms: CorrectorAllocationF32, CorrectorAllocationNonFiniteInput,
    CorrectorAllocationNonFiniteOutput, _pdm_current

import FilterGraphAlgorithms: _corrector_term

function _capture_corrector_map(device, matrix, rows)
    dense = _capture_array(device, matrix)
    return isnothing(rows) ? dense : (; dense, terms=_capture_array(device, rows.terms))
end

@inline function _corrector_device_dot(map::NamedTuple, input, row, value, subtract)
    column, weight = @inbounds map.terms[row]
    return _corrector_term(map.dense, input, row, column, weight, value, subtract)
end

# A lane owns a complete row. Issue independent loads in groups while
# keeping the same left-to-right FMA chain as the CPU, including the tail.
@inline function _corrector_device_dot(matrix, input, row, value, subtract)
    column = 1
    @inbounds while column + 7 <= size(matrix, 2)
        for k in 0:7
            weight = matrix[row, column + k]
            value = fma(subtract ? -weight : weight, input[column + k], value)
        end
        column += 8
    end
    @inbounds while column <= size(matrix, 2)
        weight = matrix[row, column]
        value = fma(subtract ? -weight : weight, input[column], value)
        column += 1
    end
    return value
end

@inline function _corrector_residual!(row, output, status, matrix, input, previous, failure)
    if _candidate_active(status, failure)
        value = _corrector_device_dot(matrix, input, row, @inbounds(previous[row]), true)
        @inbounds output[row] = value
        _check_candidate!(status, failure, value)
    end
end

@inline function _stage_corrector_command!(i, commanded, candidate_current, status,
        matrix, residual, candidate_filter, filter_state, coefficients,
        held, current, counter, lower, upper, slew, slew_limits, failure)
    if _candidate_active(status, failure)
        @inbounds begin
            projection = _corrector_device_dot(matrix, residual, i, 0f0, false)
            # Advance the cascade on held ticks too. Encode every failure in
            # the candidate command for validation before residual subtraction.
            requested = _stage_biquad_mode!(candidate_filter, filter_state,
                coefficients, projection, i)
            if !(isfinite(projection) && isfinite(requested))
                commanded[i] = NaN32
            elseif iszero(counter[1])
                target = clamp(requested, lower[i], upper[i])
                limit = slew_limits === nothing ? 0f0 : slew_limits[i]
                next = _pdm_current(slew, current[i], target, limit)
                candidate_current[i] = next
                value = clamp(next, lower[i], upper[i])
                commanded[i] = isfinite(next) && isfinite(requested - value) ? value : NaN32
            else
                commanded[i] = held[i]
                candidate_current[i] = current[i]
            end
            _check_candidate!(status, failure, commanded[i])
        end
    end
end

@inline function _finish_corrector_stage!(i, commands, held, status, commanded, offset,
        filter_state, candidate_filter, current, candidate_current, counter, period, feedback, residual)
    if @inbounds iszero(status[1])
        if feedback !== nothing && i <= length(feedback)
            @inbounds feedback[i] = residual[i]
        end
        if i <= length(filter_state)
            @inbounds filter_state[i] = candidate_filter[i]
        end
        if i <= length(held)
            @inbounds begin
                value = commanded[i]
                held[i] = value
                current[i] = candidate_current[i]
                commands[offset + i] = value
            end
        end
        if i == 1
            @inbounds counter[1] = counter[1] == period - 1 ? 0 : counter[1] + 1
        end
    end
end

@kernel function _request_corrector!(commanded, args)
    _stage_corrector_command!(@index(Global, Linear), commanded, args...)
end

@kernel function _realize_corrector!(residual, args)
    _corrector_residual!(@index(Global, Linear), residual, args...)
end

@kernel function _commit_corrector!(commands, args)
    _finish_corrector_stage!(@index(Global, Linear), commands, args...)
end

# When a single workgroup owns both coordinate spaces, barriers can
# replace the two kernel boundaries. No lane commits before the final vote.
@kernel unsafe_indices=true function _corrector_block!(commanded, residual, commands,
        request, realize, commit, extent, demand, status, input_failure)
    if @index(Local, Linear) <= length(demand)
        value = @inbounds demand[@index(Local, Linear)]
        _check_candidate!(status, input_failure, value)
    end
    @synchronize
    if @index(Local, Linear) <= length(commanded)
        _stage_corrector_command!(@index(Local, Linear), commanded, request...)
    end
    @synchronize
    if @index(Local, Linear) <= length(residual)
        _corrector_residual!(@index(Local, Linear), residual, realize...)
    end
    @synchronize
    for i in @index(Local, Linear):PROJECTION_WORKGROUP_SIZE:extent
        _finish_corrector_stage!(i, commands, commit...)
    end
end

# Reuse the committed slew value on held ticks. Keep the command in candidate
# storage until the final residual of every stage has passed validation.
function _prepare_corrector_stage(device, stage, workspace, commands, residual, status,
        offset, output_failure, previous, feedback, input_failure)
    held = _capture_array(device, workspace.held)
    commanded = similar(held)
    filter_state = _capture_array(device, workspace.filter.committed_state)
    candidate_filter = similar(filter_state)
    current = _capture_array(device, workspace.conditioner.committed_current)
    candidate_current = similar(current)
    counter = _capture_array(device, [workspace.counter])
    initial_current = _capture_array(device, workspace.conditioner.initial_current)
    limits = stage.conditioner.slew_limits
    slew_limits = limits === nothing ? nothing : _capture_array(device, limits)
    lower = _capture_array(device, stage.conditioner.lower_limits)
    upper = _capture_array(device, stage.conditioner.upper_limits)
    to_command = _capture_corrector_map(device, stage.to_command, stage.command_rows)
    to_controller = _capture_corrector_map(device, stage.to_controller, stage.realization_rows)
    coefficients = _capture_array(device, stage.filter.coefficients)
    n = length(commanded)
    failure = _candidate_failure_code(status, output_failure, previous, commanded, residual)
    request_args = (candidate_current, status, to_command, previous, candidate_filter,
        filter_state, coefficients, held, current, counter, lower, upper,
        stage.conditioner.slew, slew_limits, failure)
    realize_args = (status, to_controller, commanded, previous, failure)
    commit_args = (held, status, commanded, offset, filter_state, candidate_filter, current,
        candidate_current, counter, stage.update_period, feedback, residual)
    extent = isnothing(feedback) ? length(filter_state) : max(length(filter_state), length(feedback))
    state = ((held, nothing), (filter_state, nothing), (current, initial_current), (counter, nothing))
    if !isnothing(failure) && n == length(commands) &&
            max(n, length(residual)) <= PROJECTION_WORKGROUP_SIZE
        block = _control_kernel(_corrector_block!, (commanded, residual, commands,
            request_args, realize_args, commit_args, extent, previous, status, input_failure),
            PROJECTION_WORKGROUP_SIZE)
        return (block,), (), state
    end
    request = _control_kernel(_request_corrector!, (commanded, request_args), n)
    realize = _control_kernel(_realize_corrector!, (residual, realize_args), length(residual))
    stage_kernels = if isnothing(failure)
        (request, _control_validate(status, commanded, output_failure),
            realize, _control_validate(status, residual, output_failure))
    else
        (request, realize)
    end
    finish_kernels = (_control_kernel(_commit_corrector!, (commands, commit_args), extent),)
    if iszero(offset)
        stage_kernels = (_control_validate(status, previous, input_failure), stage_kernels...)
    end
    return stage_kernels, finish_kernels, state
end

capture_support(::Type{CorrectorAllocationF32}, ::DeviceType) = SupportsCapture()

function prepare_capture(::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{CorrectorAllocationF32},
        outputs::Tuple, inputs::Tuple, status, node_index::Int32)
    _check_control_capture(device, prepared, outputs, inputs, status)
    commands, feedback = outputs
    demand = only(inputs)
    FilterGraphAlgorithms._validate_corrector_buffers(commands, feedback, prepared.workspace, prepared.plan, demand)
    residual = similar(feedback)
    failures = _control_failures(node_index, (CorrectorAllocationNonFiniteInput,
        CorrectorAllocationNonFiniteOutput))
    input_failure, output_failure = map(first, failures)
    kernels = ()
    finish = ()
    state = ()
    offset = 0
    for (stage, workspace) in zip(prepared.plan.stages, prepared.workspace.stages)
        # Seed the first stage from demand. Its commit publishes the final
        # residual only after every stage has validated its candidates.
        previous = iszero(offset) ? demand : residual
        publish = iszero(offset) ? feedback : nothing
        stage_kernels, finish_kernels, stage_state = _prepare_corrector_stage(device,
            stage, workspace, commands, residual, status, offset, output_failure,
            previous, publish, input_failure)
        kernels = (kernels..., stage_kernels...)
        finish = (finish..., finish_kernels...)
        state = (state..., stage_state...)
        offset += length(workspace.held)
    end
    return ControlCapture((kernels..., finish...), failures, state)
end
