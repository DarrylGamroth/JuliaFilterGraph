struct _VectorCombinationBlock{K}
    transition!::K
    lanes::Int
end

function _prepare_vector_combination_output(device::CUDA.CuDevice, backend, extent, validate!)
    if extent <= 512
        lanes = extent <= PROJECTION_WORKGROUP_SIZE ? PROJECTION_WORKGROUP_SIZE : 512
        _require_capture_workgroup(device, lanes)
        return _VectorCombinationBlock(_vector_combination_block!(backend, lanes), lanes)
    end
    return _prepare_vector_combination_stages(device, backend, extent, validate!)
end

@kernel unsafe_indices=true function _vector_combination_block!(
        output, current_offset, left, right, left_scale, right_scale, frame_status,
        input_failure, output_failure, ::Val{CheckLeft}, ::Val{CheckRight}) where {CheckLeft, CheckRight}
    lane = Int(@index(Local, Linear))
    active = @inbounds iszero(frame_status[1]) && lane <= length(output)
    left_value = 0.0f0
    right_value = 0.0f0
    value = 0.0f0
    if active
        @inbounds begin
            left_value = left[lane]
            right_value = right[lane]
            value = _vector_combination_value(left_scale, left_value, right_scale, right_value)
        end
    end
    # All lanes finish reading before any store, even for an in-place sum.
    # A nonfinite input on any lane takes precedence over arithmetic overflow.
    bad_input = (CheckLeft || CheckRight) && CUDA.sync_threads_or(
        (CheckLeft && !isfinite(left_value)) || (CheckRight && !isfinite(right_value)))
    bad_output = CUDA.sync_threads_or(!isfinite(value))
    if bad_input || bad_output
        if lane == 1
            @inbounds frame_status[1] = bad_input ? input_failure : output_failure
        end
    elseif active
        @inbounds output[lane] = value
        if current_offset !== nothing
            @inbounds current_offset[lane] = right_value
        end
    end
end

function enqueue!(c::VectorCombination{<:Any,<:Any,<:Any,<:_VectorCombinationBlock})
    c.execution.transition!(c.output, c.current_offset, c.left, c.right, c.left_scale, c.right_scale,
        c.frame_status, c.input_failure, c.output_failure,
        Val(!(c.validate_left! isa _FiniteInput)), Val(!(c.validate_right! isa _FiniteInput));
        ndrange=c.execution.lanes)
    return nothing
end
