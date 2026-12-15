# The active offset is exactly zero, so no addition can fail and signed
# zero is preserved. A single vote covers all active coordinates.
@kernel unsafe_indices=true function _zero_shape!(output, current, requested, offset,
        status, input_failure)
    lane = @index(Local, Linear)
    x = lane <= length(requested) ? @inbounds(requested[lane]) : 0f0
    lane <= length(output) && @inbounds(output[lane] = x)
    lane <= length(current) && @inbounds(current[lane] = offset[lane])
    invalid = CUDA.sync_threads_or(!isfinite(x))
    lane == 1 && @inbounds(status[1] = invalid ? input_failure : Int32(0))
end

function _enqueue_zero_shape!(c)
    lanes = nextpow(2, max(length(c.requested), length(c.current_offset)))
    launch! = _zero_shape!(KernelAbstractions.get_backend(c.requested), lanes)
    launch!(c.output, c.current_offset, c.requested, c.shape_offset, c.frame_status,
        c.input_failure; ndrange=lanes)
    return nothing
end

# One selected actuator has at most one nonzero product per completion
# row. Preparation and staging prove every nonzero product is normal.
@kernel unsafe_indices=true function _shape_column!(output, current, offset, status,
        packed, physical, matrix, roles, codes)
    lane = @index(Local, Linear)
    @inbounds begin
        column = Int32(packed[1]) + Int32(1)
        value = packed[2]
        lane == 1 && (status[1] = Int32(0))
        lane <= length(output) && (output[lane] = lane == column ? value : 0f0)
        lane <= length(current) && (current[lane] = offset[lane])
        if lane <= length(physical)
            physical[lane] = fma(matrix[column, lane], value, 0f0)
            roles[lane] = codes[lane]
        end
    end
end

function _enqueue_shape_column!(c, mirror, packed)
    lanes = nextpow(2, max(length(c.requested), length(c.current_offset), length(mirror.output)))
    launch! = _shape_column!(KernelAbstractions.get_backend(c.requested), lanes)
    launch!(c.output, c.current_offset, c.shape_offset, c.frame_status, packed,
        mirror.output, mirror.complete_vdm.matrix, mirror.role_output,
        mirror.correction_roles; ndrange=lanes)
    return nothing
end
