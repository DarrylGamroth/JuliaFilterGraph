# The block vote also separates all reads of the old seed and status
# from the single writer that advances the sequence or reports failure.
@kernel function _cuda_excitation_block!(output, status, amplitudes, state, failure)
    lane = @index(Local, Linear)
    @uniform active = @inbounds iszero(status[1])
    @uniform seed = @inbounds state[1]
    value = _excitation_lane(output, amplitudes, seed, active, lane)
    valid = CUDA.sync_threads_and(isfinite(value))
    if active
        _commit_excitation!(output, status, state, seed, failure, lane, value, valid)
    end
end

_excitation_kernel(::CUDA.CuDevice, backend) =
    _cuda_excitation_block!(backend, VALIDATION_WORKGROUP_SIZE)
