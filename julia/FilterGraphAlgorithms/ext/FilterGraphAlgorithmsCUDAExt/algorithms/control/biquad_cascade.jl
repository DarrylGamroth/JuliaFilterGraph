const BIQUAD_BLOCK_LANES = 32

function _prepare_biquad_transition(::CUDA.CuDevice, backend, committed_state, input,
        ::Int32)
    # A small cascade fits in one warp and limits the state published by it.
    if length(input) <= BIQUAD_BLOCK_LANES &&
            length(committed_state) <= PROJECTION_WORKGROUP_SIZE
        return _biquad_transition!(backend, BIQUAD_BLOCK_LANES)
    end
    return nothing
end

@kernel unsafe_indices=true function _biquad_transition!(output, committed_state,
        candidate_state, candidate_output, coefficients, input, frame_status,
        input_failure, output_failure, ::Val{CheckInput}) where {CheckInput}
    lane = Int(@index(Local, Linear))
    status = @inbounds frame_status[1]
    active = iszero(status) && lane <= length(input)
    value = active ? @inbounds(input[lane]) : zero(eltype(input))
    input_failed = CheckInput && CUDA.sync_threads_or(active && !isfinite(value))
    output_failed = false
    if active && !input_failed
        value = _stage_biquad_mode!(candidate_state, committed_state, coefficients, value, lane)
        @inbounds candidate_output[lane] = value
        output_failed = !isfinite(value)
    end
    # All input and old state reads finish before any output or history write.
    # The shared decision also joins the initial status reads before publication.
    failed = CUDA.sync_threads_or(input_failed || output_failed)
    if iszero(status) && failed
        status = input_failed ? input_failure : output_failure
        if lane == 1
            @inbounds frame_status[1] = status
        end
    end
    for index in lane:BIQUAD_BLOCK_LANES:length(committed_state)
        _finish_biquad_element!(output, committed_state, candidate_state, candidate_output,
            index, status, input_failure, output_failure)
    end
end

function _enqueue_biquad!(captured::BiquadCascade, transition!)
    transition!(captured.output, captured.committed_state, captured.candidate_state,
        captured.candidate_output, captured.coefficients, captured.input,
        captured.frame_status, captured.input_failure, captured.output_failure,
        Val(!(captured.validate_input! isa _FiniteInput)); ndrange=BIQUAD_BLOCK_LANES)
    return nothing
end
