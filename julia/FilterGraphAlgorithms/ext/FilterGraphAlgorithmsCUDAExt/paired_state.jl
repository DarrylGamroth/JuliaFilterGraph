# These adapters already own disjoint old and candidate storage. Record the
# reverse direction once. Publication is the host's choice of the next graph.
struct _PendingCommand end
(::_PendingCommand)(args...; ndrange) = nothing

struct _PendingBiquad end

function _enqueue_biquad!(c::BiquadCascade, ::_PendingBiquad)
    k = c.kernels
    c.validate_input!(c.frame_status, c.input, c.input_failure;
        ndrange=VALIDATION_WORKGROUP_SIZE)
    # The whole frame is private until acceptance. Each lane reads and
    # writes its own mode, including when scratch reuse aliases the input.
    k.stage!(c.candidate_state, c.output, c.committed_state, c.coefficients,
        c.input, c.frame_status, k.candidate_failure; ndrange=length(c.input))
    if k.candidate_failure === nothing
        k.validate!(c.frame_status, c.output, c.output_failure;
            ndrange=VALIDATION_WORKGROUP_SIZE)
    end
    return nothing
end

function _paired_adapters(c::BiquadCascade)
    kernels = merge(c.kernels, (; transition! = _PendingBiquad()))
    build(old, next) = BiquadCascade(c.validate_input!, kernels, c.output, c.input,
        c.frame_status, c.coefficients, old, next, c.candidate_output,
        c.input_failure, c.output_failure)
    return (build(c.committed_state, c.candidate_state),
        build(c.candidate_state, c.committed_state))
end

function _paired_adapters(c::PdmCommand)
    build(old, next) = PdmCommand(c.validate_input!, c.candidate!, c.validate_output!,
        _PendingCommand(), c.reset!, c.demanded, c.constraint_feedback, c.frame_status,
        old, next, c.initial_current, c.requested, c.lower_limits, c.upper_limits,
        c.slew_limits, c.slew, c.input_failure, c.output_failure, c.execution)
    return (build(c.committed_current, c.candidate_current),
        build(c.candidate_current, c.committed_current))
end

function _paired_adapters(c::PyramidPupilImage)
    # The bounded two-launch mean always writes candidate_gain. Keeping the
    # accepted gain immutable also removes the need to snapshot it for pixels.
    c.validate! isa _BoundedPupil || return nothing
    c.mean! isa Union{_OrderedPupilMean,_ParallelPupilMean} || return nothing
    build(old, next) = PyramidPupilImage(c.mean!, c.pixels!,
        _BoundedPupil(old, c.validate!.bound), c.reset!, c.output, c.mean_output,
        c.frame_status, c.image, c.pupil_indices, c.selected_indices, old, next,
        c.mean_scale, c.input_failure, c.mean_failure, c.gain_failure, c.output_failure,
        c.minimum_mean_pupil_intensity, c.flux_failure)
    return (build(c.previous_gain, c.candidate_gain),
        build(c.candidate_gain, c.previous_gain))
end

function _paired_adapters(c::ClosedLoopCorrection, feedback)
    v = c.vectors
    other = similar(c.has_output)
    fill!(other, Int32(0))
    reverse = merge(v, (; committed_state=v.candidate_state,
        committed_output=v.candidate_output, candidate_state=v.committed_state,
        candidate_output=v.committed_output, constraint_feedback=feedback))
    build(vectors, old, next) = ClosedLoopCorrection(
        merge(c.kernels, (; next_has_output=next)), c.outputs, vectors, c.frame_status,
        old, c.projections, c.gain, c.pole, c.anti_windup_gain, c.hidden_mode_gain,
        c.closed_buffer, c.failures)
    return (build(v, c.has_output, other), build(reverse, other, c.has_output))
end

# The destination is disposable until the entire frame is accepted. CUDA
# producers can therefore vote failure atomically while writing it, even
# when a vector spans several blocks. Short vectors keep their block vote.
struct _PendingVector{K}
    candidate!::K
end

function _enqueue_vector_combination_output!(c::VectorCombination, plan::_PendingVector)
    plan.candidate!(c.output, c.left, c.right, c.left_scale, c.right_scale,
        c.frame_status, c.output_failure, c.current_offset; ndrange=length(c.output))
    return nothing
end

function _paired_vector(c::VectorCombination, destination)
    execution = c.execution
    if execution isa _VectorCombinationStages &&
            _candidate_failure_code(c.frame_status, c.output_failure,
                destination, c.left, c.right) !== nothing
        execution = _PendingVector(execution.candidate!)
    end
    return VectorCombination(c.validate_left!, c.validate_right!, execution,
        destination, c.current_offset, c.left, c.right, c.frame_status,
        c.left_scale, c.right_scale, c.input_failure, c.output_failure)
end
