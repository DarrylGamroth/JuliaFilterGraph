import FilterGraphAlgorithms: PseudoOpenLoopReconstructionF32, PseudoOpenLoopNonFiniteResidualMeasurements,
    PseudoOpenLoopNonFiniteCorrectorShape, PseudoOpenLoopNonFiniteOutput

capture_support(::Type{PseudoOpenLoopReconstructionF32}, ::DeviceType) = SupportsCapture()

_pseudo_open_loop_lanes(device, rows) = PROJECTION_WORKGROUP_SIZE

# Keep the three dot products independent. Combining the residual only
# after each dot preserves the original rounding and failure precedence.
@kernel function _pseudo_open_loop_measurements!(output, status, interaction, shape, residual)
    i = @index(Global, Linear)
    if @inbounds iszero(status[1])
        predicted = _projection_row(interaction, shape, i, 0f0)
        @inbounds output[i] = residual[i] + predicted
    end
end

@kernel function _pseudo_open_loop_error!(output, status, reconstructor, measurements, mapping, shape)
    i = @index(Global, Linear)
    if @inbounds iszero(status[1])
        estimate = _projection_row(reconstructor, measurements, i, 0f0)
        correction = _projection_row(mapping, shape, i, 0f0)
        @inbounds output[i] = estimate - correction
    end
end

# Validate both staging buffers before publishing either port.
@kernel function _publish_pseudo_open_loop!(measurements, status, error, staged, staged_error)
    i = @index(Global, Linear)
    if @inbounds iszero(status[1])
        @inbounds begin
            i <= length(measurements) && (measurements[i] = staged[i])
            i <= length(error) && (error[i] = staged_error[i])
        end
    end
end

function prepare_capture(::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{PseudoOpenLoopReconstructionF32},
        outputs::Tuple, inputs::Tuple, status, node_index::Int32)
    _check_control_capture(device, prepared, outputs, inputs, status; input_overlap=:all)
    plan = prepared.plan
    measurements, residual_error = outputs
    residual, corrector = inputs
    staged_measurements = similar(measurements)
    staged_error = similar(residual_error)
    failures = _control_failures(node_index, (PseudoOpenLoopNonFiniteResidualMeasurements,
        PseudoOpenLoopNonFiniteCorrectorShape, PseudoOpenLoopNonFiniteOutput))
    residual_failure, corrector_failure, output_failure = map(first, failures)
    kernels = (
        _control_validate(status, residual, residual_failure),
        _control_validate(status, corrector, corrector_failure),
        _control_kernel(_pseudo_open_loop_measurements!,
            (staged_measurements, status, _capture_array(device, plan.interaction_matrix),
             corrector, residual), length(staged_measurements);
            lanes=_pseudo_open_loop_lanes(device, length(staged_measurements))),
        _control_validate(status, staged_measurements, output_failure),
        _control_kernel(_pseudo_open_loop_error!,
            (staged_error, status, _capture_array(device, plan.reconstructor), staged_measurements,
             _capture_array(device, plan.corrector_to_error), corrector), length(staged_error);
            lanes=_pseudo_open_loop_lanes(device, length(staged_error))),
        _control_validate(status, staged_error, output_failure),
        _control_kernel(_publish_pseudo_open_loop!,
            (measurements, status, residual_error, staged_measurements, staged_error),
            max(length(measurements), length(residual_error))),
    )
    return ControlCapture(kernels, failures)
end
