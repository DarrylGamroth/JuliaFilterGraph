import FilterGraphAlgorithms: PdmStrokeOptimizationF32, PdmStrokeOptimizationNonFiniteInput,
    PdmStrokeOptimizationNonFiniteOutput

capture_support(::Type{PdmStrokeOptimizationF32}, ::DeviceType) = SupportsCapture()

function prepare_capture(::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{PdmStrokeOptimizationF32},
        outputs::Tuple, inputs::Tuple, status, node_index::Int32)
    _check_control_capture(device, prepared, outputs, inputs, status; input_overlap=:all)
    plan = prepared.plan
    output, requested = only(outputs), only(inputs)
    centered = similar(output)
    coefficients = _capture_zeros(device, Float32, plan.null_mode_count)
    preferred = _capture_array(device, plan.preferred_command)
    failures = _control_failures(node_index, (PdmStrokeOptimizationNonFiniteInput,
        PdmStrokeOptimizationNonFiniteOutput))
    input_failure, output_failure = map(first, failures)
    lanes = 32
    _require_capture_workgroup(device, lanes; shared_memory=lanes * sizeof(Float64))
    backend = KernelAbstractions.get_backend(output)
    to_modes = _capture_array(device, permutedims(plan.command_to_null_modes))
    project_modes = CapturedKernel(
        _transposed_projection!(backend, (lanes, 1)),
        (coefficients, status, to_modes, centered, Val(lanes), Val(Float64)),
        (lanes, length(coefficients)),
    )
    kernels = (
        _control_validate(status, requested, input_failure),
        _control_combine(centered, status, requested, preferred, -),
        _control_validate(status, centered, output_failure),
        project_modes,
        _control_validate(status, coefficients, output_failure),
        _control_projection(device, centered, status, plan.null_modes_to_command, coefficients),
        _control_combine(centered, status, requested, centered, -),
        _control_validate(status, centered, output_failure),
        _control_copy(output, status, centered),
    )
    return ControlCapture(kernels, failures)
end
