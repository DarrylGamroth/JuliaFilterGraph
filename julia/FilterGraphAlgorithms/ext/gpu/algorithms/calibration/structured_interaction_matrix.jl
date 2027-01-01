const StructuredCalibration = Union{ZonalInteractionMatrixF32,HadamardInteractionMatrixF32}

@kernel function _zonal_coefficients!(staged, status, responses, scales, failure)
    lane = @index(Local, Linear)
    group = @index(Group, Linear)
    tile = @localmem Float32 (16, 16)
    x, y = (lane - 1) % 16, (lane - 1) ÷ 16
    width = cld(length(scales), 16)
    col = (group - 1) % width * 16 + 1
    row = (group - 1) ÷ width * 16 + 1
    # Read adjacent push/pull pairs and transpose within the workgroup.
    # XOR permutes each row to avoid strided shared-memory bank conflicts.
    value = 0f0
    if col + x <= length(scales) && row + y <= size(staged, 1) &&
            _candidate_active(status, failure)
        push = 2 * (col + x) - 1
        @inbounds difference = responses[push, row + y] - responses[push + 1, row + y]
        @inbounds value = difference * scales[col + x]
        _check_candidate!(status, failure, value)
    end
    @inbounds tile[1 + xor(x, y), 1 + y] = value
    @synchronize
    if col + y <= length(scales) && row + x <= size(staged, 1)
        @inbounds staged[row + x, col + y] = tile[1 + xor(x, y), 1 + x]
    end
end

# One workgroup per measurement. Each stage owns disjoint pairs, including
# for transforms larger than the workgroup. DC and padding stay private.
@kernel function _hadamard_coefficients!(staged, status, responses, scales, values, failure)
    lane = @index(Local, Linear)
    measurement = @index(Group, Linear)
    @uniform order = size(responses, 1) ÷ 2
    @uniform lanes = prod(@groupsize())
    tile = @localmem Float32 (VALIDATION_WORKGROUP_SIZE,)
    scratch = isnothing(values) ? tile : values
    offset = isnothing(values) ? 0 : (measurement - 1) * order
    # Another group can report failure while this one starts. Keep all
    # barriers unconditional and initialize every lane even on rejection.
    active = _candidate_active(status, failure)
    @inbounds for pattern in lane:lanes:order
        scratch[offset + pattern] = active ?
            responses[2pattern - 1, measurement] - responses[2pattern, measurement] : 0f0
    end
    @synchronize
    for stage in 0:(trailing_zeros(order) - 1)
        stride = 1 << stage
        @inbounds for pair in (lane - 1):lanes:(order ÷ 2 - 1)
            low = offset + 1 + pair + (pair & -stride)
            high = low + stride
            a, b = scratch[low], scratch[high]
            scratch[low], scratch[high] = a + b, a - b
        end
        @synchronize
    end
    @inbounds for column in lane:lanes:length(scales)
        value = scratch[offset + column + 1] * scales[column]
        staged[measurement, column] = value
        _check_candidate!(status, failure, value)
    end
end

capture_support(::Type{<:StructuredCalibration}, ::DeviceType) = SupportsCapture()

function _prepare_decode(backend, ::ZonalInteractionMatrixPlan, staged, status, responses, scales, failure)
    estimate! = _zonal_coefficients!(backend, 256)
    ndrange = 256 * cld(size(staged, 1), 16) * cld(size(staged, 2), 16)
    return () -> estimate!(staged, status, responses, scales, failure; ndrange)
end

function _prepare_decode(backend, plan::HadamardInteractionMatrixPlan, staged, status, responses, scales, failure)
    # The calibration binding already checks this much local memory.
    values = plan.order <= VALIDATION_WORKGROUP_SIZE ? nothing :
        similar(responses, plan.order, plan.measurement_count)
    lanes = min(PROJECTION_WORKGROUP_SIZE, plan.order ÷ 2)
    transform! = _hadamard_coefficients!(backend, lanes)
    return () -> transform!(staged, status, responses, scales, values, failure; ndrange=lanes * plan.measurement_count)
end

function prepare_capture(
    ::CompleteTransition, device::DeviceType,
    prepared::PreparedAlgorithm{<:StructuredCalibration},
    outputs::Tuple, inputs::Tuple, status, node::Int32, workgroups=nothing,
)
    backend = _calibration_bind(device, prepared, outputs, inputs, status)
    output, responses = only(outputs), only(inputs)
    staged = similar(output)
    scales = _capture_array(device, prepared.plan.calibration_plan.reciprocal_scales)
    validate = _validate_projection_values!(backend, VALIDATION_WORKGROUP_SIZE)
    publish = _identity_projection!(backend, PROJECTION_WORKGROUP_SIZE)
    failures = _calibration_failures(node, StructuredNonFiniteResponse, StructuredNonFiniteCalculation)
    failure = _candidate_failure_code(status, first(failures[2]), responses, staged, scales)
    decode! = _prepare_decode(backend, prepared.plan, staged, status, responses, scales, failure)
    enqueue = function ()
        _calibration_validate!(validate, status, responses, first(failures[1]))
        decode!()
        isnothing(failure) && _calibration_validate!(validate, status, staged, first(failures[2]))
        _calibration_publish!(publish, status, output, staged)
    end
    return CalibrationTransition(enqueue, () -> nothing, failures)
end
