# A lane owns the same history entries during validation and publication.
# Larger ranks win, so bad inputs take precedence over arithmetic overflow.
@inline function _difference_failure(lane, input, history, primed, rank)
    failure = Int32(0)
    @inbounds for i in lane:VALIDATION_WORKGROUP_SIZE:length(input)
        value = input[i]
        isfinite(value) || return rank
        if primed && !isfinite(value - history[i])
            failure = Int32(1)
        end
    end
    return failure
end

@inline function _commit_difference!(lane, output, input, history, primed)
    @inbounds for i in lane:VALIDATION_WORKGROUP_SIZE:length(input)
        value = input[i]
        output[i] = primed ? value - history[i] : zero(value)
        history[i] = value
    end
    return nothing
end

@kernel function _matched_difference_block!(outputs, inputs, histories, primed, status, codes)
    lane = @index(Local, Linear)
    ranks = @localmem Int32 (VALIDATION_WORKGROUP_SIZE,)
    @uniform valid = @inbounds iszero(status[1])
    @uniform ready = @inbounds primed[1]
    rank = Int32(0)
    if valid
        rank = max(
            _difference_failure(Int(lane), inputs[1], histories[1], ready, Int32(3)),
            _difference_failure(Int(lane), inputs[2], histories[2], ready, Int32(2)),
        )
    end
    @inbounds ranks[lane] = rank
    @synchronize
    _reduce_validation!(ranks, Int(lane), 128)
    @synchronize
    _reduce_validation!(ranks, Int(lane), 64)
    @synchronize
    _reduce_validation!(ranks, Int(lane), 32)
    @synchronize
    _reduce_validation!(ranks, Int(lane), 16)
    @synchronize
    _reduce_validation!(ranks, Int(lane), 8)
    @synchronize
    _reduce_validation!(ranks, Int(lane), 4)
    @synchronize
    _reduce_validation!(ranks, Int(lane), 2)
    @synchronize
    _reduce_validation!(ranks, Int(lane), 1)
    @synchronize

    if valid && @inbounds(iszero(ranks[1]))
        _commit_difference!(Int(lane), outputs[1], inputs[1], histories[1], ready)
        _commit_difference!(Int(lane), outputs[2], inputs[2], histories[2], ready)
    end
    if valid && lane == 1
        @inbounds if iszero(ranks[1])
            outputs[3][1] = ready
            primed[1] = true
        else
            status[1] = codes[4 - ranks[1]]
        end
    end
end

@kernel function _calibration_difference!(difference, candidate, status, history, primed, input)
    index = @index(Global, Linear)
    if @inbounds iszero(status[1])
        @inbounds begin
            value = input[index]
            candidate[index] = value
            difference[index] = primed[1] ? value - history[index] : zero(value)
        end
    end
end

@kernel function _calibration_prime!(filtered, primed, status)
    index = @index(Global, Linear)
    if index == 1 && @inbounds(iszero(status[1]))
        @inbounds begin
            filtered[1] = primed[1]
            primed[1] = true
        end
    end
end

capture_support(::Type{MatchedCalibrationDifferencingF32}, ::DeviceType) = SupportsCapture()

function prepare_capture(
    ::CompleteTransition, device::DeviceType,
    prepared::PreparedAlgorithm{MatchedCalibrationDifferencingF32},
    outputs::Tuple, inputs::Tuple, status, node::Int32, workgroups=nothing,
)
    backend = _calibration_bind(device, prepared, outputs, inputs, status)
    measurements, corrector = inputs
    filtered_measurements, filtered_corrector, filtered = outputs
    ws = prepared.workspace
    FilterGraphAlgorithms._matched_workspace_extent_is_valid(ws, prepared.plan) ||
        throw(DimensionMismatch("matched calibration Workspace extent is invalid"))
    measurement_history = _capture_array(device, ws.committed_measurements)
    corrector_history = _capture_array(device, ws.committed_corrector_sample)
    primed = _capture_array(device, Bool[ws.committed_primed])
    histories = (measurement_history, corrector_history)
    failures = _calibration_failures(node, MatchedCalibrationNonFiniteMeasurements,
        MatchedCalibrationNonFiniteCorrectorSample, MatchedCalibrationNonFiniteDifference)
    # Publication rereads the inputs. Overlapping ports need staging
    # so that an output cannot overwrite a sample needed by another lane.
    if max(length(measurements), length(corrector)) <= 2 * VALIDATION_WORKGROUP_SIZE &&
            !any(_capture_arrays_overlap(out, input) for out in outputs for input in inputs)
        block! = _matched_difference_block!(backend, VALIDATION_WORKGROUP_SIZE)
        codes = map(first, failures)
        submit = function ()
            block!(outputs, inputs, histories, primed, status, codes;
                ndrange=VALIDATION_WORKGROUP_SIZE)
            return nothing
        end
        return CalibrationTransition(submit, () -> fill!(primed, false), failures)
    end
    candidates = map(similar, (measurement_history, corrector_history))
    differences = map(similar, candidates)
    data_outputs = (filtered_measurements, filtered_corrector)
    validate = _validate_projection_values!(backend, VALIDATION_WORKGROUP_SIZE)
    publish = _identity_projection!(backend, PROJECTION_WORKGROUP_SIZE)
    difference! = _calibration_difference!(backend, PROJECTION_WORKGROUP_SIZE)
    prime! = _calibration_prime!(backend, 1)
    enqueue = function ()
        for (value, (code, _)) in zip(inputs, failures)
            _calibration_validate!(validate, status, value, code)
        end
        for (difference, candidate, history, input) in zip(differences, candidates, histories, inputs)
            difference!(difference, candidate, status, history, primed, input; ndrange=length(input))
        end
        for difference in differences
            _calibration_validate!(validate, status, difference, first(failures[3]))
        end
        for (history, candidate, output, difference) in zip(histories, candidates, data_outputs, differences)
            _calibration_publish!(publish, status, history, candidate)
            _calibration_publish!(publish, status, output, difference)
        end
        prime!(filtered, primed, status; ndrange=1)
        return nothing
    end
    # History is never read unprimed, and both histories are replaced together.
    return CalibrationTransition(enqueue, () -> fill!(primed, false), failures)
end
