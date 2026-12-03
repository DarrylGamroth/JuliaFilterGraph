import FilterGraphAlgorithms: OpticalGainEstimatorF32, OpticalGainEstimatorWindowFrameOutOfRange,
    OpticalGainEstimatorWindowFrameMismatch, OpticalGainEstimatorPhaseIndexMismatch,
    OpticalGainEstimatorWindowCompletionMismatch, OpticalGainEstimatorNonFiniteCommand,
    OpticalGainEstimatorNonFiniteResponse, OpticalGainEstimatorNonFiniteAccumulation,
    OpticalGainEstimatorNonFiniteEstimate, _optical_gain_estimate,
    _optical_gain_estimator_window_admission

@kernel function _admit_optical_gain_estimate!(status, expected_frame, interrupted, admitted_frame,
        command, response, window_frame, phase_indices, completes_window, periods, window, failures)
    if @inbounds iszero(status[1])
        @inbounds begin
            supplied = window_frame[1]
            failure, interrupted[1] = _optical_gain_estimator_window_admission(
                supplied, expected_frame[1], interrupted[1], phase_indices,
                completes_window[1], periods, window)
            if isnothing(failure)
                admitted_frame[1] = Int(supplied)
                for i in eachindex(command)
                    if !isfinite(command[i])
                        status[1] = failures[5]
                        break
                    elseif !isfinite(response[i])
                        status[1] = failures[6]
                        break
                    end
                end
            else
                status[1] = failures[Int(failure)]
            end
        end
    end
end

@kernel function _stage_optical_gain_estimate!(accumulation, estimates, accepted, status,
        committed, command, response, phase_indices, admitted_frame, window,
        offsets, cosines, sines, calibrations, two_over_window)
    i = @index(Global, Linear)
    if @inbounds iszero(status[1])
        @inbounds begin
            frame = admitted_frame[1]
            starts_window = iszero(frame)
            index = offsets[i] + Int(phase_indices[i])
            cosine, sine = cosines[index], sines[index]
            cc = (starts_window ? 0f0 : committed[1, i]) + command[i] * cosine
            cs = (starts_window ? 0f0 : committed[2, i]) + command[i] * sine
            rc = (starts_window ? 0f0 : committed[3, i]) + response[i] * cosine
            rs = (starts_window ? 0f0 : committed[4, i]) + response[i] * sine
            accumulation[1, i] = cc
            accumulation[2, i] = cs
            accumulation[3, i] = rc
            accumulation[4, i] = rs
            if frame + 1 == window
                a, b, gain, phase, valid = _optical_gain_estimate(
                    cc * two_over_window, cs * two_over_window,
                    rc * two_over_window, rs * two_over_window, calibrations[i])
                estimates[1, i] = a
                estimates[2, i] = b
                estimates[3, i] = gain
                estimates[4, i] = phase
                accepted[i] = valid
            end
        end
    end
end

@kernel function _check_optical_gain_estimates!(status, results, admitted_frame, window, failure)
    if @inbounds iszero(status[1]) && admitted_frame[1] + 1 == window
        @inbounds for i in axes(results, 2)
            if !isfinite(results[4, i])
                status[1] = failure
                break
            end
        end
    end
end

@kernel function _finish_optical_gain_estimate!(command, response, optical_gains, phase_lags,
        valid, complete, status, committed, expected_frame, interrupted, accumulation,
        estimates, accepted, admitted_frame, window)
    i = @index(Global, Linear)
    if @inbounds iszero(status[1])
        @inbounds begin
            next_frame = admitted_frame[1] + 1
            finishes = next_frame == window
            if finishes
                command[i] = estimates[1, i]
                response[i] = estimates[2, i]
                optical_gains[i] = estimates[3, i]
                phase_lags[i] = estimates[4, i]
                valid[i] = accepted[i]
            end
            for quadrature in 1:4
                committed[quadrature, i] = finishes ? 0f0 : accumulation[quadrature, i]
            end
            if i == 1
                complete[1] = finishes
                expected_frame[1] = finishes ? 0 : next_frame
                interrupted[1] = false
            end
        end
    end
end

capture_support(::Type{OpticalGainEstimatorF32}, ::DeviceType) = SupportsCapture()

function prepare_capture(::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{OpticalGainEstimatorF32},
        outputs::Tuple, inputs::Tuple, status, node_index::Int32)
    _check_control_capture(device, prepared, outputs, inputs, status; input_overlap=:all)
    plan, ws = prepared.plan, prepared.workspace
    FilterGraphAlgorithms._check_optical_gain_estimator_storage(outputs..., ws, plan, inputs...)
    schedule = plan.schedule
    modes = length(schedule.modes)
    expected_frame = _capture_array(device, [ws.committed_frame])
    interrupted = _capture_array(device, [ws.window_interrupted])
    admitted_frame = _capture_zeros(device, Int, 1)
    committed = _capture_array(device, permutedims(hcat(ws.committed_command_cosines,
        ws.committed_command_sines, ws.committed_response_cosines, ws.committed_response_sines)))
    accumulation = similar(committed)
    estimates = similar(committed)
    accepted = _capture_zeros(device, Bool, modes)
    periods = _capture_array(device, map(mode -> mode.frames_per_period, schedule.modes))
    offsets = _capture_array(device, schedule.offsets)
    cosines = _capture_array(device, schedule.cosines)
    sines = _capture_array(device, schedule.sines)
    calibrations = _capture_array(device, plan.calibration_responses)
    failures = _control_failures(node_index, (OpticalGainEstimatorWindowFrameOutOfRange,
        OpticalGainEstimatorWindowFrameMismatch, OpticalGainEstimatorPhaseIndexMismatch,
        OpticalGainEstimatorWindowCompletionMismatch, OpticalGainEstimatorNonFiniteCommand,
        OpticalGainEstimatorNonFiniteResponse, OpticalGainEstimatorNonFiniteAccumulation,
        OpticalGainEstimatorNonFiniteEstimate))
    codes = map(first, failures)
    command, response, window_frame, phases, completion = inputs
    window = schedule.frames_per_estimate
    kernels = (
        _control_kernel(_admit_optical_gain_estimate!, (status, expected_frame, interrupted,
            admitted_frame, command, response, window_frame, phases, completion,
            periods, window, codes), 1; lanes=1),
        _control_kernel(_stage_optical_gain_estimate!, (accumulation, estimates, accepted,
            status, committed, command, response, phases, admitted_frame, window, offsets, cosines,
            sines, calibrations, plan.two_over_window), modes),
        _control_validate(status, accumulation, codes[7]),
        _control_kernel(_check_optical_gain_estimates!,
            (status, estimates, admitted_frame, window, codes[8]), 1; lanes=1),
        _control_kernel(_finish_optical_gain_estimate!, (outputs..., status, committed,
            expected_frame, interrupted, accumulation, estimates, accepted, admitted_frame, window), modes),
    )
    return ControlCapture(kernels, failures,
        ((committed, nothing), (expected_frame, nothing), (interrupted, nothing)))
end
