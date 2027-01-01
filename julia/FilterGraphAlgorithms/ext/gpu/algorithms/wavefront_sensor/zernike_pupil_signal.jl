import FilterGraphAlgorithms:
    PreparedAlgorithm,
    ZernikePupilSignalCalibrationMismatch,
    ZernikePupilSignalF32,
    ZernikePupilSignalFailure,
    ZernikePupilSignalIncidenceFlux,
    ZernikePupilSignalInvalidNormalization,
    ZernikePupilSignalMeanValidFlux,
    ZernikePupilSignalNonFiniteInput,
    ZernikePupilSignalNonFiniteOutput,
    ZernikePupilSignalPlan,
    ZernikePupilSignalWorkspace,
    complete!,
    enqueue!,
    preflight,
    reset!

const ZERNIKE_PUPIL_SIGNAL_NORMALIZATION_LANES = 256

# Above epsilon the normalized magnitude is at most 2^102 for these
# pixels. Even subtracting floatmax(Float32) stays below the overflow
# midpoint (floatmax + 2^103). Check larger values explicitly.
const _ZERNIKE_SAFE_PIXEL = Float32(0x1p79)

_prepare_zernike_divisor(device, backend) =
    _zernike_divisor!(backend, ZERNIKE_PUPIL_SIGNAL_NORMALIZATION_LANES)

@inline function _zernike_value(image, reference, pixel, divisor)
    divisor <= eps(Float32) && return 0.0f0
    @inbounds return image[pixel] / divisor - reference[pixel]
end

# With full support the sum already visits every pixel. Otherwise check
# the entire detector, including samples excluded from the signal.
@inline function _zernike_partial(image, indices, normalization, lane)
    total = 0.0
    rescan = false
    if normalization !== Val(ZernikePupilSignalMeanValidFlux) ||
       length(indices) != length(image)
        i = lane
        while i <= length(image)
            rescan |= !(abs(@inbounds image[i]) <= _ZERNIKE_SAFE_PIXEL)
            i += ZERNIKE_PUPIL_SIGNAL_NORMALIZATION_LANES
        end
    end
    if normalization === Val(ZernikePupilSignalMeanValidFlux)
        i = lane
        while i <= length(indices)
            value = @inbounds image[indices[i]]
            total += Float64(value)
            if length(indices) == length(image)
                rescan |= !(abs(value) <= _ZERNIKE_SAFE_PIXEL)
            end
            i += ZERNIKE_PUPIL_SIGNAL_NORMALIZATION_LANES
        end
    end
    return total, rescan
end

@inline function _zernike_normalize!(staged_divisor, frame_status, signature,
        calibration_signature, normalization, incidence_flux, total, count,
        mismatch_failure, normalization_failure)
    @inbounds begin
        divisor = normalization === Val(ZernikePupilSignalMeanValidFlux) ?
            max(Float32(total / count), eps(Float32)) : incidence_flux
        staged_divisor[1] = divisor
        if signature[1] != calibration_signature
            frame_status[1] = mismatch_failure
        elseif !isfinite(divisor)
            frame_status[1] = normalization_failure
        end
    end
    return nothing
end

# Rank input failure above normalization and output failure, including
# when a nonfinite selected pixel also made the sum nonfinite.
@inline function _zernike_rescan(image, indices, reference, divisor, lane)
    @inbounds for i in lane:ZERNIKE_PUPIL_SIGNAL_NORMALIZATION_LANES:length(image)
        isfinite(image[i]) || return Int32(2)
    end
    @inbounds for i in lane:ZERNIKE_PUPIL_SIGNAL_NORMALIZATION_LANES:length(indices)
        isfinite(_zernike_value(image, reference, indices[i], divisor)) || return Int32(1)
    end
    return Int32(0)
end

@inline function _zernike_reject!(frame_status, invalid, overflow, input_failure,
        output_failure)
    @inbounds if invalid
        frame_status[1] = input_failure
    elseif overflow && iszero(frame_status[1])
        frame_status[1] = output_failure
    end
    return nothing
end

@kernel function _zernike_divisor!(
    staged_divisor, frame_status, image, signature, calibration_signature,
    indices, reference, normalization, incidence_flux, mismatch_failure,
    input_failure, normalization_failure, output_failure,
)
    lane = @index(Local, Linear)
    flags = @localmem Int32 (ZERNIKE_PUPIL_SIGNAL_NORMALIZATION_LANES,)
    sums = @localmem Float64 (ZERNIKE_PUPIL_SIGNAL_NORMALIZATION_LANES,)
    @uniform active = @inbounds iszero(frame_status[1])
    total, rescan = _zernike_partial(image, indices, normalization, Int(lane))
    @inbounds sums[lane] = total
    @inbounds flags[lane] = Int32(rescan)
    @synchronize
    for stride in (128, 64, 32, 16, 8, 4, 2, 1)
        _reduce_validation!(flags, Int(lane), stride)
        _reduce_sum!(sums, Int(lane), stride)
        @synchronize
    end
    if active && lane == 1
        @inbounds _zernike_normalize!(staged_divisor, frame_status, signature,
            calibration_signature, normalization, incidence_flux, sums[1], length(indices),
            mismatch_failure, normalization_failure)
    end
    @synchronize
    @uniform check = active && @inbounds(
        flags[1] != 0 && signature[1] == calibration_signature)
    @synchronize
    if check
        @inbounds flags[lane] = _zernike_rescan(
            image, indices, reference, staged_divisor[1], Int(lane))
        @synchronize
        for stride in (128, 64, 32, 16, 8, 4, 2, 1)
            _reduce_validation!(flags, Int(lane), stride)
            @synchronize
        end
        if lane == 1
            @inbounds _zernike_reject!(frame_status, flags[1] == 2, flags[1] == 1,
                input_failure, output_failure)
        end
    end
end

@kernel function _publish_zernike_pupil_signal!(
    signal, normalization_divisor, staged_divisor, frame_status,
    image, selected_indices, reference,
)
    i = @index(Global, Linear)
    if @inbounds(iszero(frame_status[1]))
        @inbounds begin
            divisor = staged_divisor[1]
            signal[i] = _zernike_value(image, reference, selected_indices[i], divisor)
            if i == 1
                normalization_divisor[1] = divisor
            end
        end
    end
end

struct ZernikePupilSignal{
    DivisorKernel,
    Publish,
    Signal,
    Divisor,
    StagedDivisor,
    Status,
    Image,
    Signature,
    Coordinates,
    Normalization,
    Reference,
}
    divisor!::DivisorKernel
    publish!::Publish
    signal::Signal
    normalization_divisor::Divisor
    staged_divisor::StagedDivisor
    frame_status::Status
    image::Image
    frame_calibration_signature::Signature
    selected_indices::Coordinates
    reference_pupil_image::Reference
    calibration_signature::UInt64
    normalization::Normalization
    incidence_flux::Float32
    mismatch_failure::Int32
    input_failure::Int32
    normalization_failure::Int32
    output_failure::Int32
end

function _prepare_capture(
    ::CompleteTransition,
    device,
    prepared::PreparedAlgorithm{
        ZernikePupilSignalF32,
        <:ZernikePupilSignalPlan{Float32},
        <:ZernikePupilSignalWorkspace{Float32},
    },
    outputs::Tuple,
    inputs::Tuple,
    frame_status,
    node_index::Int32,
)
    length(outputs) == 2 || throw(
        ArgumentError("ZernikePupilSignalF32 capture requires two outputs"),
    )
    length(inputs) == 2 || throw(
        ArgumentError("ZernikePupilSignalF32 capture requires two inputs"),
    )
    signal, normalization_divisor = outputs
    image, frame_calibration_signature = inputs
    FilterGraphAlgorithms._validate_declared_array(
        FilterGraphAlgorithms.algorithm_format(prepared, :image),
        image,
    )
    FilterGraphAlgorithms._validate_declared_array(
        FilterGraphAlgorithms.algorithm_format(prepared, Symbol("frame-calibration-signature")),
        frame_calibration_signature,
    )
    FilterGraphAlgorithms._validate_declared_array(
        FilterGraphAlgorithms.algorithm_format(prepared, :signal),
        signal,
    )
    FilterGraphAlgorithms._validate_declared_array(
        FilterGraphAlgorithms.algorithm_format(prepared, Symbol("normalization-divisor")),
        normalization_divisor,
    )
    (Base.mightalias(signal, normalization_divisor) ||
     Base.mightalias(signal, image) ||
     Base.mightalias(normalization_divisor, image)) && throw(
        ArgumentError("Zernike pupil-signal caller arrays must not overlap"),
    )
    _require_capture_array("complete Zernike pupil image input", image, device)
    _require_capture_array("Zernike frame calibration signature input", frame_calibration_signature, device)
    _require_capture_array("Zernike pupil signal output", signal, device)
    _require_capture_array("Zernike normalization-divisor output", normalization_divisor, device)
    _require_capture_array("captured frame status", frame_status, device)
    node_index > 0 || throw(ArgumentError("captured node index must be positive"))

    plan = prepared.plan
    selected_indices = if length(plan.selected_offsets) == length(image)
        Base.OneTo(length(image))
    elseif length(image) <= typemax(Int32)
        _capture_array(device, Int32.(plan.selected_offsets .+ 1))
    else
        _capture_array(device, plan.selected_offsets .+ 1)
    end
    backend = KernelAbstractions.get_backend(signal)
    staged_divisor = _capture_zeros(device, Float32, 1)
    return ZernikePupilSignal(
        _prepare_zernike_divisor(device, backend),
        _publish_zernike_pupil_signal!(
            backend,
            PROJECTION_WORKGROUP_SIZE,
        ),
        signal,
        normalization_divisor,
        staged_divisor,
        frame_status,
        image,
        frame_calibration_signature,
        selected_indices,
        _capture_array(device, plan.reference_pupil_image),
        plan.calibration_signature,
        Val(plan.normalization),
        plan.incidence_flux,
        _failure_code(node_index, ZernikePupilSignalCalibrationMismatch),
        _failure_code(node_index, ZernikePupilSignalNonFiniteInput),
        _failure_code(node_index, ZernikePupilSignalInvalidNormalization),
        _failure_code(node_index, ZernikePupilSignalNonFiniteOutput),
    )
end

preflight(::ZernikePupilSignal) = nothing

function enqueue!(captured::ZernikePupilSignal)
    captured.divisor!(
        captured.staged_divisor,
        captured.frame_status,
        captured.image,
        captured.frame_calibration_signature,
        captured.calibration_signature,
        captured.selected_indices,
        captured.reference_pupil_image,
        captured.normalization,
        captured.incidence_flux,
        captured.mismatch_failure,
        captured.input_failure,
        captured.normalization_failure,
        captured.output_failure;
        ndrange=ZERNIKE_PUPIL_SIGNAL_NORMALIZATION_LANES,
    )
    captured.publish!(
        captured.signal,
        captured.normalization_divisor,
        captured.staged_divisor,
        captured.frame_status,
        captured.image,
        captured.selected_indices,
        captured.reference_pupil_image;
        ndrange=length(captured.signal),
    )
    return nothing
end

function complete!(captured::ZernikePupilSignal, status::Int32)
    status == captured.mismatch_failure && return ZernikePupilSignalCalibrationMismatch
    status == captured.input_failure && return ZernikePupilSignalNonFiniteInput
    status == captured.normalization_failure && return ZernikePupilSignalInvalidNormalization
    status == captured.output_failure && return ZernikePupilSignalNonFiniteOutput
    return nothing
end

reset!(captured::ZernikePupilSignal) = captured
