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

"""
Fuse validation, normalization, staging, and staged-output validation into one
workgroup.  The graph still clears status before this node and adopts staged
products in a following node, so no rejected frame can update caller outputs.
"""
@kernel function _stage_zernike_pupil_signal!(
    staged_divisor,
    staged_signal,
    frame_status,
    image,
    frame_calibration_signature,
    calibration_signature,
    selected_indices,
    reference_pupil_image,
    normalization,
    incidence_flux,
    mismatch_failure,
    input_failure,
    normalization_failure,
    output_failure,
)
    local_index = @index(Local, Linear)
    local_failures = @localmem Int32 (ZERNIKE_PUPIL_SIGNAL_NORMALIZATION_LANES,)
    local_sums = @localmem Float64 (ZERNIKE_PUPIL_SIGNAL_NORMALIZATION_LANES,)

    if local_index == 1 && @inbounds(iszero(frame_status[1]))
        @inbounds frame_calibration_signature[1] == calibration_signature ||
            (frame_status[1] = mismatch_failure)
    end
    @synchronize

    # A complete support visits each input once in the widened sum. Any
    # nonfinite input makes that sum nonfinite. Masks need a separate scan.
    invalid = false
    if normalization !== Val(ZernikePupilSignalMeanValidFlux) ||
       length(selected_indices) != length(image)
        @inbounds for i in Int(local_index):256:length(image)
            invalid |= !isfinite(image[i])
        end
    end
    @inbounds local_failures[local_index] = Int32(invalid)
    if normalization === Val(ZernikePupilSignalMeanValidFlux)
        sum_flux = 0.0
        @inbounds for i in Int(local_index):256:length(selected_indices)
            sum_flux += Float64(image[selected_indices[i]])
        end
        @inbounds local_sums[local_index] = sum_flux
    end
    @synchronize
    for stride in (128, 64, 32, 16, 8, 4, 2, 1)
        _reduce_validation!(local_failures, Int(local_index), stride)
        if normalization === Val(ZernikePupilSignalMeanValidFlux)
            _reduce_sum!(local_sums, Int(local_index), stride)
        end
        @synchronize
    end
    if local_index == 1 && @inbounds(iszero(frame_status[1]))
        if @inbounds(!iszero(local_failures[1])) ||
           (normalization === Val(ZernikePupilSignalMeanValidFlux) &&
            !isfinite(@inbounds local_sums[1]))
            @inbounds frame_status[1] = input_failure
        end
    end
    @synchronize

    if local_index == 1 && @inbounds(iszero(frame_status[1]))
        divisor = incidence_flux
        if normalization === Val(ZernikePupilSignalMeanValidFlux)
            @inbounds mean = Float32(local_sums[1] / length(selected_indices))
            divisor = max(mean, eps(Float32))
        end
        if isfinite(divisor)
            @inbounds staged_divisor[1] = divisor
        else
            @inbounds frame_status[1] = normalization_failure
        end
    end
    @synchronize

    output_failure_found = Int32(0)
    selected = Int(local_index)
    if @inbounds(iszero(frame_status[1]))
        divisor = @inbounds staged_divisor[1]
        if divisor <= eps(eltype(staged_signal))
            while selected <= length(staged_signal)
                @inbounds staged_signal[selected] = zero(eltype(staged_signal))
                selected += ZERNIKE_PUPIL_SIGNAL_NORMALIZATION_LANES
            end
        else
            while selected <= length(staged_signal)
                @inbounds value =
                    image[selected_indices[selected]] / divisor -
                    reference_pupil_image[selected_indices[selected]]
                @inbounds staged_signal[selected] = value
                isfinite(value) || (output_failure_found = Int32(1))
                selected += ZERNIKE_PUPIL_SIGNAL_NORMALIZATION_LANES
            end
        end
    end
    @inbounds local_failures[local_index] = output_failure_found
    @synchronize
    for stride in (128, 64, 32, 16, 8, 4, 2, 1)
        _reduce_validation!(local_failures, Int(local_index), stride)
        @synchronize
    end
    if local_index == 1 && @inbounds(iszero(frame_status[1])) &&
       @inbounds(!iszero(local_failures[1]))
        @inbounds frame_status[1] = output_failure
    end
end

@kernel function _adopt_zernike_pupil_signal!(
    signal,
    normalization_divisor,
    staged_signal,
    staged_divisor,
    frame_status,
)
    index = @index(Global, Linear)
    if @inbounds(iszero(frame_status[1]))
        if index <= length(signal)
            @inbounds signal[index] = staged_signal[index]
        end
        if index == 1
            @inbounds normalization_divisor[1] = staged_divisor[1]
        end
    end
end

struct ZernikePupilSignal{
    Stage,
    Adopt,
    Signal,
    Divisor,
    StagedSignal,
    StagedDivisor,
    Status,
    Image,
    Signature,
    Coordinates,
    Normalization,
    Reference,
}
    stage!::Stage
    adopt!::Adopt
    signal::Signal
    normalization_divisor::Divisor
    staged_signal::StagedSignal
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
    else
        _capture_array(device, plan.selected_offsets .+ 1)
    end
    backend = KernelAbstractions.get_backend(signal)
    staged_signal = _capture_zeros(device, Float32, size(signal)...)
    staged_divisor = _capture_zeros(device, Float32, 1)
    return ZernikePupilSignal(
        _stage_zernike_pupil_signal!(
            backend,
            ZERNIKE_PUPIL_SIGNAL_NORMALIZATION_LANES,
        ),
        _adopt_zernike_pupil_signal!(
            backend,
            PROJECTION_WORKGROUP_SIZE,
        ),
        signal,
        normalization_divisor,
        staged_signal,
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
    captured.stage!(
        captured.staged_divisor,
        captured.staged_signal,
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
    captured.adopt!(
        captured.signal,
        captured.normalization_divisor,
        captured.staged_signal,
        captured.staged_divisor,
        captured.frame_status;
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
