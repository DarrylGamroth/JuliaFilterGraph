function _prepare_zernike_divisor(device::CUDA.CuDevice, backend)
    lanes = ZERNIKE_PUPIL_SIGNAL_NORMALIZATION_LANES
    _require_capture_workgroup(device, lanes; warp_width=32, shared_memory=lanes * sizeof(Float64))
    return _cuda_zernike_divisor!(backend, lanes)
end

@kernel function _cuda_zernike_divisor!(
    staged_divisor, frame_status, image, signature, calibration_signature,
    indices, reference, normalization, incidence_flux, mismatch_failure,
    input_failure, normalization_failure, output_failure,
)
    lane = Int(@index(Local, Linear))
    sums = @localmem Float64 (ZERNIKE_PUPIL_SIGNAL_NORMALIZATION_LANES,)
    @uniform active = @inbounds iszero(frame_status[1])
    total, rescan = _zernike_partial(image, indices, normalization, lane)
    @inbounds sums[lane] = total
    rescan = CUDA.sync_threads_or(rescan)
    if normalization === Val(ZernikePupilSignalMeanValidFlux)
        total = _pupil_tree_sum!(sums, lane, total)
    end
    if active && lane == 1
        _zernike_normalize!(staged_divisor, frame_status, signature,
            calibration_signature, normalization, incidence_flux, total, length(indices),
            mismatch_failure, normalization_failure)
    end
    if active && rescan && @inbounds(signature[1] == calibration_signature)
        CUDA.sync_threads()
        failure = @inbounds _zernike_rescan(image, indices, reference, staged_divisor[1], lane)
        invalid = CUDA.sync_threads_or(failure == 2)
        overflow = CUDA.sync_threads_or(failure == 1)
        if lane == 1
            _zernike_reject!(frame_status, invalid, overflow, input_failure, output_failure)
        end
    end
end
