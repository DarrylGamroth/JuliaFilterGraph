const _PupilMajorPixels = PermutedDimsArray{Float32,2,(2,1),(2,1),<:AMDGPU.ROCArray}

const _ROCPupilArray = Union{AMDGPU.ROCArray,_PupilMajorPixels}
_pupil_mightalias(left::_ROCPupilArray, right::_ROCPupilArray) =
    _capture_arrays_overlap(_pupil_pixel_storage(left), _pupil_pixel_storage(right))

struct _FusedPupilMean{K,O}
    kernel!::K
    ordered_pixels::O
end

_can_write_pupil_order(::AMDGPU.ROCArray{Float32,2}, ::AMDGPU.ROCArray{Float32,1}) = true
_with_ordered_pupil_pixels(mean::_FusedPupilMean, ordered) =
    _FusedPupilMean(mean.kernel!, ordered)

# Only these legacy adapters qualify for validation reuse. An external
# reconstruction input still requires its own validation.
_pupil_validation_reuse(::PyramidPupilImage{<:_FusedPupilMean}) = true
_pupil_validation_reuse(::PyramidPupilReconstruction{V,O,P,C,R,S}) where {
    V,O,P,C,R,S<:AMDGPU.ROCArray,
} = true

function _prepare_pupil_mean(device::AMDGPU.HIPDevice, backend, indices)
    if length(indices) <= PYRAMID_PUPIL_LANES
        _require_capture_workgroup(device, PYRAMID_PUPIL_LANES;
            shared_memory=PYRAMID_PUPIL_LANES * (2sizeof(Float32) + sizeof(Int32)))
        return _FusedPupilMean(_fused_pupil_mean!(backend, PYRAMID_PUPIL_LANES), nothing)
    end
    return _pyramid_pupil_mean!(backend, PYRAMID_PUPIL_LANES)
end

function _enqueue_pupil_image!(
        mean::_FusedPupilMean, captured::PyramidPupilImage, start_frame::Val=Val(false),
)
    mean.kernel!(
        captured.mean_output, captured.candidate_gain, captured.frame_status,
        captured.image, captured.pupil_indices, captured.mean_scale,
        captured.input_failure, captured.mean_failure, captured.gain_failure,
        _pupil_pixel_storage(captured.output), captured.selected_indices,
        captured.previous_gain, captured.output_failure, mean.ordered_pixels, start_frame,
        captured.minimum_mean_pupil_intensity, captured.flux_failure;
        ndrange=PYRAMID_PUPIL_LANES,
    )
    return nothing
end

@kernel function _fused_pupil_mean!(
        mean_output, candidate_gain, frame_status, image, indices, mean_scale,
        input_failure, mean_failure, gain_failure,
        pixels, selected_indices, previous_gain, output_failure,
        ordered_pixels, start_frame::Val{StartFrame},
        minimum_mean=nothing, flux_failure=Int32(0),
) where {StartFrame}
    lane = @index(Local, Linear)
    sums = @localmem Float32 (PYRAMID_PUPIL_LANES,)
    magnitudes = @localmem Float32 (PYRAMID_PUPIL_LANES,)
    failures = @localmem Int32 (PYRAMID_PUPIL_LANES,)
    @uniform frame_valid = StartFrame || @inbounds(iszero(frame_status[1]))
    sum, sumabs, failure = _pupil_mean_partial(image, indices, mean_scale, lane, frame_valid)
    @inbounds begin
        sums[lane] = sum
        magnitudes[lane] = sumabs
        failures[lane] = failure
    end
    @synchronize
    # Preserve the portable HIP reduction tree, including its logical order.
    for stride in (128, 64, 32, 16, 8, 4, 2, 1)
        _pupil_mean_stride!(sums, magnitudes, failures, lane, stride)
        @synchronize
    end
    if frame_valid && lane == 1
        if StartFrame
            @inbounds frame_status[1] = Int32(0)
        end
        @inbounds _pupil_mean_result!(mean_output, candidate_gain, frame_status,
            image, indices, mean_scale, sums[1], magnitudes[1], failures[1],
            input_failure, mean_failure, gain_failure, nothing, minimum_mean, flux_failure)
    end
    @synchronize
    valid = @inbounds iszero(frame_status[1])
    invalid_pixel = _write_pupil_pixels!(
        pixels, ordered_pixels, image, selected_indices, previous_gain, lane, valid,
    )
    # Finish every old-gain read before the one writer adopts the new gain.
    invalid_output = AMDGPU.sync_workgroup_or(Int32(invalid_pixel)) != 0
    if valid && lane == 1
        if invalid_output
            @inbounds frame_status[1] = output_failure
        else
            @inbounds previous_gain[1] = candidate_gain[1]
        end
    end
end

struct _ParallelPupilMean{K}
    kernel!::K
end

(mean::_ParallelPupilMean)(args...; ndrange) = mean.kernel!(args...; ndrange)

_pupil_mean_divides_by_count(::_ParallelPupilMean) = true

function _prepare_pupil_mean(device::AMDGPU.HIPDevice, backend, indices, ordered::Bool, parallel::Bool)
    parallel || return _prepare_pupil_mean(device, backend, indices, ordered)
    _require_capture_workgroup(device, PYRAMID_PUPIL_LANES;
        shared_memory=PYRAMID_PUPIL_LANES * sizeof(Float64))
    return _ParallelPupilMean(_parallel_pupil_mean!(backend, PYRAMID_PUPIL_LANES))
end

@kernel function _parallel_pupil_mean!(
        mean_output, candidate_gain, frame_status, image, indices, mean_scale,
        input_failure, mean_failure, gain_failure, gain_buffers=nothing,
        minimum_mean=nothing, flux_failure=Int32(0),
)
    lane = Int(@index(Local, Linear))
    sums = @localmem Float64 (PYRAMID_PUPIL_LANES,)
    @uniform frame_valid = @inbounds iszero(frame_status[1])
    count = length(indices)
    limit = floatmax(Float32) * mean_scale * 0.5f0
    total = 0.0
    rescan = false
    index = lane
    while frame_valid && index <= count
        value = @inbounds image[indices[index]]
        total += Float64(value)
        rescan |= !(abs(value) < limit)
        index += PYRAMID_PUPIL_LANES
    end
    @inbounds sums[lane] = total
    invalid = AMDGPU.sync_workgroup_or(Int32(rescan)) != 0
    # Preserve the exact CPU lane pairs without assuming a wavefront width.
    for stride in (128, 64, 32, 16, 8, 4, 2, 1)
        if lane <= stride
            @inbounds sums[lane] += sums[lane + stride]
        end
        @synchronize
    end
    if frame_valid && lane == 1
        failure = Int32(0)
        if invalid
            _, failure = _serial_pupil_sum(image, indices, input_failure, mean_failure)
        end
        mean = Float32(sums[1] / Float64(count))
        _publish_pupil_mean!(mean_output, candidate_gain, frame_status,
            mean, failure, mean_failure, gain_failure, gain_buffers, minimum_mean, flux_failure)
    end
end
