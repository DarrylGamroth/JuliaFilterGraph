# A bounded Float32 reduction reads samples in detector-address order. The cold
# sorted map preserves overlapping-pupil multiplicity and allows coalesced loads;
# ordinary sums may differ in rounding from the general logical-order fallback.
const _PUPIL_MEAN_LIMIT = 4096
const _PUPIL_MEAN_TILE = 2048

struct _OrderedPupilMean{K}
    kernel!::K
end

(mean::_OrderedPupilMean)(args...; ndrange) = mean.kernel!(args...; ndrange)

function _prepare_pupil_mean(device::CUDA.CuDevice, backend, indices, ordered::Bool)
    ordered || return _prepare_pupil_mean(device, backend, indices)
    _require_capture_workgroup(device, PYRAMID_PUPIL_LANES;
        shared_memory=_PUPIL_MEAN_TILE * sizeof(Float32))
    return _OrderedPupilMean(_ordered_pupil_mean!(backend, PYRAMID_PUPIL_LANES))
end

struct _ParallelPupilMean{K}
    kernel!::K
end

(mean::_ParallelPupilMean)(args...; ndrange) = mean.kernel!(args...; ndrange)

_pupil_mean_divides_by_count(::_ParallelPupilMean) = true

function _prepare_pupil_mean(device::CUDA.CuDevice, backend, indices, ordered::Bool, parallel::Bool)
    parallel || return _prepare_pupil_mean(device, backend, indices, ordered)
    _require_capture_workgroup(device, PYRAMID_PUPIL_LANES;
        warp_width=32, shared_memory=PYRAMID_PUPIL_LANES * sizeof(Float64))
    return _ParallelPupilMean(_parallel_pupil_mean!(backend, PYRAMID_PUPIL_LANES))
end

# All 256 lanes have stored their partials and synchronized. Only lane
# one consumes the result. Preserve the same pairings as the CPU tree.
@inline function _pupil_tree_sum!(sums, lane, total)
    for stride in (128, 64)
        if lane <= stride
            @inbounds sums[lane] += sums[lane + stride]
        end
        CUDA.sync_threads()
    end
    if lane <= 32
        @inbounds total = sums[lane] + sums[lane + 32]
        for delta in (16, 8, 4, 2, 1)
            total += CUDA.shfl_down_sync(CUDA.FULL_MASK, total, delta)
        end
    end
    return total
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
    # The vote also makes every lane's partial visible. Keep the same FP64
    # pairs at each level as the CPU tree, including the last six levels.
    @inbounds sums[lane] = total
    rescan = CUDA.sync_threads_or(rescan)
    total = _pupil_tree_sum!(sums, lane, total)
    if frame_valid && lane == 1
        failure = Int32(0)
        if rescan
            _, failure = _serial_pupil_sum(image, indices, input_failure, mean_failure)
        end
        mean = Float32(total / Float64(count))
        _publish_pupil_mean!(mean_output, candidate_gain, frame_status,
            mean, failure, mean_failure, gain_failure, gain_buffers, minimum_mean, flux_failure)
    end
end

@inline function _sum_pupil_tile(tile, count, total)
    # Preload groups from shared memory but retain one chain of FP32 adds.
    prefix = count - rem(count, 64)
    for first in 1:64:prefix
        Base.Cartesian.@nexprs 64 i -> sample_i = @inbounds tile[first + i - 1]
        Base.Cartesian.@nexprs 64 i -> total += sample_i
    end
    for index in (prefix + 1):count
        total += @inbounds tile[index]
    end
    return total
end

@kernel unsafe_indices=true function _ordered_pupil_mean!(
        mean_output, candidate_gain, frame_status, image, indices, mean_scale,
        input_failure, mean_failure, gain_failure, gain_buffers=nothing,
        minimum_mean=nothing, flux_failure=Int32(0),
)
    lane = Int(@index(Local, Linear))
    tile = @localmem Float32 (_PUPIL_MEAN_TILE,)
    # All lanes see the same prior status. Only lane one can change it, after
    # all barriers. The supplied indices retain pupil, row, and column order.
    if @inbounds iszero(frame_status[1])
        total = 0.0f0
        for first in 1:_PUPIL_MEAN_TILE:length(indices)
            count = min(_PUPIL_MEAN_TILE, length(indices) - first + 1)
            offset = lane
            while offset <= count
                @inbounds tile[offset] = image[indices[first + offset - 1]]
                offset += PYRAMID_PUPIL_LANES
            end
            CUDA.sync_threads()
            if lane == 1
                total = _sum_pupil_tile(tile, count, total)
            end
            CUDA.sync_threads()
        end
        if lane == 1
            # A nonfinite serial prefix cannot turn finite. Only a rejected
            # sum needs a second pass to distinguish the first error.
            if isfinite(total)
                _publish_pupil_mean!(mean_output, candidate_gain, frame_status,
                    total * mean_scale, Int32(0), mean_failure, gain_failure, gain_buffers,
                    minimum_mean, flux_failure)
            else
                _pupil_mean_result!(mean_output, candidate_gain, frame_status,
                    image, indices, mean_scale, total, 0.0f0, Int32(1),
                    input_failure, mean_failure, gain_failure, gain_buffers, minimum_mean, flux_failure)
            end
        end
    end
end

function _pupil_load_map(indices)
    0 < length(indices) <= _PUPIL_MEAN_LIMIT || return nothing
    lo, hi = extrema(indices)
    1 <= lo && hi <= typemax(Int32) || return nothing
    return sort!(Int32.(indices))
end

struct _PupilMean{Fused,K,M,O}
    kernel!::K
    mapping::M
    ordered_pixels::O
end

_PupilMean{Fused}(kernel!::K, mapping::M, ordered_pixels::O=nothing) where {Fused,K,M,O} =
    _PupilMean{Fused,K,M,O}(kernel!, mapping, ordered_pixels)

_pupil_mean_adopts_gain(::_PupilMean{true}) = true

function (mean::_PupilMean{false})(mean_output, candidate_gain, frame_status, image, indices,
        mean_scale, input_failure, mean_failure, gain_failure, gain_buffers=nothing,
        minimum_mean=nothing, flux_failure=Int32(0); ndrange)
    mean.kernel!(mean_output, candidate_gain, frame_status, image, indices, mean_scale,
        input_failure, mean_failure, gain_failure, mean.mapping,
        nothing, nothing, nothing, Int32(0), nothing, Val(false), gain_buffers,
        minimum_mean, flux_failure; ndrange)
    return nothing
end

function _enqueue_pupil_image!(
        mean::_PupilMean{true}, captured::PyramidPupilImage, start_frame::Val=Val(false),
)
    mean.kernel!(
        captured.mean_output, captured.candidate_gain, captured.frame_status,
        captured.image, captured.pupil_indices, captured.mean_scale,
        captured.input_failure, captured.mean_failure, captured.gain_failure, mean.mapping,
        _pupil_pixel_storage(captured.output), captured.selected_indices,
        captured.previous_gain, captured.output_failure, mean.ordered_pixels, start_frame,
        nothing, captured.minimum_mean_pupil_intensity, captured.flux_failure;
        ndrange=PYRAMID_PUPIL_LANES,
    )
    return nothing
end

# A small pupil fits in one block with at most one full-pupil sample per lane.
_fuse_pupil_mean(indices) = length(indices) <= PYRAMID_PUPIL_LANES

function _prepare_pupil_mean(device::CUDA.CuDevice, backend, indices)
    _require_capture_workgroup(device, PYRAMID_PUPIL_LANES; warp_width=32)
    mapping = _pupil_load_map(indices)
    if !isnothing(mapping)
        return _PupilMean{_fuse_pupil_mean(indices)}(
            _pupil_mean!(backend, PYRAMID_PUPIL_LANES), _capture_array(device, mapping),
        )
    end
    return _pyramid_pupil_mean!(backend, PYRAMID_PUPIL_LANES)
end

@inline function _pupil_stripes(sums, magnitudes, failures, lane)
    # Eight 32-lane stripes contribute a sum and an exceptional-frame flag to
    # each first-warp lane. Val fixes tuple lengths in this unrolled tree.
    partials = ntuple(Val(8)) do i
        index = lane + 32(i - 1)
        @inbounds (sum = sums[index], sumabs = magnitudes[index], failure = failures[index])
    end
    four = ntuple(i -> _pupil_pair(partials[i], partials[i + 4]), Val(4))
    two = ntuple(i -> _pupil_pair(four[i], four[i + 2]), Val(2))
    return _pupil_pair(two...)
end

@inline function _pupil_pair(a, b)
    sum = a.sum + b.sum
    failure = max(a.failure, b.failure)
    !isfinite(sum) && (failure = Int32(1))
    return (sum=sum, sumabs=a.sumabs + b.sumabs, failure=failure)
end

@kernel function _pupil_mean!(
        mean_output, candidate_gain, frame_status, image, indices, mean_scale,
        input_failure, mean_failure, gain_failure, mapping,
        pixels, selected_indices, previous_gain, output_failure,
        ordered_pixels, start_frame::Val{StartFrame}, gain_buffers=nothing,
        minimum_mean=nothing, flux_failure=Int32(0),
) where {StartFrame}
    lane = Int(@index(Local, Linear))
    frame_valid = StartFrame || @inbounds(iszero(frame_status[1]))
    sum, sumabs, failure = _pupil_mean_partial(image, mapping, mean_scale, lane, frame_valid)
    # One block-wide join, followed by register reductions in the first warp.
    sums = @localmem Float32 (PYRAMID_PUPIL_LANES,)
    magnitudes = @localmem Float32 (PYRAMID_PUPIL_LANES,)
    failures = @localmem Int32 (PYRAMID_PUPIL_LANES,)
    @inbounds sums[lane] = sum
    @inbounds magnitudes[lane] = sumabs
    @inbounds failures[lane] = failure
    @synchronize
    if lane <= 32
        sum, sumabs, failure = _pupil_stripes(sums, magnitudes, failures, lane)
        delta = 16
        while delta > 0
            sum += CUDA.shfl_down_sync(CUDA.FULL_MASK, sum, delta)
            sumabs += CUDA.shfl_down_sync(CUDA.FULL_MASK, sumabs, delta)
            failure = max(failure, CUDA.shfl_down_sync(CUDA.FULL_MASK, failure, delta))
            !isfinite(sum) && (failure = Int32(1))
            delta >>= 1
        end
        if frame_valid && lane == 1
            if StartFrame
                @inbounds frame_status[1] = Int32(0)
            end
            _pupil_mean_result!(mean_output, candidate_gain, frame_status, image,
                indices, mean_scale, sum, sumabs, failure,
                input_failure, mean_failure, gain_failure, gain_buffers, minimum_mean, flux_failure)
        end
    end
    if pixels !== nothing
        # Lane 1 establishes mean/gain failure before any pixels are written.
        CUDA.sync_threads()
        valid = @inbounds iszero(frame_status[1])
        invalid_pixel = _write_pupil_pixels!(
            pixels, ordered_pixels, image, selected_indices, previous_gain, lane, valid,
        )
        # Every old-gain read precedes the commit, including on the last warp.
        invalid_output = CUDA.sync_threads_or(invalid_pixel)
        if valid && lane == 1
            if invalid_output
                @inbounds frame_status[1] = output_failure
            else
                @inbounds previous_gain[1] = candidate_gain[1]
            end
        end
    end
end
