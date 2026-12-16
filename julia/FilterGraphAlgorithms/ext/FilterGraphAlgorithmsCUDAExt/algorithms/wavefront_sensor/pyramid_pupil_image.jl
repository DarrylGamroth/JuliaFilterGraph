# CUDA retains its pupil-major storage layout and native warp reduction.
# Detector indexing, certificates and state adoption are shared.
include("pyramid_pupil_mean.jl")

# Qualified internal representation: logical (4,N), dense parent (N,4).
# Only the unexported pupil→reconstructor edge opts into this layout.
const _PupilMajorPixels = PermutedDimsArray{Float32,2,(2,1),(2,1),<:CUDA.CuArray}

_can_write_pupil_order(::CUDA.CuArray{Float32,2}, ::CUDA.CuArray{Float32,1}) = true

_with_ordered_pupil_pixels(mean::_PupilMean{true}, ordered) =
    _PupilMean{true}(mean.kernel!, mean.mapping, ordered)

function _enqueue_ordered_pupil_mean_with_gain!(pupil::PyramidPupilImage)
    snapshot = _pupil_gain_snapshot(pupil.validate!)
    gain_buffers = _pupil_gain_buffers(pupil.previous_gain, snapshot)
    _enqueue_pupil_mean!(pupil.mean!, pupil, gain_buffers)
    return nothing
end

function _enqueue_previous_pupil_pixels!(pupil::PyramidPupilImage)
    pupil.pixels!(
        _pupil_pixel_storage(pupil.output), pupil.frame_status, pupil.image,
        pupil.selected_indices, pupil.previous_gain; ndrange=length(pupil.output),
    )
    return nothing
end

_compact_mean(mean, indices) = mean
function _compact_mean(mean::_PupilMean{Fused}, indices) where {Fused}
    # The short FP32 path sorts by physical address. Remap this permutation
    # without changing the arithmetic order or coalescing duplicate samples.
    mapping = CUDA.CuArray(Int32.(sortperm(indices)))
    return _PupilMean{Fused}(mean.kernel!, mapping, mean.ordered_pixels)
end

function _compact_pupil_input(calibration, pupil::PyramidPupilImage, cal_plan, pupil_plan)
    indices, selected = _pupil_image_indices(pupil_plan, size(pupil.output, 2); compact=true)
    length(indices) < length(calibration.input) || return nothing
    raw = CUDA.zeros(UInt16, length(indices))
    image = CUDA.zeros(Float32, length(indices))
    compact = PixelCalibration(
        calibration.calibrate!, image, CUDA.CuArray(cal_plan.flat[indices]),
        CUDA.CuArray(cal_plan.background[indices]), raw,
        calibration.frame_status, calibration.bounds, calibration.neutral,
    )
    # Both captures share publication, validation and recurrence storage.
    # Only the calibrated input and the two address maps change.
    reader = PyramidPupilImage(
        _compact_mean(pupil.mean!, indices), pupil.pixels!, pupil.validate!, pupil.reset!,
        pupil.output, pupil.mean_output, pupil.frame_status, image,
        CUDA.CuArray(collect(eachindex(indices))),
        CUDA.CuArray(_pupil_selected_indices(pupil.output, vec(selected))),
        pupil.previous_gain, pupil.candidate_gain, pupil.mean_scale,
        pupil.input_failure, pupil.mean_failure, pupil.gain_failure, pupil.output_failure,
        pupil.minimum_mean_pupil_intensity, pupil.flux_failure,
    )
    return (; indices, compact, reader)
end
