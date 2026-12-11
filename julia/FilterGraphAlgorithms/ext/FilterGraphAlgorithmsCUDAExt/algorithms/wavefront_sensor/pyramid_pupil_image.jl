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
    gain_buffers = (; committed=pupil.previous_gain, current=snapshot)
    pupil.mean!(
        pupil.mean_output, pupil.candidate_gain, pupil.frame_status,
        pupil.image, pupil.pupil_indices, pupil.mean_scale,
        pupil.input_failure, pupil.mean_failure, pupil.gain_failure, gain_buffers;
        ndrange=PYRAMID_PUPIL_LANES,
    )
    return nothing
end

function _enqueue_previous_pupil_pixels!(pupil::PyramidPupilImage)
    pupil.pixels!(
        _pupil_pixel_storage(pupil.output), pupil.frame_status, pupil.image,
        pupil.selected_indices, pupil.previous_gain; ndrange=length(pupil.output),
    )
    return nothing
end
