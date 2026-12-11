# Both device backends expose a logical (4, selected) matrix over a dense
# (selected, 4) parent on a private pupil-to-reconstructor route.
_require_pupil_array(name, array::_PupilMajorPixels, device::DeviceType) =
    _require_capture_array(name, parent(array), device)
_pupil_pixel_storage(output::_PupilMajorPixels) = parent(output)
_pupil_selected_indices(output::_PupilMajorPixels, indices) =
    vec(permutedims(reshape(indices, size(output))))
_pupil_order_kernel(backend, input::_PupilMajorPixels) = _PupilMajorOrder()
_pupil_order_buffer(device, input::_PupilMajorPixels) = reshape(parent(input), length(input))

_can_write_pupil_order(pixels, ordered) = false
_with_ordered_pupil_pixels(mean, ordered) = nothing
_prepare_ordered_pupil_output(pupil, reconstructor) = nothing

function _prepare_ordered_pupil_output(pupil::PyramidPupilImage, reconstructor::PyramidPupilReconstruction)
    pixels, ordered = pupil.output, reconstructor.ordered_input
    _can_write_pupil_order(pixels, ordered) || return nothing
    size(pixels, 1) == 4 && length(ordered) == length(pixels) || return nothing
    reconstructor.input === pixels && reconstructor.frame_status === pupil.frame_status ||
        return nothing
    mean = _with_ordered_pupil_pixels(pupil.mean!, ordered)
    isnothing(mean) && return nothing
    producer = PyramidPupilImage(
        mean, pupil.pixels!, pupil.validate!, pupil.reset!, pixels, pupil.mean_output,
        pupil.frame_status, pupil.image, pupil.pupil_indices, pupil.selected_indices,
        pupil.previous_gain, pupil.candidate_gain, pupil.mean_scale,
        pupil.input_failure, pupil.mean_failure, pupil.gain_failure, pupil.output_failure,
        pupil.minimum_mean_pupil_intensity, pupil.flux_failure,
    )
    consumer = PyramidPupilReconstruction(
        reconstructor.validate_input!, _PupilMajorOrder(), reconstructor.projection,
        reconstructor.validate_output!, reconstructor.output, reconstructor.frame_status,
        pixels, ordered, reconstructor.input_failure, reconstructor.output_failure,
    )
    return producer, consumer
end
