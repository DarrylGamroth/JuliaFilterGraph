# CUDA retains its pupil-major storage layout and native warp reduction.
# Detector indexing, certificates and state adoption are shared.
include("pyramid_pupil_mean.jl")

# Qualified internal representation: logical (4,N), dense parent (N,4).
# Only the unexported pupil→reconstructor edge opts into this layout.
const _PupilMajorPixels = PermutedDimsArray{Float32,2,(2,1),(2,1),<:CUDA.CuArray}

function _require_pupil_array(name, array::_PupilMajorPixels, device::CUDA.CuDevice)
    return _require_capture_array(name, parent(array), device)
end

_pupil_pixel_storage(output::_PupilMajorPixels) = parent(output)

_pupil_selected_indices(output::_PupilMajorPixels, indices) =
    vec(permutedims(reshape(indices, size(output))))

struct _PupilMajorOrder end
(::_PupilMajorOrder)(output, status, input; ndrange) = nothing

_pupil_order_kernel(backend, input::_PupilMajorPixels) = _PupilMajorOrder()

_pupil_order_buffer(device, input::_PupilMajorPixels) = reshape(parent(input), length(input))

_prepare_ordered_pupil_output(pupil, reconstructor) = nothing

function _prepare_ordered_pupil_output(pupil::PyramidPupilImage{<:_PupilMean{true}}, reconstructor)
    pixels = pupil.output
    pixels isa CUDA.CuArray{Float32,2} && size(pixels, 1) == 4 || return nothing
    reconstructor isa PyramidPupilReconstruction || return nothing
    reconstructor.input === pixels && reconstructor.frame_status === pupil.frame_status ||
        return nothing
    ordered = reconstructor.ordered_input
    ordered isa CUDA.CuArray{Float32,1} && length(ordered) == length(pixels) || return nothing
    mean = _PupilMean{true}(pupil.mean!.kernel!, pupil.mean!.mapping, ordered)
    producer = PyramidPupilImage(
        mean, pupil.pixels!, pupil.validate!, pupil.reset!, pixels, pupil.mean_output,
        pupil.frame_status, pupil.image, pupil.pupil_indices, pupil.selected_indices,
        pupil.previous_gain, pupil.candidate_gain, pupil.mean_scale,
        pupil.input_failure, pupil.mean_failure, pupil.gain_failure, pupil.output_failure,
    )
    consumer = PyramidPupilReconstruction(
        reconstructor.validate_input!, _PupilMajorOrder(), reconstructor.projection,
        reconstructor.validate_output!, reconstructor.output, reconstructor.frame_status,
        pixels, ordered, reconstructor.input_failure, reconstructor.output_failure,
    )
    return producer, consumer
end
