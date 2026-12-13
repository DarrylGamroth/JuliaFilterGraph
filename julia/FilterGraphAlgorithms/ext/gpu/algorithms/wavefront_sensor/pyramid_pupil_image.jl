# Pupil reconstruction uses four normalized pupil images, with the
# previous frame's gain. These ports are distinct from the modern I4Q signal.
const PYRAMID_PUPIL_LANES = FilterGraphAlgorithms._PYRAMID_PARALLEL_SUM_LANES

@inline function _pupil_mean_partial(image, indices, mean_scale, lane, frame_valid)
    sum = 0.0f0
    sumabs = 0.0f0
    failure = Int32(0)
    index = Int(lane)
    while frame_valid && index <= length(indices)
        value = @inbounds image[indices[index]]
        if !isfinite(value)
            failure = Int32(1)
        else
            sum += value
            sumabs += abs(value)
            !isfinite(sum) && (failure = Int32(1))
            # Rescan if a serial prefix might overflow even when the tree cancels.
            abs(value) >= floatmax(Float32) * mean_scale * 0.5f0 &&
                (failure = Int32(1))
        end
        index += PYRAMID_PUPIL_LANES
    end
    return sum, sumabs, failure
end

@inline function _pupil_mean_stride!(sums, magnitudes, failures, lane, stride)
    if lane <= stride
        @inbounds begin
            sum = sums[lane] + sums[lane + stride]
            sums[lane] = sum
            magnitudes[lane] += magnitudes[lane + stride]
            failures[lane] = max(failures[lane], failures[lane + stride])
            !isfinite(sum) && (failures[lane] = Int32(1))
        end
    end
    return nothing
end

@inline function _write_pupil_pixels!(
        pixels, ordered_pixels, image, selected_indices, previous_gain, lane, valid)
    invalid = false
    if valid
        gain = @inbounds previous_gain[1]
        index = Int(lane)
        while index <= length(pixels)
            @inbounds pixel = gain * image[selected_indices[index]]
            @inbounds pixels[index] = pixel
            if ordered_pixels !== nothing
                # Dense public pixels are column-major (pupil, selected).
                # GEMV columns are pupil-major with the same selected order.
                pupil, selected = rem(index - 1, 4), div(index - 1, 4)
                @inbounds ordered_pixels[pupil * size(pixels, 2) + selected + 1] = pixel
            end
            invalid |= !isfinite(pixel)
            index += PYRAMID_PUPIL_LANES
        end
    end
    return invalid
end

# Preserve the first rejection in pupil, row, and column order.
@inline function _serial_pupil_sum(image, indices, input_failure, mean_failure)
    sum = 0.0f0
    @inbounds for entry in eachindex(indices)
        value = image[indices[entry]]
        isfinite(value) || return sum, input_failure
        sum += value
        isfinite(sum) || return sum, mean_failure
    end
    return sum, Int32(0)
end

@inline function _pupil_mean_result!(mean_output, candidate_gain, frame_status,
        image, indices, mean_scale, sum, sumabs, rescan, input_failure, mean_failure, gain_failure,
        gain_buffers=nothing, minimum_mean=nothing, flux_failure=Int32(0))
    failure = Int32(0)
    # Near cancellation or reciprocal overflow, use the CPU order.
    # The term count bound also covers larger pupil geometries.
    cancellation = max(0.01f0, 2.0f0 * eps(Float32) * Float32(length(indices)))
    if !iszero(rescan) || abs(sum) <= cancellation * sumabs ||
            abs(sum) * mean_scale < floatmin(Float32)
        sum, failure = _serial_pupil_sum(image, indices, input_failure, mean_failure)
    end
    _publish_pupil_mean!(mean_output, candidate_gain, frame_status,
        sum * mean_scale, failure, mean_failure, gain_failure, gain_buffers,
        minimum_mean, flux_failure)
    return nothing
end

@inline function _publish_pupil_mean!(mean_output, candidate_gain, frame_status,
        mean, failure, mean_failure, gain_failure, gain_buffers, minimum_mean, flux_failure)
    @inbounds begin
        if !iszero(failure)
            frame_status[1] = failure
            return nothing
        end
        if !isfinite(mean)
            frame_status[1] = mean_failure
            return nothing
        end
        if minimum_mean !== nothing && mean <= minimum_mean
            frame_status[1] = flux_failure
            return nothing
        end
        gain = mean > 0.0f0 ? inv(mean) : 0.0f0
        if !isfinite(gain)
            frame_status[1] = gain_failure
            return nothing
        end
        mean_output[1] = mean
        candidate_gain[1] = gain
        if gain_buffers !== nothing
            # When the bound excludes pixel failure, preserve this
            # exposure's gain before committing the next one. The
            # subsequent pixel launch reads only the snapshot.
            gain_buffers.current[1] = gain_buffers.committed[1]
            gain_buffers.committed[1] = gain
        end
    end
    return nothing
end

@kernel function _pyramid_pupil_mean!(
        mean_output, candidate_gain, frame_status, image, indices, mean_scale,
        input_failure, mean_failure, gain_failure, gain_buffers=nothing,
        minimum_mean=nothing, flux_failure=Int32(0),
)
    lane = @index(Local, Linear)
    sums = @localmem Float32 (PYRAMID_PUPIL_LANES,)
    magnitudes = @localmem Float32 (PYRAMID_PUPIL_LANES,)
    failures = @localmem Int32 (PYRAMID_PUPIL_LANES,)
    @uniform frame_valid = @inbounds iszero(frame_status[1])
    sum, sumabs, failure = _pupil_mean_partial(image, indices, mean_scale, lane, frame_valid)
    @inbounds begin
        sums[lane] = sum
        magnitudes[lane] = sumabs
        failures[lane] = failure
    end
    @synchronize
    for stride in (128, 64, 32, 16, 8, 4, 2, 1)
        _pupil_mean_stride!(sums, magnitudes, failures, lane, stride)
        @synchronize
    end
    if frame_valid && lane == 1
        @inbounds _pupil_mean_result!(mean_output, candidate_gain, frame_status,
            image, indices, mean_scale, sums[1], magnitudes[1], failures[1],
            input_failure, mean_failure, gain_failure, gain_buffers, minimum_mean, flux_failure)
    end
end

@kernel function _pyramid_pupil_pixels!(
        output, frame_status, image, selected_indices, previous_gain
)
    index = @index(Global, Linear)
    if index <= length(output) && @inbounds(iszero(frame_status[1]))
        # selected_indices follows the public (4, selected) matrix storage;
        # its selected axis retains the Plan's row-major mask ordering.
        @inbounds output[index] = previous_gain[1] * image[selected_indices[index]]
    end
end

@kernel function _reset_pyramid_pupil_gain!(previous_gain, candidate_gain)
    @inbounds begin
        previous_gain[1] = 0.0f0
        candidate_gain[1] = 0.0f0
    end
end

@kernel function _finalize_pyramid_pupil!(
        previous_gain, candidate_gain, frame_status, pixels, output_failure)
    lane = @index(Local, Linear)
    failures = @localmem Int32 (VALIDATION_WORKGROUP_SIZE,)
    @uniform valid = @inbounds iszero(frame_status[1])
    failure = Int32(0)
    index = Int(lane)
    while valid && index <= length(pixels)
        if !isfinite(@inbounds pixels[index])
            failure = Int32(1)
            break
        end
        index += VALIDATION_WORKGROUP_SIZE
    end
    @inbounds failures[lane] = failure
    @synchronize
    for stride in (128, 64, 32, 16, 8, 4, 2, 1)
        _reduce_validation!(failures, Int(lane), stride)
        @synchronize
    end
    # The preceding pixel kernel has finished every read of previous_gain.
    # Earlier mean/input/gain rejection keeps priority and suppresses adoption.
    if valid && lane == 1
        if @inbounds iszero(failures[1])
            @inbounds previous_gain[1] = candidate_gain[1]
        else
            @inbounds frame_status[1] = output_failure
        end
    end
end


import FilterGraphAlgorithms:
                              PyramidPupilImageF32,
                              PyramidPixelImagePlan,
                              PyramidPixelWorkspace,
                              PyramidPixelImageNonFiniteInput,
                              PyramidPixelImageNonFiniteMean,
                              PyramidPixelImageNonFiniteNormalizationGain,
                              PyramidPixelImageNonFiniteOutput,
                              PyramidPixelImageInsufficientFlux,
                              PyramidPupilReconstructorF32,
                              DenseReconstructorPlan,
                              DenseReconstructorWorkspace,
                              DenseReconstructionNonFiniteInput,
                              DenseReconstructionNonFiniteOutput,
                              PreparedAlgorithm,
                              SupportsCapture,
                              capture_support,
                              prepare_capture,
                              preflight,
                              enqueue!,
                              complete!,
                              reset!

_require_pupil_array(name, array, device) = _require_capture_array(name, array, device)
_pupil_pixel_storage(output) = output
# Compare dense parents because Base.dataids does not propagate through the
# pupil-major CUDA wrapper (originally qualified on Julia 1.12).
_pupil_mightalias(left, right) =
    Base.mightalias(_pupil_pixel_storage(left), _pupil_pixel_storage(right))
_pupil_selected_indices(output, indices) = indices
_pupil_order_kernel(backend, input) =
    _order_pyramid_pupil_pixels!(backend, PROJECTION_WORKGROUP_SIZE)
_pupil_order_buffer(device, input) = _capture_zeros(device, Float32, length(input))
struct _PupilMajorOrder end
(::_PupilMajorOrder)(output, status, input; ndrange) = nothing

_prepare_pupil_mean(device, backend, indices) =
    _pyramid_pupil_mean!(backend, PYRAMID_PUPIL_LANES)

function _prepare_pupil_mean(device, backend, indices, ordered::Bool)
    ordered && throw(
        ArgumentError("ordered pyramid pupil summation is unsupported on this capture device"),
    )
    return _prepare_pupil_mean(device, backend, indices)
end

function _prepare_pupil_mean(device, backend, indices, ordered::Bool, parallel::Bool)
    parallel && throw(
        ArgumentError("parallel pyramid pupil summation is unsupported on this capture device"),
    )
    return _prepare_pupil_mean(device, backend, indices, ordered)
end

struct PyramidPupilImage{
    Mean, Pixels, Validate, Reset, O, M, S, I, Indices, G, Floor}
    mean!::Mean
    pixels!::Pixels
    validate!::Validate
    reset!::Reset
    output::O
    mean_output::M
    frame_status::S
    image::I
    pupil_indices::Indices
    selected_indices::Indices
    previous_gain::G
    candidate_gain::G
    mean_scale::Float32
    input_failure::Int32
    mean_failure::Int32
    gain_failure::Int32
    output_failure::Int32
    minimum_mean_pupil_intensity::Floor
    flux_failure::Int32
end

function _prepare_capture(
        ::CompleteTransition,
        device,
        prepared::PreparedAlgorithm{
            PyramidPupilImageF32, <:PyramidPixelImagePlan, <:PyramidPixelWorkspace
        },
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32
)
    length(outputs) == 2 ||
        throw(ArgumentError("PyramidPupilImageF32 capture requires two outputs"))
    length(inputs) == 1 ||
        throw(ArgumentError("PyramidPupilImageF32 capture requires one input"))
    output, mean_output = outputs
    image = only(inputs)
    FilterGraphAlgorithms._validate_declared_array(
        FilterGraphAlgorithms.algorithm_format(prepared, :image),
        image,
    )
    FilterGraphAlgorithms._validate_declared_array(
        FilterGraphAlgorithms.algorithm_format(prepared, Symbol("reconstruction-pixels")),
        output,
    )
    FilterGraphAlgorithms._validate_declared_array(
        FilterGraphAlgorithms.algorithm_format(prepared, Symbol("mean-pupil-intensity")),
        mean_output,
    )
    _require_capture_array("pyramid detector image", image, device)
    _require_pupil_array("pyramid reconstruction pixels", output, device)
    _require_capture_array("pyramid mean intensity", mean_output, device)
    _require_capture_array("captured frame status", frame_status, device)
    (_pupil_mightalias(output, image) || _pupil_mightalias(mean_output, image) ||
     _pupil_mightalias(output, mean_output)) && throw(
        ArgumentError("captured pyramid pupil inputs and outputs must not overlap"),
    )

    normalization = prepared.plan.normalization
    pupil_indices, selected_indices = _pupil_image_indices(prepared.plan, size(output, 2))
    _require_capture_workgroup(device, PYRAMID_PUPIL_LANES;
        shared_memory=PYRAMID_PUPIL_LANES * (sizeof(Float32) + sizeof(Int32)))
    backend = KernelAbstractions.get_backend(_pupil_pixel_storage(output))
    return PyramidPupilImage(
        _prepare_pupil_mean(device, backend, pupil_indices, prepared.plan.ordered_sum,
            prepared.plan.parallel_sum),
        _pyramid_pupil_pixels!(backend, PROJECTION_WORKGROUP_SIZE),
        _finalize_pyramid_pupil!(backend, VALIDATION_WORKGROUP_SIZE),
        _reset_pyramid_pupil_gain!(backend, 1),
        output, mean_output, frame_status, image,
        _capture_array(device, pupil_indices),
        _capture_array(device, _pupil_selected_indices(output, vec(selected_indices))),
        _capture_array(device, prepared.workspace.reciprocal_previous_frame_mean),
        _capture_zeros(device, Float32, 1), normalization.mean_scale,
        _failure_code(node_index, PyramidPixelImageNonFiniteInput),
        _failure_code(node_index, PyramidPixelImageNonFiniteMean),
        _failure_code(node_index, PyramidPixelImageNonFiniteNormalizationGain),
        _failure_code(node_index, PyramidPixelImageNonFiniteOutput),
        prepared.plan.minimum_mean_pupil_intensity,
        _failure_code(node_index, PyramidPixelImageInsufficientFlux),
    )
end

preflight(::PyramidPupilImage) = nothing

enqueue!(captured::PyramidPupilImage) = _enqueue_pupil_image!(captured.mean!, captured)

function _enqueue_pupil_image!(mean!, captured)
    snapshot = _pupil_gain_snapshot(captured.validate!)
    gain_buffers = _pupil_gain_buffers(captured.previous_gain, snapshot)
    _enqueue_pupil_mean!(mean!, captured, gain_buffers)
    captured.pixels!(
        _pupil_pixel_storage(captured.output), captured.frame_status, captured.image,
        captured.selected_indices, snapshot === nothing ? captured.previous_gain : snapshot;
        ndrange = length(captured.output)
    )
    if snapshot === nothing
        captured.validate!(
            captured.previous_gain, captured.candidate_gain, captured.frame_status,
            _pupil_pixel_storage(captured.output), captured.output_failure;
            ndrange = VALIDATION_WORKGROUP_SIZE
        )
    end
    return nothing
end

function _enqueue_pupil_mean!(mean!, captured, gain_buffers)
    minimum_mean = captured.minimum_mean_pupil_intensity
    floor_args = minimum_mean === nothing ? () : (minimum_mean, captured.flux_failure)
    mean!(
        captured.mean_output, captured.candidate_gain, captured.frame_status,
        captured.image, captured.pupil_indices, captured.mean_scale,
        captured.input_failure, captured.mean_failure, captured.gain_failure, gain_buffers,
        floor_args...; ndrange=PYRAMID_PUPIL_LANES,
    )
    return nothing
end

function complete!(captured::PyramidPupilImage, status::Int32)
    status == captured.input_failure && return PyramidPixelImageNonFiniteInput
    status == captured.mean_failure && return PyramidPixelImageNonFiniteMean
    status == captured.gain_failure && return PyramidPixelImageNonFiniteNormalizationGain
    status == captured.output_failure && return PyramidPixelImageNonFiniteOutput
    status == captured.flux_failure && return PyramidPixelImageInsufficientFlux
    return nothing
end

function reset!(captured::PyramidPupilImage)
    captured.reset!(captured.previous_gain, captured.candidate_gain; ndrange = 1)
    return captured
end

import FilterGraphAlgorithms: _supports_validation_reuse, preserves_inputs, finite_output

# Sharing this adapter does not qualify another backend for validation reuse.
# Qualified backends preserve supplied inputs in their ordered stream.

_pupil_validation_reuse(c) =
    _supports_validation_reuse(KernelAbstractions.get_backend(c.frame_status))

preserves_inputs(c::PyramidPupilImage) = _pupil_validation_reuse(c)

# Output finiteness retains the existing runtime validation.

finite_output(c::PyramidPupilImage, ::Val{1}) = _pupil_validation_reuse(c)


@kernel function _adopt_pyramid_readout_gain!(committed_gain, candidate_gain, global_status)
    if iszero(@inbounds global_status[1])
        @inbounds committed_gain[1] = candidate_gain[1]
    end
end

function _pupil_bound(bounds::_PixelBounds, mean_scale::Float32, initial_gain::Float32;
        sample_count=nothing)
    _supported_bound_arithmetic() || return nothing
    isfinite(initial_gain) || return nothing
    isfinite(mean_scale) && mean_scale > 0 || return nothing
    iszero(bounds.magnitude) && return _FiniteBound(0.0)
    isnothing(bounds.quantum_exponent) && return nothing
    minimum_mean = if sample_count === nothing
        Float32(ldexp(Float64(mean_scale), bounds.quantum_exponent))
    else
        Float32(ldexp(1.0, bounds.quantum_exponent) / Float64(sample_count))
    end
    # Do not depend on subnormal reciprocal/flush behavior. The positive mean
    # must have a normal lower bound before the finite-output proof is selected.
    isfinite(minimum_mean) && minimum_mean >= floatmin(Float32) || return nothing
    # Any positive successful mean is at least minimum_mean: sums remain on the
    # common dyadic lattice, including cancellation and different sum orders.
    # A factor-two reciprocal envelope is deliberately wider than IEEE rounding.
    reciprocal_bound = ldexp(1.0, 1 - exponent(Float64(minimum_mean)))
    gain_bound = max(reciprocal_bound, _power_bound(abs(Float64(initial_gain))))
    product = bounds.magnitude * gain_bound
    isfinite(product) || return nothing
    magnitude = _power_bound(max(product, Float64(floatmin(Float32))))
    magnitude < Float64(floatmax(Float32)) || return nothing
    return _FiniteBound(magnitude)
end

struct _BoundedPupil{G}
    snapshot::G
    bound::_FiniteBound
end

# A paired capture reads the old gain directly throughout the frame.
_pupil_gain_buffers(old, snapshot) = snapshot === nothing || snapshot === old ?
    nothing : (; committed=old, current=snapshot)
_pupil_gain_snapshot(validation) = nothing
_pupil_gain_snapshot(validation::_BoundedPupil) = validation.snapshot
_pupil_mean_adopts_gain(mean) = false
_pupil_mean_divides_by_count(mean) = false

_capture_output_bound(c::PyramidPupilImage, ::Val{1}) =
    _pupil_output_bound(c.validate!)
_pupil_output_bound(validation) = nothing
_pupil_output_bound(validation::_BoundedPupil) = validation.bound

function _prepare_bounded_validation(c::PyramidPupilImage,
        inputs::Tuple{_PixelBounds})
    _supports_validation_reuse(KernelAbstractions.get_backend(c.frame_status)) || return c
    # Preparation is outside capture. Include the actual retained initial gain;
    # reset is zero and subsequent successful gains obey the lattice bound.
    initial_gain = only(Array(c.previous_gain))
    sample_count = _pupil_mean_divides_by_count(c.mean!) ? length(c.pupil_indices) : nothing
    bound = _pupil_bound(only(inputs), c.mean_scale, initial_gain; sample_count)
    isnothing(bound) && return c
    snapshot = _pupil_mean_adopts_gain(c.mean!) ? nothing : similar(c.previous_gain)
    validation = _BoundedPupil(snapshot, bound)
    return PyramidPupilImage(
        c.mean!, c.pixels!, validation, c.reset!, c.output, c.mean_output,
        c.frame_status, c.image, c.pupil_indices, c.selected_indices,
        c.previous_gain, c.candidate_gain, c.mean_scale,
        c.input_failure, c.mean_failure, c.gain_failure, c.output_failure,
        c.minimum_mean_pupil_intensity, c.flux_failure,
    )
end

# Detector coordinates always include the full four regions in declaration
# order. A compact input addresses the same selected pixels in that packed list.
function _pupil_image_indices(plan, selected_count; compact=false)
    regions = plan.pupil_regions
    normalization = plan.normalization
    rows, columns = regions.region_size
    pupil_indices = Int[]
    selected_indices = Matrix{Int}(undef, 4, selected_count)
    image_indices = LinearIndices(regions.image_size)
    for pupil in 1:4
        origin_row, origin_column = regions.origins[pupil]
        selected = 0
        for row in 1:rows, column in 1:columns
            index = image_indices[origin_row + row, origin_column + column]
            push!(pupil_indices, index)
            if normalization.mask[(row - 1) * columns + column]
                selected += 1
                selected_indices[pupil, selected] = compact ? length(pupil_indices) : index
            end
        end
    end
    return pupil_indices, selected_indices
end
