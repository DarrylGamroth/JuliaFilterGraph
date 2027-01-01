# The capture owner binds the same on-device arrays throughout replay.
const ApertureMeasurement = Union{AperturePhotometryF32, AperturePhotometryU16}
const DetectorMeasurement = Union{ApertureMeasurement, RegionExtractionF32, PyramidPupilFluxU16F64,
    WeightedCenterOfGravityF32, ShackHartmannSummaryF32}

capture_support(::Type{D}, ::DeviceType) where {D<:DetectorMeasurement} = SupportsCapture()

function prepare_capture(::CompleteTransition, device::DeviceType, p::PreparedAlgorithm{D},
        outputs::Tuple, inputs::Tuple, status, ::Int32) where {D<:DetectorMeasurement}
    _check_capture_ports(device, p, outputs, inputs, status)
    backend = KernelAbstractions.get_backend(first(outputs))
    return _capture_detector_measurement(D, device, backend, p.plan, outputs, inputs, status)
end

@kernel function _extract_detector_regions!(out, image, origins, status)
    i = @index(Global, Linear)
    if iszero(@inbounds status[1])
        region, row, column = Tuple(CartesianIndices(out)[i])
        @inbounds begin
            r, c = origins[region]
            out[i] = image[r + row, c + column]
        end
    end
end

function _capture_detector_measurement(::Type{RegionExtractionF32}, device, backend,
        plan, outputs, inputs, status)
    out = only(outputs)
    length(plan.origins) == size(out, 1) && plan.region_size == Base.tail(size(out)) ||
        throw(DimensionMismatch("detector region geometry must match the output"))
    origins = _device_region_origins(device, plan, only(inputs))
    return CapturedKernel(_extract_detector_regions!(backend, 128),
        (out, only(inputs), origins, status), length(out))
end

function _device_region_origins(device, plan, image)
    rows, columns = size(image)
    height, width = plan.region_size
    rows >= height > 0 && columns >= width > 0 || throw(DimensionMismatch("invalid detector region size"))
    for (r, c) in plan.origins
        0 <= r <= rows - height && 0 <= c <= columns - width ||
            throw(ArgumentError("detector region extends outside input"))
    end
    return _capture_array(device, plan.origins)
end

const PYRAMID_PUPIL_FLUX_LANES = 128
_pupil_flux_kernel(device, backend) = (_pupil_flux!(backend, PYRAMID_PUPIL_FLUX_LANES),
    PYRAMID_PUPIL_FLUX_LANES)

@inline function _pupil_partial(raw, origins, region_size, status, pupil, lane, lanes,
        ::Val{N}) where {N}
    total = zero(UInt64)
    if iszero(@inbounds status[1])
        @inbounds begin
            r, c = origins[pupil]
            rows, columns = region_size
            for pixel in (lane - 1):lanes:(rows * columns - 1)
                column, row = divrem(pixel, iszero(N) ? rows : N)
                total += UInt64(raw[r + row + 1, c + column + 1])
            end
        end
    end
    return total
end

@kernel function _pupil_flux!(out, raw, origins, region_size, status, ::Val{N}) where {N}
    lane = @index(Local, Linear)
    pupil = @index(Group, Linear)
    sums = @localmem UInt64 (PYRAMID_PUPIL_FLUX_LANES,)
    total = _pupil_partial(raw, origins, region_size, status, pupil, lane,
        PYRAMID_PUPIL_FLUX_LANES, Val(N))
    @inbounds sums[lane] = total
    @synchronize
    for stride in (64, 32, 16, 8, 4, 2, 1)
        _reduce_sum!(sums, Int(lane), stride)
        @synchronize
    end
    # Preparation bounds every nonnegative partial and the final sum by 2^53.
    if lane == 1 && iszero(@inbounds status[1])
        @inbounds out[pupil] = Float64(sums[1])
    end
end

function _capture_detector_measurement(::Type{PyramidPupilFluxU16F64}, device, backend,
        plan, outputs, inputs, status)
    regions = plan.regions
    length(regions.origins) == length(only(outputs)) || throw(DimensionMismatch("invalid pupil count"))
    origins = _device_region_origins(device, regions, only(inputs))
    kernel, lanes = _pupil_flux_kernel(device, backend)
    _require_capture_workgroup(device, lanes;
        shared_memory=PYRAMID_PUPIL_FLUX_LANES * sizeof(UInt64))
    # Choose a fixed divisor only for small, frequently reused pupil heights.
    height = first(regions.region_size)
    divisor = Val(height <= 64 ? height : 0)
    return CapturedKernel(kernel,
        (only(outputs), only(inputs), origins,
            regions.region_size, status, divisor), length(regions.origins) * lanes)
end

@kernel function _weighted_centroid!(centroid, flux, valid, pixels, x, y, weights, settings, status)
    i = @index(Global, Linear)
    if i == 1 && iszero(@inbounds status[1])
        FilterGraphAlgorithms._weighted_centroid!(centroid, flux, valid, pixels, x, y, weights,
            settings[1], settings[2], !iszero(settings[4]), settings[5], settings[3])
    end
end

function _capture_detector_measurement(::Type{WeightedCenterOfGravityF32}, device, backend,
        plan, outputs, inputs, status)
    length(plan.weights) == length(plan.x_coordinates) == length(plan.y_coordinates) == length(only(inputs)) ||
        throw(DimensionMismatch("centroid coordinates and weights must match the selected pixels"))
    settings = _capture_array(device, collect(_cog_settings(plan)))
    kernel = CapturedKernel(_weighted_centroid!(backend, 1), (outputs..., only(inputs),
        _capture_array(device, plan.x_coordinates), _capture_array(device, plan.y_coordinates),
        _capture_array(device, plan.weights), settings, status), 1)
    return CapturedCenterOfGravity((kernel,), settings)
end

# Stage a small complete frame cooperatively. The ordered Float64 sum
# sees the same subapertures as the CPU, including invalid rows.
const SUMMARY_LANES = 256

@kernel function _summarize_tile!(summary, slopes, flux, validity, n, status)
    lane = @index(Local, Linear)
    # The six readers use different shared banks and each accumulates
    # one diagnostic in detector order. Pad inactive rows with zeros.
    terms = @localmem Float64 (SUMMARY_LANES + 1, 6)
    @uniform active = @inbounds iszero(status[1])
    @inbounds if active && lane <= n && validity[lane]
        x = Float64(slopes[lane, 1])
        y = Float64(slopes[lane, 2])
        terms[lane, 1] = 1.0
        terms[lane, 2] = Float64(flux[lane])
        terms[lane, 3] = x
        terms[lane, 4] = y
        terms[lane, 5] = x * x
        terms[lane, 6] = y * y
    else
        for field in 1:6
            terms[lane, field] = 0.0
        end
    end
    @synchronize
    if lane <= 6
        total = 0.0
        @inbounds for i in 1:SUMMARY_LANES
            total += terms[i, lane]
        end
        @inbounds terms[SUMMARY_LANES + 1, lane] = total
    end
    @synchronize
    if active && lane == 1
        @inbounds FilterGraphAlgorithms._publish_shack_hartmann_summary!(summary, n,
            terms[SUMMARY_LANES + 1, 1], terms[SUMMARY_LANES + 1, 2],
            terms[SUMMARY_LANES + 1, 3], terms[SUMMARY_LANES + 1, 4],
            terms[SUMMARY_LANES + 1, 5], terms[SUMMARY_LANES + 1, 6])
    end
end

@kernel function _summarize_subapertures!(summary, slopes, flux, validity, n, status)
    i = @index(Global, Linear)
    if i == 1 && iszero(@inbounds status[1])
        FilterGraphAlgorithms._shack_hartmann_summary!(summary, slopes, flux, validity, n)
    end
end

function _capture_detector_measurement(::Type{ShackHartmannSummaryF32}, device, backend,
        plan, outputs, inputs, status)
    plan.subaperture_count == length(inputs[2]) || throw(DimensionMismatch("invalid subaperture count"))
    if plan.subaperture_count <= SUMMARY_LANES
        _require_capture_workgroup(device, SUMMARY_LANES;
            shared_memory=(SUMMARY_LANES + 1) * 6 * sizeof(Float64))
        return CapturedKernel(_summarize_tile!(backend, SUMMARY_LANES),
            (only(outputs), inputs..., plan.subaperture_count, status), SUMMARY_LANES)
    end
    return CapturedKernel(_summarize_subapertures!(backend, 1),
        (only(outputs), inputs..., plan.subaperture_count, status), 1)
end

_aperture_capture(device, backend, args, count) =
    CapturedKernel(_aperture_photometry!(backend, 32), args, count)

# One work item owns a seven-value record. Preserve the CPU traversal order
# for tied peaks, annular variance and iterative recentering.
@kernel function _aperture_photometry!(out, image, predictions, settings, status)
    k = @index(Global, Linear)
    if iszero(@inbounds status[1])
        i = 7 * (k - 1)
        @inbounds for j in 2:7
            out[i+j] = NaN
        end
        code = FilterGraphAlgorithms._measure_aperture!(out, i, settings,
            image, nothing, predictions[k], Val(false))
        @inbounds out[i+1] = code
    end
end

function _capture_detector_measurement(::Type{D}, device, backend,
        plan, outputs, inputs, status) where {D<:ApertureMeasurement}
    p = plan.active
    image, out = only(inputs), only(outputs)
    size(image) == p.shape && length(out) == 7length(p.predictions) ||
        throw(DimensionMismatch("aperture geometry does not match detector ports"))
    settings = (; p.search, p.aperture, p.background, p.snr, p.minor, p.saturation)
    predictions = _capture_array(device, p.predictions)
    return _aperture_capture(device, backend,
        (out, image, predictions, settings, status), length(predictions))
end
