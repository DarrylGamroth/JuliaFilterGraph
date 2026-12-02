# Normalize a signed Float32 crop by total flux, then center it and divide by
# its sample standard deviation. One workgroup cooperates on one crop.
const CROP_NORMALIZATION_LANES = 64

# If all magnitudes fit in this range, every partial sum is exactly
# representable in Float64. The Float32 values share a binary unit at least
# smallest * 2^-24, and no partial sum exceeds n * largest in magnitude.
# Float64 holds 53 significant bits, leaving 53 − 24 = 29 bits of headroom.
@inline function _crop_sum(values, total, smallest, largest)
    if Float64(length(values)) * largest < Float64(smallest) * 0x1p29
        return total
    end
    ordered = correction = 0.0
    for i in 1:length(values)
        @inbounds ordered, correction = FilterGraphAlgorithms._compensated_add(
            ordered, correction, Float64(values[i]))
    end
    return ordered + correction
end

@inline function _crop_deviation(values, mean, squares)
    n = length(values)
    # Both FMA sums have at most n roundings of nonnegative terms. Enclose
    # either order's result and keep the CPU order at a Float32 rounding boundary.
    margin = 8eps(Float64) * n
    lower = Float32(sqrt(squares * (1 - margin) / (n - 1)))
    upper = Float32(sqrt(squares * (1 + margin) / (n - 1)))
    lower == upper && return lower

    ordered = 0.0
    for i in 1:n
        delta = Float64(@inbounds values[i]) - mean
        ordered = fma(delta, delta, ordered)
    end
    return Float32(sqrt(ordered / (n - 1)))
end

@kernel function _normalize_crop!(output, pixels, status, initial_failure, failures)
    lane = @index(Local, Linear)
    partials = @localmem Tuple{Float64,Float32,Float32} (CROP_NORMALIZATION_LANES,)
    sums = @localmem Float64 (CROP_NORMALIZATION_LANES,)
    statistics = @localmem Float64 (2,) # flux, then mean
    failure = @localmem Int32 (1,)
    if lane == 1
        @inbounds failure[1] = iszero(status[1]) ? initial_failure : status[1]
    end
    @synchronize

    # First sum the calibrated pixels, then sum their rounded flux fractions.
    for pass in 1:2
        total, smallest, largest = 0.0, Inf32, 0f0
        if @inbounds iszero(failure[1])
            for i in lane:CROP_NORMALIZATION_LANES:length(pixels)
                value = @inbounds pixels[i]
                if pass == 2
                    value /= Float32(@inbounds statistics[1])
                    @inbounds output[i] = value
                end
                total += Float64(value)
                magnitude = abs(value)
                iszero(magnitude) || (smallest = min(smallest, magnitude))
                largest = max(largest, magnitude)
            end
        end
        @inbounds partials[lane] = (total, smallest, largest)
        @synchronize
        for stride in (32, 16, 8, 4, 2, 1)
            if lane <= stride
                a, b = @inbounds partials[lane], partials[lane + stride]
                @inbounds partials[lane] = (a[1] + b[1], min(a[2], b[2]), max(a[3], b[3]))
            end
            @synchronize
        end
        if lane == 1 && @inbounds(iszero(failure[1]))
            total, smallest, largest = @inbounds partials[1]
            if !isfinite(total)
                @inbounds failure[1] = pass == 1 ? failures.nonfinite : failures.deviation
            elseif pass == 1
                flux = Float32(_crop_sum(pixels, total, smallest, largest))
                @inbounds statistics[1] = flux
                if !(isfinite(flux) && flux > 0f0)
                    @inbounds failure[1] = failures.flux
                end
            else
                @inbounds statistics[2] = _crop_sum(output, total, smallest, largest) / length(output)
            end
        end
        @synchronize
    end

    squares = 0.0
    if @inbounds iszero(failure[1])
        for i in lane:CROP_NORMALIZATION_LANES:length(output)
            delta = Float64(@inbounds output[i]) - (@inbounds statistics[2])
            squares = fma(delta, delta, squares)
        end
    end
    @inbounds sums[lane] = squares
    @synchronize
    for stride in (32, 16, 8, 4, 2, 1)
        _reduce_sum!(sums, Int(lane), stride)
        @synchronize
    end
    if lane == 1 && @inbounds(iszero(failure[1]))
        deviation = @inbounds _crop_deviation(output, statistics[2], sums[1])
        @inbounds sums[1] = deviation
        if !(isfinite(deviation) && deviation > 0f0)
            @inbounds failure[1] = failures.deviation
        end
    end
    @synchronize
    if @inbounds iszero(failure[1])
        for i in lane:CROP_NORMALIZATION_LANES:length(output)
            @inbounds output[i] = Float32(Float64(output[i]) - statistics[2]) / Float32(sums[1])
        end
    elseif lane == 1
        @inbounds status[1] = failure[1]
    end
end

# The caller binds both arrays and the separate Int32 frame status on one device.
# The crop and output may have different shapes with the same linear pixel order.
function _capture_crop_normalization(backend, output::AbstractArray{Float32},
        pixels::AbstractArray{Float32}, status, initial_failure, failures)
    Base.require_one_based_indexing(output, pixels)
    _capture_arrays_overlap(output, pixels) &&
        throw(ArgumentError("crop normalization requires separate input and output buffers"))
    length(output) == length(pixels) >= 2 ||
        throw(DimensionMismatch("crop normalization needs equally sized buffers with at least two pixels"))
    return CapturedKernel(_normalize_crop!(backend, CROP_NORMALIZATION_LANES),
        (output, pixels, status, initial_failure, failures), CROP_NORMALIZATION_LANES)
end
