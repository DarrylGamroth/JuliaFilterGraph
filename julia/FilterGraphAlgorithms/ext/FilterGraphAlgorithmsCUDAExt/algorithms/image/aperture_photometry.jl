# One warp per aperture. Scan peaks and errors in detector order. Reduce
# independent row sums across the warp before each recentering decision.
struct ApertureImage{A}
    pixels::A
    lane::Int
end

struct ApertureDisk{A}
    image::A
    x::Float64
    y::Float64
    radius::Float64
end

# One batch covers up to 32 rows of a column. Use inclusive integer
# bounds so the warp avoids mixed Int/Float64 comparisons on each step.
@inline function Base.iterate(d::ApertureDisk,
        state=(ceil(Int, d.x-d.radius), ceil(Int, d.y-d.radius)))
    col, base = state
    last_row = floor(Int, d.y + d.radius)
    if base > last_row
        base = ceil(Int, d.y-d.radius)
        col += 1
    end
    col <= floor(Int, d.x + d.radius) || return nothing
    row = base + d.image.lane - 1
    distance = (col-d.x)^2 + (row-d.y)^2
    active = row <= last_row && distance <= d.radius^2
    pixel = active ? Float64(d.image.pixels[row, col]) : 0.0
    return (; col, base, active, pixel, distance), (col, base + 32)
end

@inline _aperture_mask(active) = CUDA.vote_ballot_sync(CUDA.FULL_MASK, active)

@inline function _aperture_failure(batch, saturation)
    invalid = _aperture_mask(batch.active && !isfinite(batch.pixel))
    saturated = _aperture_mask(batch.active && batch.pixel >= saturation)
    iszero(invalid | saturated) && return 0
    return trailing_zeros(invalid) <= trailing_zeros(saturated) ? 1 : 2
end

@inline function FilterGraphAlgorithms._aperture_peak(u::ApertureImage, p, px, py)
    x, y, peak = px, py, -Inf
    for batch in ApertureDisk(u, px, py, p.search)
        code = _aperture_failure(batch, p.saturation)
        iszero(code) || return code, x, y
        mask = _aperture_mask(batch.active && batch.pixel > peak)
        while !iszero(mask)
            source = trailing_zeros(mask) + 1
            v = CUDA.shfl_sync(CUDA.FULL_MASK, batch.pixel, source)
            if v > peak
                x, y, peak = Float64(batch.col), Float64(batch.base+source-1), v
            end
            mask &= mask - UInt32(1)
        end
    end
    return 0, x, y
end

@inline function _aperture_sum(value, lane)
    row = lane - 1
    value += CUDA.shfl_sync(CUDA.FULL_MASK, value, xor(row, 16) + 1)
    value += CUDA.shfl_sync(CUDA.FULL_MASK, value, xor(row, 8) + 1)
    value += CUDA.shfl_sync(CUDA.FULL_MASK, value, xor(row, 4) + 1)
    value += CUDA.shfl_sync(CUDA.FULL_MASK, value, xor(row, 2) + 1)
    value += CUDA.shfl_sync(CUDA.FULL_MASK, value, xor(row, 1) + 1)
    return value
end

@inline function FilterGraphAlgorithms._aperture_statistics(u::ApertureImage, p, x, y)
    disk = ApertureDisk(u, x, y, p.background)
    # The validation pass also produces final moments for a zero annulus.
    # Otherwise repeat with the measured mean and centered variance.
    bg = moment = 0.0
    nbg = 0
    first = true
    while true
        sums = ntuple(_ -> 0.0, Val(7))
        total = 0.0
        n = 0
        nonzero = false
        for batch in disk
            inside = batch.active && batch.distance <= p.aperture^2
            annulus = batch.active && !inside
            if first
                code = _aperture_failure(batch, p.saturation)
                iszero(code) || return code, bg, 0.0, 0, 0, sums
                nbg += count_ones(_aperture_mask(annulus))
                if annulus
                    total += batch.pixel
                end
                # Discard provisional moments as soon as the warp needs a second pass.
                nonzero |= !iszero(_aperture_mask(annulus && !iszero(batch.pixel)))
                nonzero && continue
            elseif annulus
                moment += (batch.pixel - bg)^2
            end
            n += count_ones(_aperture_mask(inside))
            if inside && batch.pixel != bg
                sums = FilterGraphAlgorithms._add_aperture_pixel(sums, batch.pixel - bg,
                    batch.col - x, batch.base + u.lane - 1 - y)
            end
        end
        if !nonzero
            totals = map(v -> _aperture_sum(v, u.lane), sums)
            return 0, bg, _aperture_sum(moment, u.lane), nbg, n, totals
        end
        bg = _aperture_sum(total, u.lane) / nbg
        first = false
    end
end

@kernel function _warp_photometry!(out, image, predictions, settings, status)
    k = @index(Group, Linear)
    lane = @index(Local, Linear)
    if iszero(@inbounds status[1])
        i = 7 * (k - 1)
        if lane == 1
            @inbounds for j in 2:7
                out[i+j] = NaN
            end
        end
        code = FilterGraphAlgorithms._measure_aperture!(out, i, settings,
            ApertureImage(image, Int(lane)), nothing, predictions[k], Val(false), lane == 1)
        if lane == 1
            @inbounds out[i+1] = code
        end
    end
end

function _aperture_capture(device::CUDA.CuDevice, backend, args, count)
    _require_capture_workgroup(device, 32; warp_width=32)
    return CapturedKernel(_warp_photometry!(backend, 32), args, 32count)
end
