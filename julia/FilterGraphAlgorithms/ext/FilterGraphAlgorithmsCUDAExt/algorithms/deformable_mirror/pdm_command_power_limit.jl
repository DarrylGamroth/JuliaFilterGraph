const POWER_LANES = 256

function _power_gain_kernel(device::CUDA.CuDevice, args, count)
    count < POWER_LANES && return _control_kernel(_pdm_power_gain!, args, 1; lanes=1)
    _require_capture_workgroup(device, POWER_LANES;
        warp_width=32, shared_memory=POWER_LANES ÷ 32 * sizeof(Float64))
    return _control_kernel(_cuda_power_gain!, args, POWER_LANES; lanes=POWER_LANES)
end

@inline function _power_sum!(sums, lane, partial)
    for step in (16, 8, 4, 2, 1)
        partial += CUDA.shfl_down_sync(CUDA.FULL_MASK, partial, step)
    end
    if (lane - 1) % 32 == 0
        @inbounds sums[(lane - 1) ÷ 32 + 1] = partial
    end
    CUDA.sync_threads()
    total = 0.0
    @inbounds for i in eachindex(sums)
        total += sums[i]
    end
    CUDA.sync_threads()
    return total
end

# The Float32 bound is integral in units of 2^(floor(log2(power)) - 48).
# Near it the sum is below 2^50 units, so Float64 adds the integer parts
# exactly. Each positive remainder is strictly less than one unit.
@inline function _near_power_fits(sums, lane, requested, gain, power)
    unit = reinterpret(Float64, (reinterpret(UInt64, power) & 0x7ff0000000000000) - (UInt64(48) << 52))
    limit = power / unit
    whole = 0.0
    tails = 0.0
    @inbounds for i in lane:POWER_LANES:length(requested)
        value = _pdm_power_product(requested[i], gain)
        units = abs2(Float64(value)) / unit
        integer = floor(units)
        whole += integer
        tails += integer < units
    end
    lower = _power_sum!(sums, lane, whole)
    upper = lower + _power_sum!(sums, lane, tails)
    upper <= limit && return true
    lower >= limit && return false
    return nothing
end

# If the gain interval straddles a rounding midpoint, recover the
# reference seed. Each warp loads a tile together and sums it in order.
@inline function _ordered_power(lane, requested)
    total = 0.0
    @inbounds for start in 1:32:length(requested)
        i = start + (lane - 1) % 32
        term = i <= length(requested) ? abs2(Float64(requested[i])) : 0.0
        for source in 1:32
            total += CUDA.shfl_sync(CUDA.FULL_MASK, term, source)
        end
    end
    return total
end

# A negative result requests the original ordered search. Only reject
# nonfinite input, never a finite vector with an ambiguous rounded norm.
@inline function _parallel_power_gain(sums, lane, requested, power)
    n = length(requested)
    guard = 2eps(Float64) * n
    partial = 0.0
    @inbounds for i in lane:POWER_LANES:n
        partial += abs2(Float64(requested[i]))
    end
    total = _power_sum!(sums, lane, partial)
    isfinite(total) || return NaN
    guard >= 0.001 && return -1.0
    (iszero(total) || total < power * (1 - guard)) && return 1.0
    iszero(power) && return 0.0
    if total <= power * (1 + guard)
        fits = _near_power_fits(sums, lane, requested, 1.0, power)
        isnothing(fits) && return -1.0
        fits && return 1.0
    end

    # For u = eps/2 and n*u < 0.00025 each sum has relative error
    # ≤ n*u/(1-n*u). The square root bounds the relative difference
    # by 1.01*n*u plus <16*u for division, sqrt, the two corrections
    # and endpoint rounding. Every rounded command must agree.
    radius = eps(Float64) * n
    gain = min(1.0, sqrt(power / total))
    factors = (1.0, 1.0 - eps(Float32) / 2, 1.0 - eps(Float32))
    attempt = 1
    while attempt <= length(factors)
        @inbounds gain *= factors[attempt]
        attempt += 1
        lo = gain * (1 - radius)
        hi = gain * (1 + radius)
        energy = 0.0
        @inbounds for i in lane:POWER_LANES:n
            low = _pdm_power_product(requested[i], lo)
            high = _pdm_power_product(requested[i], hi)
            if !isequal(low, high)
                # A finite Float32 vector cannot overflow this Float64 sum.
                energy = Inf
                break
            end
            energy += abs2(Float64(low))
        end
        projected = _power_sum!(sums, lane, energy)
        projected < power * (1 - guard) && return gain
        if !isfinite(projected)
            # With identical endpoints the second pass cannot straddle.
            gain = min(1.0, sqrt(power / _ordered_power(lane, requested)))
            radius = 0.0
            attempt = 1
            continue
        end
        if projected <= power * (1 + guard)
            fits = _near_power_fits(sums, lane, requested, gain, power)
            isnothing(fits) && return -1.0
            fits && return gain
        end
    end
    return -1.0
end

@kernel function _cuda_power_gain!(gain, status, requested, max_power, failure)
    lane = Int(@index(Local, Linear))
    sums = @localmem Float64 (POWER_LANES ÷ 32,)
    @uniform active = @inbounds iszero(status[1])
    if active
        value = _parallel_power_gain(sums, lane, requested, Float64(max_power))
        if lane == 1
            if value < 0
                value = _pdm_command_power_gain(requested, max_power, Val(false))
            end
            if isfinite(value)
                @inbounds gain[1] = value
            else
                @inbounds status[1] = failure
            end
        end
    end
end
