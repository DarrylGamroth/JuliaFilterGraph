# Empty policy values also pass to device kernels without array adaptation.
struct NoSlew end
struct IndependentSlew end
struct _FlushedSlew end

_pdm_slew_policy(::Nothing) = NoSlew()
_pdm_slew_policy(::AbstractVector) = IndependentSlew()

_pdm_cpu_slew(slew::NoSlew) = slew
_pdm_cpu_slew(slew::IndependentSlew) = get_zero_subnormals() ? _FlushedSlew() : slew

@inline _pdm_current(::NoSlew, committed, target, limit) = target
@inline _pdm_current(::IndependentSlew, committed, target, limit) = _move_toward(
    committed, target, limit)

# Order stored finite values without flushing subnormal operands. Both zeros
# have key zero, so changing the sign of a zero is not considered motion.
@inline function _pdm_order(value::Union{Float32,Float64})
    bits = reinterpret(Signed, value)
    return bits < 0 ? typemin(bits) - bits : bits
end

@inline _pdm_clamp(slew, value, lower, upper) = clamp(value, lower, upper)

@inline function _pdm_clamp(::_FlushedSlew, value, lower, upper)
    key = _pdm_order(value)
    key < _pdm_order(lower) && return lower
    key > _pdm_order(upper) && return upper
    return value
end

@inline function _pdm_current(::_FlushedSlew, current::T, target::T, limit::T) where {T<:Union{Float32,Float64}}
    current_key, target_key = _pdm_order(current), _pdm_order(target)
    (iszero(_pdm_order(limit)) || current_key == target_key) && return current
    increasing = target_key > current_key
    limited = _exact_slew_bound(current, increasing ? limit : -limit, increasing)
    limited_key = _pdm_order(limited)
    reached = increasing ? limited_key >= target_key : limited_key <= target_key
    return reached ? target : limited
end

@inline function _exact_slew_bound(current::T, step::T, increasing) where {T<:Union{Float32,Float64}}
    current_sig, current_exp, current_sign = Base.decompose(current)
    step_sig, step_exp, step_sign = Base.decompose(step)
    precision = Base.significand_bits(T) + 1
    if abs(current_exp - step_exp) > precision
        # The smaller addend cannot reach either neighbor of the larger one.
        larger, smaller_sig, smaller_sign = current_exp > step_exp ?
            (current, step_sig, step_sign) : (step, current_sig, current_sign)
        if !iszero(smaller_sig) && (increasing ? smaller_sign < 0 : smaller_sign > 0)
            return increasing ? prevfloat(larger) : nextfloat(larger)
        end
        return larger
    end

    # Comparable exponents need at most 107 bits for the exact Float64 sum.
    exponent = min(current_exp, step_exp)
    first = Int128(current_sign * current_sig) << (current_exp - exponent)
    second = Int128(step_sign * step_sig) << (step_exp - exponent)
    coefficient = first + second
    iszero(coefficient) && return current + step
    return _round_slew_bound(T, coefficient, exponent, increasing)
end

@inline function _round_slew_bound(::Type{T}, coefficient::Int128, exponent, increasing) where {T<:Union{Float32,Float64}}
    negative = coefficient < 0
    magnitude = abs(coefficient)
    fraction_bits = Base.significand_bits(T)
    discarded = max(0, 127 - leading_zeros(magnitude) - fraction_bits)
    significand = magnitude >> discarded
    if negative == increasing && (significand << discarded) != magnitude
        significand += 1
    end
    exponent += discarded

    # Encode the rounded value directly. A floating-point conversion could
    # flush a subnormal result again.
    top_bit = 127 - leading_zeros(significand)
    exponent_field = exponent + top_bit + Base.exponent_bias(T)
    if exponent_field >= Base.exponent_raw_max(T)
        return negative ? -floatmax(T) : floatmax(T)
    elseif exponent_field <= 0
        fraction = significand << (exponent - Base.exponent_min(T) + fraction_bits)
        exponent_field = 0
    else
        fraction = (significand << (fraction_bits - top_bit)) & Base.significand_mask(T)
    end
    U = Base.uinttype(T)
    bits = (U(exponent_field) << fraction_bits) | U(fraction)
    return reinterpret(T, negative ? bits | Base.sign_mask(T) : bits)
end
