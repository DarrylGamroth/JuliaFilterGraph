# A full scan of strided frame data can use SIMD. Keep short-circuit
# traversal for other storage, including lazy array wrappers.
@inline _all_finite(values) = all(isfinite, values)
@inline _all_finite(values::StridedArray) = mapreduce(isfinite, &, values; init=true)

# Workspaces own the partial sums. A lane visits the same logical samples
# regardless of SIMD width. Only the independent lanes can be reordered.
@inline function _sum_lanes!(lanes)
    Base.require_one_based_indexing(lanes)
    ispow2(length(lanes)) || throw(ArgumentError("expected a power of two lanes"))
    stride = length(lanes) ÷ 2
    while stride > 0
        @inbounds @simd for lane in 1:stride
            lanes[lane] += lanes[lane + stride]
        end
        stride ÷= 2
    end
    return lanes[1]
end

# The map is evaluated only for occupied lanes, including an incomplete tile.
# Use disjoint scratch and a side-effect-free map returning the accumulator type.
@inline function _map_sum!(f, lanes, samples)
    Base.require_one_based_indexing(lanes, samples)
    fill!(lanes, zero(eltype(lanes)))
    width = length(lanes)
    @inbounds for first in 1:width:length(samples)
        @simd for lane in 1:min(width, length(samples) - first + 1)
            lanes[lane] += f(samples[first + lane - 1])
        end
    end
    return _sum_lanes!(lanes)
end

# For bounded estimates with an independent feasibility check, permit the
# compiler's SIMD reduction order. Never use this for fixed-order trees.
@inline function _simd_map_sum(f, samples, total)
    @simd for i in eachindex(samples)
        total += f(@inbounds samples[i])
    end
    return total
end
