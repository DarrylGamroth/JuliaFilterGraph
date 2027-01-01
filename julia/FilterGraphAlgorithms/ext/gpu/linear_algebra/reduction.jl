# Each lane maps its own strided subsequence without materializing a vector.
# The caller owns local storage and places barriers between reduction steps.
@inline function _lane_sum(f, lane, stride, count, value)
    index = lane
    while index <= count
        value += f(index)
        index += stride
    end
    return value
end

@inline function _reduce_sum!(
    local_sums,
    local_index::Int,
    stride::Int,
)
    if local_index <= stride
        @inbounds local_sums[local_index] += local_sums[local_index + stride]
    end
    return nothing
end
