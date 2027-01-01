# The caller owns local storage and places barriers between reduction steps.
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
