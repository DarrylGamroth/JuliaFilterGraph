# Keep logical [subaperture, axis] indexing while storing each X/Y pair
# together. Only private CPU edges select this at graph preparation.
_interleaved_slopes(buffer::Matrix{Float32}) = transpose(reshape(buffer, 2, size(buffer, 1)))

function _pack_shack_hartmann_slopes!(::Vector{T}, slopes::Transpose{T,Matrix{T}}) where {T}
    ordered = Base.ReshapedArray(parent(slopes), (length(slopes),), ())
    return _reconstructor_all_finite(ordered) ? ordered : nothing
end

function _pack_shack_hartmann_slopes!(ordered, slopes)
    for subaperture in 1:size(slopes, 1)
        input_index = 2 * subaperture - 1
        x_slope = slopes[subaperture, 1]
        y_slope = slopes[subaperture, 2]
        isfinite(x_slope) && isfinite(y_slope) ||
            return nothing
        ordered[input_index] = x_slope
        ordered[input_index + 1] = y_slope
    end
    return ordered
end

# The caller has checked both extents and excluded overlapping storage.
function _pack_shack_hartmann_slopes!(ordered::Vector{T}, slopes::Matrix{T}) where {T}
    finite = true
    @inbounds @simd for i in axes(slopes, 1)
        x, y = slopes[i, 1], slopes[i, 2]
        ordered[2i - 1] = x
        ordered[2i] = y
        finite &= isfinite(x) & isfinite(y)
    end
    return finite ? ordered : nothing
end

_process_shack_hartmann_reconstruction!(reconstructed, workspace, plan, slopes) =
    _reconstruct_pairs!(_pack_shack_hartmann_slopes!, reconstructed, workspace, plan, slopes)
