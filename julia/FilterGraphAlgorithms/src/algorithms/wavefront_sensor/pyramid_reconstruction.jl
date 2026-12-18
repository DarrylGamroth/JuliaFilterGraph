function _pack_pyramid_signal!(ordered, signal)
    input_index = 1
    for component in 1:2
        for coordinate in 1:size(signal, 1)
            value = signal[coordinate, component]
            isfinite(value) || return nothing
            ordered[input_index] = value
            input_index += 1
        end
    end
    return ordered
end

# A contiguous Julia matrix already stores the X column followed by Y.
# Use an immutable vector wrapper. vec(::Matrix) allocates a new array header.
function _pack_pyramid_signal!(::Vector{T}, signal::Matrix{T}) where {T}
    ordered = Base.ReshapedArray(signal, (length(signal),), ())
    return _reconstructor_all_finite(ordered) ? ordered : nothing
end

_process_pyramid_reconstruction!(reconstructed, workspace, plan, signal) =
    _reconstruct_pairs!(_pack_pyramid_signal!, reconstructed, workspace, plan, signal)
