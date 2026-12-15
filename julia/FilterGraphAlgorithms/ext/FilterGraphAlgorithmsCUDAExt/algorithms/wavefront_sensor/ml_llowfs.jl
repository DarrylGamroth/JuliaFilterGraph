# Load independent weights ahead of the dependent FP32 FMAs. Keep the same
# column order and add the bias only after the last (possibly partial) tile.
@inline function _llowfs_dot(weights::CUDA.CuDeviceArray{Float32,2}, input, row)
    x = 0f0
    j = 1
    while j + 15 <= length(input)
        Base.Cartesian.@nexprs 16 k -> w_k = @inbounds weights[row, j + k - 1]
        Base.Cartesian.@nexprs 16 k -> x = fma(w_k, @inbounds(input[j + k - 1]), x)
        j += 16
    end
    @inbounds for k in j:length(input)
        x = fma(weights[row, k], input[k], x)
    end
    return x
end

# A single warp can validate all final modes before publishing any of them.
# The status has one writer. All lanes vote, including padding lanes.
@kernel function _llowfs_readout!(out, input, weights, bias, activation, status, failure)
    row = @index(Local, Linear)
    previous = row == 1 ? @inbounds(status[1]) : Int32(0)
    if iszero(CUDA.shfl_sync(CUDA.FULL_MASK, previous, 1))
        active = row <= length(out)
        value = active ? activation(_llowfs_dot(weights, input, row) + @inbounds(bias[row])) : 0f0
        if CUDA.vote_any_sync(CUDA.FULL_MASK, !isfinite(value))
            if row == 1
                @inbounds status[1] = failure
            end
        elseif active
            @inbounds out[row] = value
        end
    end
end

_fused_llowfs_readout(::CUDA.CUDACore.CUDABackend, ::SC.TurboDense, out) = length(out) <= 32

function _llowfs_readout(device, backend::CUDA.CUDACore.CUDABackend, layer::SC.TurboDense,
        parameters, input, out, status, failure)
    weights, bias = map(x -> _capture_array(device, Array(x)), parameters)
    return CapturedKernel(_llowfs_readout!(backend, 32),
        (out, input, weights, bias, layer.f, status, failure), 32)
end
