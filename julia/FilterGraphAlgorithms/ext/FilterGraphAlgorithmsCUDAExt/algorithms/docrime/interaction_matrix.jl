_docrime_panel_width(::CUDA.CuDevice) = DOCRIME_PANEL

@inline function _docrime_extrema(::Val{32}, low, high, first)
    for offset in (16, 8, 4, 2, 1)
        low = min(low, CUDA.shfl_down_sync(CUDA.FULL_MASK, low, offset))
        high = max(high, CUDA.shfl_down_sync(CUDA.FULL_MASK, high, offset))
        first = min(first, CUDA.shfl_down_sync(CUDA.FULL_MASK, first, offset))
    end
    return low, high, first
end

# A complete warp owns a row, even when the last lanes have no pairs.
_docrime_pair_width(::CUDA.CuDevice) = 32

@inline function _docrime_pair(::Val{32}, symmetric, largest, partner)
    symmetric = CUDA.vote_all_sync(CUDA.FULL_MASK, symmetric)
    for offset in (16, 8, 4, 2, 1)
        value = CUDA.shfl_down_sync(CUDA.FULL_MASK, largest, offset)
        column = CUDA.shfl_down_sync(CUDA.FULL_MASK, partner, offset)
        if value > largest || (value == largest && column < partner)
            largest, partner = value, column
        end
    end
    return symmetric, largest, partner
end

# One full warp owns a measurement. Short rows use the scalar kernel.
_docrime_solve_width(::CUDA.CuDevice, columns) = 32 <= columns <= DOCRIME_ROW_CAPACITY ? 32 : 1
@inline _docrime_term(::Val{32}, term, source) =
    CUDA.shfl_sync(CUDA.FULL_MASK, term, source)
@inline _docrime_barrier(::Val{32}) = CUDA.sync_threads()

# Round each product before addition or subtraction, as in the CPU solver.
# Contraction can change a pivot and its acceptance near a threshold.
@inline _docrime_multiply(::Val{32}, a, b) = CUDA.mul_rn(a, b)
