# Preserve column order and round each FMA. Residual updates start at
# the old output, so subtracting a separately rounded dot is not equivalent.
@inline function _projection_row(matrix, input, row, value, subtract=false)
    return _projection_columns(matrix, input, row, value, subtract, axes(matrix, 2))
end

@inline function _projection_columns(matrix, input, row, value, subtract, columns)
    for column in columns
        weight = @inbounds matrix[row, column]
        value = fma(subtract ? -weight : weight, @inbounds(input[column]), value)
    end
    return value
end

# Prepared Float32 projections. The caller checks port dimensions and
# publication. Keep the matrix in its original storage across replacements.
function _wide_project!(output, matrix, input, project=_wide_projection)
    return map!(output, eachindex(output)) do row
        project(matrix, input, row)
    end
end

@inline function _two_axis_projection(matrix, input, row)
    @inbounds begin
        x = Float64(matrix[row, 1]) * Float64(input[1])
        return Float32(fma(Float64(matrix[row, 2]), Float64(input[2]), x))
    end
end

# Match the GPU's fixed 32-lane reduction. Keeping the partial sums in tuples
# avoids adding mutable scratch to the matrix or allocating during processing.
@inline _pair_partials(x, ::Val{N}) where {N} = ntuple(i -> x[i] + x[i + N], Val(N))

@inline function _wide_projection(matrix, input, row)
    # A single row is contiguous. Linear indexing lets the compiler load
    # adjacent weights directly instead of gathering at a runtime stride.
    if size(matrix, 1) == 1
        return _wide_dot(matrix, input)
    end
    return _wide_dot(@view(matrix[row, :]), input)
end

function _wide_dot(weights, input)
    # Visit adjacent columns together, retaining the CUDA lane order.
    partial = ntuple(_ -> 0.0, Val(32))
    full = length(input) - length(input) % 32
    for base in 0:32:(full - 1)
        previous = partial
        partial = ntuple(Val(32)) do lane
            column = base + lane
            @inbounds fma(Float64(weights[column]), Float64(input[column]), previous[lane])
        end
    end
    if full < length(input)
        tail = partial
        partial = ntuple(Val(32)) do lane
            column = full + lane
            column > length(input) && return tail[lane]
            @inbounds fma(Float64(weights[column]), Float64(input[column]), tail[lane])
        end
    end
    sums16 = _pair_partials(partial, Val(16))
    sums8 = _pair_partials(sums16, Val(8))
    sums4 = _pair_partials(sums8, Val(4))
    sums2 = _pair_partials(sums4, Val(2))
    return Float32(sums2[1] + sums2[2])
end
