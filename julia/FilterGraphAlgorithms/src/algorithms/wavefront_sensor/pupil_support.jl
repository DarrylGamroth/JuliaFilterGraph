function _pupil_support_offsets(support::AbstractMatrix{Bool}, empty_message::AbstractString)
    Base.require_one_based_indexing(support)
    offsets = Int[]
    sizehint!(offsets, count(support))
    # Store zero-based column-major offsets regardless of the mask's storage.
    for (ordinal, index) in enumerate(eachindex(support))
        support[index] && push!(offsets, ordinal - 1)
    end
    isempty(offsets) && throw(ArgumentError(empty_message))
    return offsets
end

function _configured_pupil_support_pixels(
    values::Union{Nothing,Vector{Bool}}, dimensions::NTuple{2,Int}, field::Symbol,
)
    pixels = Base.checked_mul(dimensions...)
    isnothing(values) || length(values) == pixels || throw(
        DimensionMismatch("$field must contain $pixels column-major values"),
    )
    return pixels
end

function _configured_pupil_support(
    values::Union{Nothing,Vector{Bool}}, dimensions::NTuple{2,Int}, field::Symbol,
)
    _configured_pupil_support_pixels(values, dimensions, field)
    return isnothing(values) ? trues(dimensions) : reshape(copy(values), dimensions)
end

function _configured_pupil_support_count(
    values::Union{Nothing,Vector{Bool}}, dimensions::NTuple{2,Int}, field::Symbol,
)
    pixels = _configured_pupil_support_pixels(values, dimensions, field)
    all(>=(0), dimensions) || throw(ArgumentError("pupil support dimensions must be nonnegative"))
    return isnothing(values) ? pixels : count(values)
end

# Both four-pupil sensors use column-major support. Check the actual offsets
# before using contiguous rows, since calibration arrays can be edited.
function _full_pupil_support(plan)
    offsets = plan.selected_offsets
    length(offsets) == prod(plan.pupil_size) || return false
    ordered = true
    @inbounds @simd for i in 1:length(offsets)
        ordered &= offsets[i] == i - 1
    end
    return ordered
end

function _finite_pupils(plan, image)
    rows, columns = plan.pupil_size
    valid = true
    @inbounds for (r, c) in plan.origins, column in 1:columns
        @simd for row in 1:rows
            valid &= isfinite(image[r + row, c + column])
        end
    end
    return valid
end

function _pupil_mean_flux!(partials, plan, image::AbstractMatrix{T}, full) where {T}
    # Keep the device reduction order. Each successive group of 256 selected
    # sites adds one value per lane, then the same binary tree combines lanes.
    fill!(partials, zero(T))
    rows = plan.pupil_size[1]
    q1, q2, q3, q4 = plan.origins
    count = length(plan.selected_offsets)
    lanes = length(partials)
    @inbounds for first in 1:lanes:count
        last = min(first + lanes - 1, count)
        if full
            # Split at column boundaries so each of the four loads is contiguous.
            i = first
            while i <= last
                column, offset = divrem(i - 1, rows)
                stop = min(last, i + rows - offset - 1)
                @simd for j in i:stop
                    row = offset + 1 + j - i
                    partials[j - first + 1] +=
                        image[q1[1] + row, q1[2] + column + 1] +
                        image[q2[1] + row, q2[2] + column + 1] +
                        image[q3[1] + row, q3[2] + column + 1] +
                        image[q4[1] + row, q4[2] + column + 1]
                end
                i = stop + 1
            end
        else
            for j in first:last
                column, row = divrem(plan.selected_offsets[j], rows)
                partials[j - first + 1] +=
                    image[q1[1] + row + 1, q1[2] + column + 1] +
                    image[q2[1] + row + 1, q2[2] + column + 1] +
                    image[q3[1] + row + 1, q3[2] + column + 1] +
                    image[q4[1] + row + 1, q4[2] + column + 1]
            end
        end
    end
    stride = div(lanes, 2)
    @inbounds while stride > 0
        for lane in 1:stride
            partials[lane] += partials[lane + stride]
        end
        stride = div(stride, 2)
    end
    return partials[1] / T(count)
end

function _stage_pupil_signal!(workspace, plan, image, divisor, full)
    pupil_rows, pupil_columns = plan.pupil_size
    q1, q2, q3, q4 = plan.origins
    if full
        valid = true
        @inbounds for column in 1:pupil_columns
            @simd for row in 1:pupil_rows
                i = (column - 1) * pupil_rows + row
                a = image[q1[1] + row, q1[2] + column]
                b = image[q2[1] + row, q2[2] + column]
                c = image[q3[1] + row, q3[2] + column]
                d = image[q4[1] + row, q4[2] + column]
                dx = (a - b + d - c) / divisor
                dy = (a - d + b - c) / divisor
                x = plan.optical_gain[i, 1] * (dx - plan.reference_signal[i, 1])
                y = plan.optical_gain[i, 2] * (dy - plan.reference_signal[i, 2])
                valid &= isfinite(x) & isfinite(y)
                workspace.staged_signal[i, 1] = x
                workspace.staged_signal[i, 2] = y
            end
        end
        valid && return true
        # Retry overflowing differences in wide precision before rejecting.
    end
    @inbounds for (index, offset) in enumerate(plan.selected_offsets)
        row = rem(offset, pupil_rows) + 1
        column = div(offset, pupil_rows) + 1
        value1 = image[q1[1] + row, q1[2] + column]
        value2 = image[q2[1] + row, q2[2] + column]
        value3 = image[q3[1] + row, q3[2] + column]
        value4 = image[q4[1] + row, q4[2] + column]
        normalized_x = _normalized_pupil_difference(value1, value2, value4, value3, divisor)
        normalized_y = _normalized_pupil_difference(value1, value4, value2, value3, divisor)
        output_x = plan.optical_gain[index, 1] * (normalized_x - plan.reference_signal[index, 1])
        output_y = plan.optical_gain[index, 2] * (normalized_y - plan.reference_signal[index, 2])
        isfinite(output_x) && isfinite(output_y) || return false
        workspace.staged_signal[index, 1] = output_x
        workspace.staged_signal[index, 2] = output_y
    end
    return true
end
