# A rectangular detector window needs no per-pixel indices until someone
# edits its coordinates. Each axis materializes independently on first write.
mutable struct _WindowCoordinates <: AbstractVector{Int}
    const origin::Int
    const width::Int
    const count::Int
    const row::Bool
    values::Union{Nothing,Vector{Int}}
end

Base.size(axis::_WindowCoordinates) = (axis.count,)
Base.IndexStyle(::Type{_WindowCoordinates}) = IndexLinear()

@inline function Base.getindex(axis::_WindowCoordinates, i::Int)
    @boundscheck checkbounds(axis, i)
    values = axis.values
    isnothing(values) || return values[i]
    return axis.origin + (axis.row ? div(i - 1, axis.width) : rem(i - 1, axis.width))
end

function Base.setindex!(axis::_WindowCoordinates, value, i::Int)
    checkbounds(axis, i)
    v = convert(Int, value)
    isnothing(axis.values) && (axis.values = collect(axis))
    axis.values[i] = v
    return axis
end

"""
Prepared selection of calibrated detector pixels in logical row-major order.

The plan copies the mask. For wide rectangular windows the editable coordinate
vectors are implicit until first written. A first edit allocates storage for that
axis and belongs outside the processing loop. Saturation, finite-value and
validity policy belong to the algorithm that produced the input image.
"""
struct PixelSelectionPlan <: AbstractAlgorithmPlan
    image_size::NTuple{2,Int}
    mask::Matrix{Bool}
    selected_rows::Union{Vector{Int},_WindowCoordinates}
    selected_columns::Union{Vector{Int},_WindowCoordinates}
    input_schema::String
    output_schema::String
    _row_major_runs::Union{Nothing,Vector{UnitRange{Int}}}
    _selected_count::Int
end

PixelSelectionPlan(image_size, mask, selected_rows, selected_columns, input_schema, output_schema) =
    PixelSelectionPlan(
        image_size, mask, selected_rows, selected_columns, input_schema, output_schema, nothing, 0,
    )

function _pixel_selection_mask(values, rows::Int, columns::Int)
    count = Base.Checked.checked_mul(rows, columns)
    length(values) == count || throw(
        DimensionMismatch("pixel-selection mask must contain $count row-major values"),
    )
    mask = Matrix{Bool}(undef, rows, columns)
    for row in 1:rows, column in 1:columns
        mask[row, column] = values[(row - 1) * columns + column]
    end
    return mask
end

function PixelSelectionPlan(
    image_size::NTuple{2,Int},
    mask::AbstractMatrix{Bool},
    input_schema::AbstractString,
    output_schema::AbstractString,
)
    rows, columns = image_size
    rows > 0 && columns > 0 ||
        throw(ArgumentError("image dimensions must be positive"))
    Base.checked_mul(rows, columns)
    Base.require_one_based_indexing(mask)
    size(mask) == image_size ||
        throw(DimensionMismatch("pixel-selection mask shape does not match the image"))

    selected_count = count(mask)
    selected_count > 0 ||
        throw(ArgumentError("pixel-selection mask must select pixels"))
    # The first and last set bits bound a rectangle only if the entire
    # interior is selected and it accounts for every selected pixel.
    top, left = Tuple(findfirst(mask))
    bottom, right = Tuple(findlast(mask))
    width = right - left + 1
    if width >= 32 && (bottom - top + 1) * width == selected_count &&
            all(view(mask, top:bottom, left:right))
        row_axis = _WindowCoordinates(top, width, selected_count, true, nothing)
        column_axis = _WindowCoordinates(left, width, selected_count, false, nothing)
        start = (top - 1) * columns + left
        runs = width == columns ? [start:(start + selected_count - 1)] :
            [i:(i + width - 1) for i in start:columns:((bottom - 1) * columns + left)]
        return PixelSelectionPlan(image_size, Matrix(mask), row_axis, column_axis,
            String(input_schema), String(output_schema), runs, selected_count)
    end

    selected_rows = Vector{Int}(undef, selected_count)
    selected_columns = Vector{Int}(undef, selected_count)
    # Use indexed reads when the mask has too many short runs to copy efficiently.
    max_runs = selected_count ÷ 32
    runs = iszero(max_runs) ? nothing : UnitRange{Int}[]
    selected_index = 1
    for row in 1:rows, column in 1:columns
        if mask[row, column]
            selected_rows[selected_index] = row
            selected_columns[selected_index] = column
            selected_index += 1
            isnothing(runs) && continue
            pixel = (row - 1) * columns + column
            if !isempty(runs) && last(runs[end]) == pixel - 1
                runs[end] = first(runs[end]):pixel
            elseif length(runs) < max_runs
                push!(runs, pixel:pixel)
            else
                runs = nothing
            end
        end
    end
    return PixelSelectionPlan(
        image_size,
        Matrix(mask),
        selected_rows,
        selected_columns,
        String(input_schema),
        String(output_schema),
        runs,
        selected_count,
    )
end

function _replace_pixel_selection_mask(plan::PixelSelectionPlan, values)
    replacement = PixelSelectionPlan(
        plan.image_size,
        values,
        plan.input_schema,
        plan.output_schema,
    )
    length(replacement.selected_rows) == length(plan.selected_rows) || throw(
        DimensionMismatch("replacement mask changes the selected-pixel count"),
    )
    return replacement
end

@inline function _pixel_selection_overlaps(left, right)
    a, b = UInt(pointer(left)), UInt(pointer(right))
    return a <= b ? b - a < UInt(sizeof(left)) : a - b < UInt(sizeof(right))
end

# An edit invalidates the implicit geometry even through getfield or a view.
# Check the complete bounds before using a window in the unchecked gather.
function _implicit_window(rows, cols, shape, n)
    rows.row && !cols.row && isnothing(rows.values) && isnothing(cols.values) || return false
    rows.count == cols.count == n && n > 0 && rows.width == cols.width > 0 || return false
    height, remainder = divrem(n, cols.width)
    return iszero(remainder) && 1 <= rows.origin <= shape[1] - height + 1 &&
        1 <= cols.origin <= shape[2] - cols.width + 1
end

@inline function _detector_coordinates(rows, cols, image)
    if rows isa _WindowCoordinates && cols isa _WindowCoordinates &&
            _implicit_window(rows, cols, size(image), length(rows))
        height = div(rows.count, cols.width)
        return Iterators.product(range(cols.origin; length=cols.width),
            range(rows.origin; length=height))
    end
    length(rows) == length(cols) || throw(DimensionMismatch("selection coordinate extents"))
    return zip(cols, rows)
end

# Irregular selections retain editable vectors. Verify their contents
# before using the prepared runs, even after edits through getfield.
function _pixel_selection_matches_runs(
    selected_rows, selected_columns, runs, columns, pixel_count,
)
    changed = 0
    selected = 0
    previous_end = 0
    count = length(selected_rows)
    for run in runs
        first(run) > previous_end && first(run) <= last(run) <= pixel_count || return false
        length(run) <= count - selected || return false
        previous_end = last(run)
        row, column = divrem(first(run) - 1, columns)
        remaining = length(run)
        while remaining > 0
            n = min(columns - column, remaining)
            @inbounds @simd for i in 1:n
                changed |= xor(selected_rows[selected + i], row + 1) |
                           xor(selected_columns[selected + i], column + i)
            end
            remaining -= n
            selected += n
            row += 1
            column = 0
        end
    end
    return selected == count && iszero(changed)
end

function _can_copy_pixel_selection_runs(output::Vector{Float32}, plan, image, runs)
    n = length(output)
    (size(image) == plan.image_size && n == plan._selected_count &&
     length(plan.selected_rows) == length(plan.selected_columns) == n) || return false
    GC.@preserve output runs begin
        _pixel_selection_overlaps(output, runs) && return false
    end
    rows, cols = plan.selected_rows, plan.selected_columns
    if rows isa _WindowCoordinates && cols isa _WindowCoordinates
        _implicit_window(rows, cols, size(image), n) || return false
        stride = size(image, 2)
        start = (rows.origin - 1) * stride + cols.origin
        width = cols.width == stride ? n : cols.width
        length(runs) == div(n, width) || return false
        for run in runs
            first(run) == start && length(run) == width || return false
            start += stride
        end
        return true
    end
    rows isa Vector{Int} && cols isa Vector{Int} || return false
    GC.@preserve output rows cols begin
        (_pixel_selection_overlaps(output, rows) ||
         _pixel_selection_overlaps(output, cols)) && return false
    end
    return _pixel_selection_matches_runs(
        rows, cols, runs, size(image, 2), length(image),
    )
end

public row_major_pixels

"""
    row_major_pixels(image)

Return a one-based read-only vector view of the image in detector row order,
or `nothing` to use Cartesian indexing. An adapter providing such a view
must keep its complete payload valid for the duration of processing.
"""
row_major_pixels(image) = nothing

# Rectangles with one run per row are common detector windows. Read a
# strip of columns at a time to reuse cache lines between successive rows
# while keeping each selected pixel at its original detector-order offset.
function _gather_rectangle!(output, plan, image)
    rows, cols = plan.selected_rows, plan.selected_columns
    rows isa _WindowCoordinates && cols isa _WindowCoordinates || return false
    _implicit_window(rows, cols, size(image), length(output)) || return false
    width = cols.width
    height = div(rows.count, width)
    row, column = rows.origin - 1, cols.origin - 1
    @inbounds for left in 1:32:width, i in 1:height
        @simd for j in left:min(left + 31, width)
            output[(i - 1) * width + j] = image[row + i, column + j]
        end
    end
    return true
end

@inline function _gather_pixels!(output, plan, image, storage)
    if output isa StridedVector{Float32} && IndexStyle(image) isa IndexLinear &&
            _gather_rectangle!(output, plan, image)
        return nothing
    end
    return _gather_coordinates!(output, image, plan.selected_rows, plan.selected_columns)
end

# Check mutable coordinates before the gather. Keep the indexed
# fallback for views, irregular axes and the first invalid coordinate.
function _gather_coordinates!(output::Vector{Float32}, image::Matrix{Float32},
        rows::Vector{Int}, columns::Vector{Int})
    indices = eachindex(rows, columns, output)
    for first in 1:1024:length(indices)
        block = first:min(first + 1023, length(indices))
        valid = true
        @inbounds @simd for i in block
            valid &= (unsigned(rows[i] - 1) < unsigned(size(image, 1))) &
                (unsigned(columns[i] - 1) < unsigned(size(image, 2)))
        end
        if !valid
            return _gather_checked!(output, image, rows, columns)
        end
        @inbounds @simd for i in block
            output[i] = image[rows[i], columns[i]]
        end
    end
    return nothing
end

_gather_coordinates!(output, image, rows, columns) =
    _gather_checked!(output, image, rows, columns)

function _gather_checked!(output, image, rows, columns)
    for i in eachindex(rows, columns, output)
        row, column = @inbounds rows[i], columns[i]
        value = image[row, column]
        @inbounds output[i] = value
    end
    return nothing
end

function _gather_pixels!(output::Vector{Float32}, plan, image, storage::AbstractVector{Float32})
    runs = plan._row_major_runs
    if isnothing(runs) || axes(storage, 1) != Base.OneTo(length(image)) ||
            !_can_copy_pixel_selection_runs(output, plan, image, runs)
        return _gather_pixels!(output, plan, image, nothing)
    end
    offset = 1
    for run in runs
        copyto!(output, offset, storage, first(run), length(run))
        offset += length(run)
    end
    return nothing
end

"""
Select masked Float32 pixels from a complete image into a packed vector in
the prepared mask order. Selected values retain the image pixel's units.
"""
@algorithm PixelSelectionF32 begin
    label = "pixel-selection-f32"

    """
    Set image rows/columns, a Boolean mask of that image, and versioned input and
    output schemas. The number of true mask entries fixes the output extent;
    changing that extent requires graph reconstruction.
    """
    @configuration PixelSelectionF32Configuration begin
        image_size::NTuple{2,Int} => graph_rebuild
        mask::Vector{Bool} => graph_rebuild
        input_schema::String => graph_rebuild
        output_schema::String => graph_rebuild
    end

    ports(configuration) = (
        input(
            :image,
            Float32,
            configuration.image_size,
            configuration.input_schema,
        ),
        output(
            :selected_pixels,
            Float32,
            (count(configuration.mask),),
            configuration.output_schema;
            name="selected-pixels",
            metadata_from=:image,
        ),
        parameter(
            :mask,
            schema_element_type(PIXEL_SELECTION_MASK_V1),
            configuration.image_size,
            PIXEL_SELECTION_MASK_V1;
            replace=(plan, values) -> _replace_pixel_selection_mask(plan, values),
        ),
    )

    prepare(configuration) = begin
        rows = configuration.image_size[1]
        columns = configuration.image_size[2]
        PixelSelectionPlan(
            (rows, columns),
            _pixel_selection_mask(configuration.mask, rows, columns),
            configuration.input_schema,
            configuration.output_schema,
        )
    end

    process!(plan) = begin
        Base.mightalias(selected_pixels, image) && throw(
            ArgumentError("selected-pixels output must not alias the detector image"),
        )
        _gather_pixels!(selected_pixels, plan, image, row_major_pixels(image))
    end
end
