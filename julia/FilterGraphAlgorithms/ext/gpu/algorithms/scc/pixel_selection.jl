# The public coordinates can be edited. Only a verified complete row-major
# raster permits arithmetic indexing of a column-major image.
struct FullRaster
    rows::Int32
    columns::Int32
end

@inline function Base.getindex(raster::FullRaster, i::Integer)
    row, column = divrem(Int32(i) - Int32(1), raster.columns)
    return row + column * raster.rows + Int32(1)
end

function _capture_pixel_indices(device, plan)
    rows, columns = plan.image_size
    n = length(plan.selected_rows)
    if n <= typemax(Int32) && rows * columns == n == length(plan.selected_columns)
        ordered = all(1:n) do i
            plan.selected_rows[i] == div(i - 1, columns) + 1 &&
                plan.selected_columns[i] == mod(i - 1, columns) + 1
        end
        ordered && return FullRaster(rows, columns)
    end
    indices = plan.selected_rows .+ (plan.selected_columns .- 1) .* rows
    return _capture_array(device, indices)
end

@kernel function _select_pixels!(output, image, indices, status)
    i = @index(Global, Linear)
    if @inbounds iszero(status[1])
        @inbounds output[i] = image[indices[i]]
    end
end

@kernel function _pixel_validity!(output, pixels, status)
    i = @index(Global, Linear)
    if @inbounds iszero(status[1])
        @inbounds output[i] = isfinite(pixels[i])
    end
end

function _prepare_pixel_capture(device,
        prepared::PreparedAlgorithm{PixelSelectionF32}, outputs::Tuple, inputs::Tuple, status)
    _check_capture_ports(device, prepared, outputs, inputs, status)
    _require_capture_workgroup(device, 256)
    plan = prepared.plan
    indices = _capture_pixel_indices(device, plan)
    output, image = only(outputs), only(inputs)
    return CapturedKernel(_select_pixels!(KernelAbstractions.get_backend(output), 256),
        (output, image, indices, status), length(output))
end

function _prepare_pixel_capture(device,
        prepared::PreparedAlgorithm{PixelValidityF32}, outputs::Tuple, inputs::Tuple, status)
    _check_capture_ports(device, prepared, outputs, inputs, status)
    _require_capture_workgroup(device, 256)
    output, pixels = only(outputs), only(inputs)
    return CapturedKernel(_pixel_validity!(KernelAbstractions.get_backend(output), 256),
        (output, pixels, status), length(output))
end
