@kernel function _normalize_pupil_flux!(
    staged_divisor, frame_status, image, selected_rows, selected_columns,
    origin_rows, origin_columns, mean_valid_flux, incidence_flux,
    normalization_failure, ::Val{MinimumFlux}, ::Val{256},
) where {MinimumFlux}
    local_index = @index(Local, Linear)
    local_sums = @localmem eltype(image) (256,)
    @uniform frame_valid = @inbounds iszero(frame_status[1])
    sum_flux = zero(eltype(image))
    if frame_valid && mean_valid_flux
        # Keep these loads in the kernel. Mapping these arrays through a
        # per-lane closure costs about 0.8 µs per call on the RTX 3080.
        selected = Int(local_index)
        while selected <= length(selected_rows)
            row = @inbounds selected_rows[selected]
            column = @inbounds selected_columns[selected]
            @inbounds coordinate_flux =
                image[origin_rows[1] + row, origin_columns[1] + column] +
                image[origin_rows[2] + row, origin_columns[2] + column] +
                image[origin_rows[3] + row, origin_columns[3] + column] +
                image[origin_rows[4] + row, origin_columns[4] + column]
            sum_flux += coordinate_flux
            selected += 256
        end
    end
    @inbounds local_sums[local_index] = sum_flux
    @synchronize
    # Keep the barriers static. A runtime loop adds a branch per level.
    _reduce_sum!(local_sums, Int(local_index), 128)
    @synchronize
    _reduce_sum!(local_sums, Int(local_index), 64)
    @synchronize
    _reduce_sum!(local_sums, Int(local_index), 32)
    @synchronize
    _reduce_sum!(local_sums, Int(local_index), 16)
    @synchronize
    _reduce_sum!(local_sums, Int(local_index), 8)
    @synchronize
    _reduce_sum!(local_sums, Int(local_index), 4)
    @synchronize
    _reduce_sum!(local_sums, Int(local_index), 2)
    @synchronize
    _reduce_sum!(local_sums, Int(local_index), 1)
    @synchronize

    if frame_valid && local_index == 1
        divisor = incidence_flux
        if mean_valid_flux
            sum_flux = @inbounds local_sums[1]
            divisor = sum_flux / eltype(image)(length(selected_rows))
        end
        if isfinite(divisor) && divisor > MinimumFlux
            @inbounds staged_divisor[1] = divisor
        else
            @inbounds frame_status[1] = normalization_failure
        end
    end
end
