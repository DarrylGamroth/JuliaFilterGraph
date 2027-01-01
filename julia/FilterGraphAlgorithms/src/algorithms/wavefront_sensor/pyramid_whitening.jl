struct _PyramidWhitening{T} <: AbstractAlgorithmPlan
    regions::RegionExtractionPlan
    coefficients::Vector{T}
end

function _whitening_extent(config)
    return Base.checked_add(Base.checked_mul(config.image_size...),
        Base.checked_mul(2, config.pupil_size...), 1)
end

function _replace_whitening(plan::_PyramidWhitening{T}, values) where {T}
    length(values) == length(plan.coefficients) || throw(DimensionMismatch("whitening length"))
    coefficients = Vector{T}(vec(values))
    all(isfinite, coefficients) || throw(ArgumentError("nonfinite whitening calibration"))
    return _PyramidWhitening(plan.regions, coefficients)
end

Base.@propagate_inbounds function _whiten_site!(out, raw, data, origins, rows, cols, r, c)
    n = rows * cols
    scale = last(data)
    width = size(raw, 2)
    z1, z2, z3, z4 = ntuple(Val(4)) do k
        y, x = origins[k]
        (raw[y + r, x + c] - data[(y + r - 1) * width + x + c]) * scale
    end
    dx = z1 - z3 + z2 - z4
    dy = z1 - z2 + z3 - z4
    i = length(raw) + (r - 1) * cols + c
    a, b = data[i], data[i + n]
    j = (c - 1) * rows + r
    out[j] = a * dx + b * dy
    out[j + n] = b * dx + a * dy
    return nothing
end

function _whiten_pupils!(out, plan, raw)
    regions = plan.regions
    rows, cols = regions.region_size
    n = rows * cols
    size(raw) == regions.image_size && length(out) == 2n || throw(DimensionMismatch())
    Base.require_one_based_indexing(out, raw)
    data = plan.coefficients
    length(data) == length(raw) + 2n + 1 || throw(DimensionMismatch("whitening length"))
    length(regions.origins) == 4 || throw(DimensionMismatch("four pupil origins required"))
    for (r, c) in regions.origins
        0 <= r <= size(raw, 1) - rows && 0 <= c <= size(raw, 2) - cols ||
            throw(ArgumentError("pupil outside detector"))
    end
    @inbounds for c in 1:cols, r in 1:rows
        _whiten_site!(out, raw, data, regions.origins, rows, cols, r, c)
    end
    return nothing
end

"""Form two column-major whitened difference planes from four detector windows."""
@algorithm PyramidWhiteningU16F32 begin
    label = "pyramid-whitening-u16-f32"

    """Zero-based row/column origins. Pack detector reference, diagonal and
    cross weights in row-major order followed by one common scale."""
    @configuration PyramidWhiteningU16F32Configuration begin
        image_size::NTuple{2,Int} => graph_rebuild
        pupil_size::NTuple{2,Int} => graph_rebuild
        pupil_origins::Vector{Vector{Int}} => graph_rebuild
        output_schema::String => graph_rebuild
        calibration_schema::String => graph_rebuild
    end

    ports(configuration) = (
        input(:raw, UInt16, configuration.image_size, RAW_DETECTOR_PIXELS_V1),
        output(:differences, Float32, (Base.checked_mul(2, configuration.pupil_size...),),
            configuration.output_schema; metadata_from=:raw),
        parameter(:whitening, Float32, (_whitening_extent(configuration),),
            configuration.calibration_schema; replace=_replace_whitening),
    )
    prepare(configuration) = begin
        origins = _configured_pyramid_image_origins(configuration.pupil_origins)
        regions = RegionExtractionPlan(configuration.image_size, origins, configuration.pupil_size)
        _PyramidWhitening(regions, zeros(Float32, _whitening_extent(configuration)))
    end
    process!(plan) = _whiten_pupils!(differences, plan, raw)
end
