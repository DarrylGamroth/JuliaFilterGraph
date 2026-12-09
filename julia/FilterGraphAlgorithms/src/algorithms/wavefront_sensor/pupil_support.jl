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
