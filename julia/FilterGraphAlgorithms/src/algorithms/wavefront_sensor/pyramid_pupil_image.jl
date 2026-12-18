# A single scientific mask applies at four origins. Keep the same array
# interface for indexed and run-based reads in both storage layouts.
struct _PupilIndices <: AbstractMatrix{Int}
    positions::Vector{Int}
    origins::NTuple{PYRAMID_PUPIL_COUNT,Int}
end

Base.dataids(indices::_PupilIndices) = Base.dataids(indices.positions)
Base.size(indices::_PupilIndices) = (length(indices.positions), length(indices.origins))
@inline function Base.getindex(indices::_PupilIndices, selected::Int, pupil::Int)
    @boundscheck checkbounds(indices, selected, pupil)
    @inbounds return indices.positions[selected] + indices.origins[pupil]
end

"""
    PyramidPixelImagePlan(image_size, pupil_size, pupil_origins, pupil_mask;
        ordered_sum=false, parallel_sum=false, minimum_mean_pupil_intensity=nothing)

Prepare four detector-image pupil regions and shared previous-frame pyramid
normalization as one image-backed scientific operation. Image and pupil sizes
use `(rows, columns)`. Pupil origins are zero-based `(row, column)` pairs, and
the Boolean mask is supplied in row-major pupil-pixel order.

The prepared operation reads pupil pixels directly from each detector image;
it does not materialize an intermediate four-pupil slab. It prepares selected
image indices in mask order for canonical storage and the dense parent of a
logical transpose. Plan storage is logically read-only; replace pupil origins
or masks through parameters to rebuild both lookups. Full-pupil reductions
may reassociate floating-point additions by default. Set `ordered_sum=true`
to use Float32 additions in pupil, row, and column order on CPU and CUDA.
Set `parallel_sum=true` for a fixed 256-lane Float64 reduction on CPU and CUDA.
The explicit sum modes are mutually exclusive. A finite, nonnegative
`minimum_mean_pupil_intensity` rejects frames at or below the specified
full-pupil mean before computing the next gain. Rejected frames leave the
outputs and previous-frame gain unchanged.
"""
struct PyramidPixelImagePlan <: AbstractAlgorithmPlan
    pupil_regions::RegionExtractionPlan
    normalization::PyramidPixelPlan{
        Float32,
        Vector{Bool},
        Vector{Int},
        Nothing,
    }
    selected_indices::_PupilIndices
    transposed_indices::_PupilIndices
    transposed_run_starts::Vector{Int}
    ordered_sum::Bool
    parallel_sum::Bool
    minimum_mean_pupil_intensity::Union{Nothing,Float32}

    function PyramidPixelImagePlan(
        pupil_regions::RegionExtractionPlan,
        normalization::PyramidPixelPlan{
            Float32,
            Vector{Bool},
            Vector{Int},
            Nothing,
        },
        ordered_sum::Bool=false,
        parallel_sum::Bool=false,
        minimum_mean_pupil_intensity::Union{Nothing,Float32}=nothing,
    )
        ordered_sum && parallel_sum && throw(
            ArgumentError("ordered_sum and parallel_sum are mutually exclusive"),
        )
        if minimum_mean_pupil_intensity !== nothing
            isfinite(minimum_mean_pupil_intensity) && minimum_mean_pupil_intensity >= 0.0f0 || throw(
                ArgumentError("minimum_mean_pupil_intensity must be finite and nonnegative"),
            )
        end
        length(pupil_regions.origins) == PYRAMID_PUPIL_COUNT || throw(
            DimensionMismatch("pyramid image geometry must contain four pupils"),
        )
        region_pixels = Base.checked_mul(pupil_regions.region_size...)
        region_pixels == pyramid_pupil_pixel_count(normalization) || throw(
            DimensionMismatch(
                "pupil region and normalization mask pixel extents must match",
            ),
        )
        selected_indices, transposed_indices =
            _pyramid_image_selected_indices(pupil_regions, normalization)
        run_starts = _pyramid_image_transposed_run_starts(transposed_indices)
        return new(pupil_regions, normalization, selected_indices,
            transposed_indices, run_starts, ordered_sum, parallel_sum,
            minimum_mean_pupil_intensity)
    end

    # Layout-only Graph preparation can keep the ordinary dense arithmetic
    # without rebuilding the detached Plan's pixel lookups.
    function PyramidPixelImagePlan(plan::PyramidPixelImagePlan, ordered_sum::Bool)
        ordered_sum && plan.parallel_sum && throw(
            ArgumentError("ordered_sum and parallel_sum are mutually exclusive"),
        )
        return new(plan.pupil_regions, plan.normalization, plan.selected_indices,
            plan.transposed_indices, plan.transposed_run_starts, ordered_sum,
            plan.parallel_sum, plan.minimum_mean_pupil_intensity)
    end
end

# Each pupil has the same selected-offset pattern; only its image base changes.
# The final sentinel makes each run's length a subtraction at execution time.
function _pyramid_image_transposed_run_starts(indices::_PupilIndices)
    selected_count = size(indices, 1)
    starts = Int[1]
    for selected in 2:selected_count
        indices[selected, 1] == indices[selected - 1, 1] + 1 ||
            push!(starts, selected)
    end
    push!(starts, selected_count + 1)
    return starts
end

# Retain the mask's scientific row-major order while addressing Julia image
# storage directly. Both owned lookups retain that order; the transposed lookup
# addresses the dense parent without per-selected-pixel coordinate division.
function _pyramid_image_selected_indices(regions, normalization)
    offsets = normalization.selected_pixel_offsets
    positions = similar(offsets)
    transposed = similar(offsets)
    rows, columns = regions.image_size
    for i in eachindex(offsets)
        row, column = divrem(offsets[i], regions.region_size[2])
        positions[i] = 1 + row + rows * column
        transposed[i] = 1 + column + columns * row
    end
    origins = ntuple(PYRAMID_PUPIL_COUNT) do pupil
        row, column = regions.origins[pupil]
        row + rows * column
    end
    transposed_origins = ntuple(PYRAMID_PUPIL_COUNT) do pupil
        row, column = regions.origins[pupil]
        column + columns * row
    end
    return _PupilIndices(positions, origins), _PupilIndices(transposed, transposed_origins)
end

@inline _pyramid_image_storage(plan::PyramidPixelImagePlan, image::AbstractMatrix{Float32}) =
    (image, plan.selected_indices)
@inline _pyramid_image_storage(
    plan::PyramidPixelImagePlan, image::Transpose{Float32,Matrix{Float32}},
) = (parent(image), plan.transposed_indices)

function PyramidPixelImagePlan(
    image_size::NTuple{2,Int},
    pupil_size::NTuple{2,Int},
    pupil_origins,
    pupil_mask::AbstractVector{Bool};
    ordered_sum::Bool=false,
    parallel_sum::Bool=false,
    minimum_mean_pupil_intensity::Union{Nothing,Float32}=nothing,
)
    regions = RegionExtractionPlan(image_size, pupil_origins, pupil_size)
    normalization = PyramidPixelPlan{Float32}(pupil_mask)
    return PyramidPixelImagePlan(regions, normalization, ordered_sum, parallel_sum,
        minimum_mean_pupil_intensity)
end

function _configured_pyramid_image_origins(
    values::AbstractVector{<:AbstractVector{<:Integer}},
)
    Base.require_one_based_indexing(values)
    length(values) == PYRAMID_PUPIL_COUNT || throw(
        DimensionMismatch("pupil_origins must contain four coordinate pairs"),
    )
    return ntuple(Val(PYRAMID_PUPIL_COUNT)) do pupil
        origin = values[pupil]
        Base.require_one_based_indexing(origin)
        length(origin) == 2 || throw(
            DimensionMismatch("each pupil origin must contain row and column"),
        )
        (origin[1], origin[2])
    end
end

function _replace_pyramid_image_origins(
    plan::PyramidPixelImagePlan,
    values::AbstractMatrix{UInt32},
)
    origins = ntuple(Val(PYRAMID_PUPIL_COUNT)) do pupil
        row = values[pupil, 1]
        column = values[pupil, 2]
        row <= typemax(Int) && column <= typemax(Int) || throw(
            ArgumentError("pupil origin cannot be represented by Int"),
        )
        (Int(row), Int(column))
    end
    regions = RegionExtractionPlan(
        plan.pupil_regions.image_size,
        origins,
        plan.pupil_regions.region_size,
    )
    return PyramidPixelImagePlan(regions, plan.normalization, plan.ordered_sum,
        plan.parallel_sum, plan.minimum_mean_pupil_intensity)
end

function _replace_pyramid_image_mask(
    plan::PyramidPixelImagePlan,
    values::AbstractMatrix{Bool},
)
    rows, columns = size(values)
    row_major_mask = Vector{Bool}(undef, Base.checked_mul(rows, columns))
    for row in axes(values, 1), column in axes(values, 2)
        row_major_mask[(row - 1) * columns + column] = values[row, column]
    end
    normalization = PyramidPixelPlan{Float32}(row_major_mask)
    pyramid_selected_pixel_count(normalization) ==
        pyramid_selected_pixel_count(plan.normalization) || throw(
        DimensionMismatch(
            "replacement pupil mask must preserve selected-pixel extent",
        ),
    )
    return PyramidPixelImagePlan(plan.pupil_regions, normalization, plan.ordered_sum,
        plan.parallel_sum, plan.minimum_mean_pupil_intensity)
end

"""Expected numerical rejection from image-backed pyramid processing."""
@enum PyramidPixelImageFailure::UInt8 begin
    PyramidPixelImageNonFiniteInput = 1
    PyramidPixelImageNonFiniteMean = 2
    PyramidPixelImageNonFiniteNormalizationGain = 3
    PyramidPixelImageNonFiniteOutput = 4
    PyramidPixelImageInsufficientFlux = 5
end

@doc "A detector pupil contains a non-finite input pixel."
PyramidPixelImageNonFiniteInput
@doc "The full-pupil mean calculation produced a non-finite value."
PyramidPixelImageNonFiniteMean
@doc "The current-frame normalization gain is non-finite."
PyramidPixelImageNonFiniteNormalizationGain
@doc "Previous-frame normalization produced a non-finite output pixel."
PyramidPixelImageNonFiniteOutput
@doc "The full-pupil mean intensity is at or below the configured minimum."
PyramidPixelImageInsufficientFlux

include("pyramid_pupil_sum.jl")

function _check_pyramid_pixel_image_execution(
    reconstruction_pixels::AbstractMatrix{Float32},
    mean_pupil_intensity::AbstractVector{Float32},
    workspace::PyramidPixelWorkspace,
    plan::PyramidPixelImagePlan,
    image::AbstractMatrix{Float32},
)
    Base.require_one_based_indexing(
        reconstruction_pixels,
        mean_pupil_intensity,
        image,
    )
    size(image) == plan.pupil_regions.image_size || throw(
        DimensionMismatch("pyramid detector-image extent is invalid"),
    )
    selected = pyramid_selected_pixel_count(plan.normalization)
    size(reconstruction_pixels) == (PYRAMID_PUPIL_COUNT, selected) || throw(
        DimensionMismatch("pyramid reconstruction-pixel extent is invalid"),
    )
    length(mean_pupil_intensity) == 1 || throw(
        DimensionMismatch("mean-pupil-intensity output must contain one value"),
    )
    _check_pyramid_pixel_workspace(workspace, plan.normalization)
    _pyramid_pixel_aliases_workspace(reconstruction_pixels, workspace) && throw(
        ArgumentError("reconstruction pixels must not alias Workspace storage"),
    )
    _pyramid_pixel_aliases_workspace(mean_pupil_intensity, workspace) && throw(
        ArgumentError("mean pupil intensity must not alias Workspace storage"),
    )
    _pyramid_pixel_aliases_workspace(image, workspace) && throw(
        ArgumentError("detector image must not alias Workspace storage"),
    )
    Base.mightalias(reconstruction_pixels, mean_pupil_intensity) && throw(
        ArgumentError("pyramid image outputs must not overlap"),
    )
    for indices in (plan.selected_indices, plan.transposed_indices)
        (_pyramid_pixel_aliases_workspace(indices, workspace) ||
         Base.mightalias(reconstruction_pixels, indices) ||
         Base.mightalias(mean_pupil_intensity, indices)) && throw(
            ArgumentError("selected pupil indices must not alias writable execution storage"),
        )
    end
    run_starts = plan.transposed_run_starts
    (_pyramid_pixel_aliases_workspace(run_starts, workspace) ||
     Base.mightalias(reconstruction_pixels, run_starts) ||
     Base.mightalias(mean_pupil_intensity, run_starts)) && throw(
        ArgumentError("selected pupil runs must not alias writable execution storage"),
    )
    return nothing
end

function _stage_pyramid_selected_pixels_indexed!(
    workspace::PyramidPixelWorkspace{Float32},
    plan::PyramidPixelImagePlan,
    image::AbstractMatrix{Float32},
    gain::Float32,
)
    selected_count = pyramid_selected_pixel_count(plan.normalization)
    storage, indices = _pyramid_image_storage(plan, image)
    valid = true
    @inbounds for pupil in axes(indices, 2)
        @simd for selected in axes(indices, 1)
            value = gain * storage[indices[selected, pupil]]
            valid &= isfinite(value)
            workspace.staged_pixels[
                (pupil - 1) * selected_count + selected
            ] = value
        end
    end
    return valid
end

_stage_pyramid_selected_pixels!(
    workspace::PyramidPixelWorkspace{Float32},
    plan::PyramidPixelImagePlan,
    image::AbstractMatrix{Float32},
    gain::Float32,
) = _stage_pyramid_selected_pixels_indexed!(workspace, plan, image, gain)

# Run overhead pays off only for sufficiently long selected streams.
const _PYRAMID_TRANSPOSED_RUN_MIN_SELECTED_PIXELS = 1_024
const _PYRAMID_TRANSPOSED_RUN_MIN_AVERAGE_LENGTH = 16

@inline function _pyramid_image_use_transposed_runs(plan::PyramidPixelImagePlan)
    selected_count = pyramid_selected_pixel_count(plan.normalization)
    run_count = length(plan.transposed_run_starts) - 1
    return selected_count >= _PYRAMID_TRANSPOSED_RUN_MIN_SELECTED_PIXELS &&
        div(selected_count, run_count) >= _PYRAMID_TRANSPOSED_RUN_MIN_AVERAGE_LENGTH
end

function _stage_pyramid_selected_pixels!(
    workspace::PyramidPixelWorkspace{Float32},
    plan::PyramidPixelImagePlan,
    image::Transpose{Float32,Matrix{Float32}},
    gain::Float32,
)
    selected_count = pyramid_selected_pixel_count(plan.normalization)
    storage = parent(image)
    indices = plan.transposed_indices
    starts = plan.transposed_run_starts
    if !_pyramid_image_use_transposed_runs(plan)
        return _stage_pyramid_selected_pixels_indexed!(workspace, plan, image, gain)
    end
    valid = true
    @inbounds for pupil in axes(indices, 2)
        for run in 1:length(starts)-1
            first = starts[run]
            source = indices[first, pupil]
            destination = (pupil - 1) * selected_count + first
            run_valid = true
            @simd for offset in 0:(starts[run + 1] - first - 1)
                value = gain * storage[source + offset]
                run_valid &= isfinite(value)
                workspace.staged_pixels[destination + offset] = value
            end
            valid &= run_valid
        end
    end
    return valid
end

@inline function _reject_pyramid_pixel_image!(
    workspace::PyramidPixelWorkspace,
    failure::PyramidPixelImageFailure,
)
    workspace.candidate_ready = false
    workspace.status[1] = Int32(failure)
    workspace.completion_status[1] = Int32(failure)
    return failure
end

function _stage_pyramid_pixel_image!(
    workspace::PyramidPixelWorkspace{Float32},
    plan::PyramidPixelImagePlan,
    image::AbstractMatrix{Float32},
)
    workspace.candidate_ready = false
    workspace.status[1] = Int32(PyramidPixelValid)
    workspace.completion_status[1] = Int32(PyramidPixelValid)
    mean, failure = _pyramid_image_mean(plan, image)
    isnothing(failure) || return _reject_pyramid_pixel_image!(workspace, failure)

    isfinite(mean) || return _reject_pyramid_pixel_image!(
        workspace,
        PyramidPixelImageNonFiniteMean,
    )
    minimum_mean = plan.minimum_mean_pupil_intensity
    if minimum_mean !== nothing && mean <= minimum_mean
        return _reject_pyramid_pixel_image!(workspace, PyramidPixelImageInsufficientFlux)
    end
    candidate_gain = mean > 0.0f0 ? inv(mean) : 0.0f0
    isfinite(candidate_gain) || return _reject_pyramid_pixel_image!(
        workspace,
        PyramidPixelImageNonFiniteNormalizationGain,
    )
    workspace.staged_mean_pupil_intensity[1] = mean
    workspace.staged_reciprocal_current_frame_mean[1] = candidate_gain

    gain = workspace.reciprocal_previous_frame_mean[1]
    valid = _stage_pyramid_selected_pixels!(workspace, plan, image, gain)
    # Candidates are disposable on failure. No caller output or previous gain
    # changes until every selected result has passed the same finite check.
    valid || return _reject_pyramid_pixel_image!(workspace, PyramidPixelImageNonFiniteOutput)
    return nothing
end

function _publish_pyramid_pixel_image!(
    reconstruction_pixels::AbstractMatrix{Float32},
    mean_pupil_intensity::AbstractVector{Float32},
    workspace::PyramidPixelWorkspace,
    plan::PyramidPixelImagePlan,
)
    selected_count = pyramid_selected_pixel_count(plan.normalization)
    @inbounds for pupil in 1:PYRAMID_PUPIL_COUNT
        for selected in 1:selected_count
            reconstruction_pixels[pupil, selected] = workspace.staged_pixels[
                (pupil - 1) * selected_count + selected
            ]
        end
    end
    mean_pupil_intensity[1] = workspace.staged_mean_pupil_intensity[1]
    workspace.candidate_ready = true
    return nothing
end

# Dense Julia outputs have four adjacent pupils per selected pixel. Checked
# callers prove the (4, selected_count) shape and disjoint workspace/output
# storage. Each SIMD iteration owns four distinct output cells; the four
# source planes are read-only. Native row-major and generic outputs retain
# the pupil-major method above.
function _publish_pyramid_pixel_image!(
    reconstruction_pixels::Matrix{Float32},
    mean_pupil_intensity::AbstractVector{Float32},
    workspace::PyramidPixelWorkspace{Float32,Vector{Float32}},
    plan::PyramidPixelImagePlan,
)
    selected_count = pyramid_selected_pixel_count(plan.normalization)
    staged = workspace.staged_pixels
    @inbounds @simd ivdep for selected in 1:selected_count
        reconstruction_pixels[4selected - 3] = staged[selected]
        reconstruction_pixels[4selected - 2] = staged[selected_count + selected]
        reconstruction_pixels[4selected - 1] = staged[2selected_count + selected]
        reconstruction_pixels[4selected] = staged[3selected_count + selected]
    end
    mean_pupil_intensity[1] = workspace.staged_mean_pupil_intensity[1]
    workspace.candidate_ready = true
    return nothing
end

@inline function _finish_pyramid_pupil_image!(
    ::Nothing,
    reconstruction_pixels,
    mean_pupil_intensity,
    workspace,
    plan,
)
    _publish_pyramid_pixel_image!(
        reconstruction_pixels,
        mean_pupil_intensity,
        workspace,
        plan,
    )
    return nothing
end

@inline _finish_pyramid_pupil_image!(
    failure::PyramidPixelImageFailure,
    reconstruction_pixels,
    mean_pupil_intensity,
    workspace,
    plan,
) = failure

"""Float32 image-backed pyramid pupil normalization.

Select at most one of ordered and parallel summation. When configured, a mean pupil intensity
at or below the minimum rejects the frame and preserves the previous normalization.
"""
@algorithm PyramidPupilImageF32 begin
    label = "pyramid-pupil-image-f32"
    failure = PyramidPixelImageFailure

    """
    Configuration for PyramidPupilImageF32. The default uses the backend's
    ordinary reduction policy. `ordered_sum=true` selects a Float32 sum in
    pupil, row, and column order. `parallel_sum=true` selects the same fixed
    Float64 reduction tree on CPU and CUDA. `minimum_mean_pupil_intensity`
    sets an optional inclusive rejection floor for the full-pupil mean.
    """
    @configuration PyramidPupilImageF32Configuration begin
        image_size::NTuple{2,Int} => graph_rebuild
        pupil_size::NTuple{2,Int} => graph_rebuild
        pupil_origins::Vector{Vector{Int}} => graph_rebuild
        pupil_mask::Union{Nothing,Vector{Bool}} => construction
        (ordered_sum::Bool = false) => construction
        (parallel_sum::Bool = false) => construction
        (minimum_mean_pupil_intensity::Union{Nothing,Float32} = nothing) => construction
    end

    ports(configuration) = (
        input(
            :image,
            schema_element_type(CALIBRATED_PIXELS_V1),
            configuration.image_size,
            CALIBRATED_PIXELS_V1,
        ),
        output(
            :reconstruction_pixels,
            schema_element_type(PYRAMID_RECONSTRUCTION_PIXELS_V1),
            (
                PYRAMID_PUPIL_COUNT,
                _configured_pyramid_selected_pixel_count(
                    configuration.pupil_mask,
                    configuration.pupil_size[1],
                    configuration.pupil_size[2],
                ),
            ),
            PYRAMID_RECONSTRUCTION_PIXELS_V1;
            name="reconstruction-pixels",
            metadata_from=:image,
        ),
        output(
            :mean_pupil_intensity,
            schema_element_type(PYRAMID_MEAN_PUPIL_INTENSITY_V1),
            (1,),
            PYRAMID_MEAN_PUPIL_INTENSITY_V1;
            name="mean-pupil-intensity",
            metadata_from=:image,
        ),
        parameter(
            :pupil_origins,
            schema_element_type(REGION_ORIGINS_V1),
            (PYRAMID_PUPIL_COUNT, 2),
            REGION_ORIGINS_V1;
            name="pupil-origins",
            replace=(plan, values) ->
                _replace_pyramid_image_origins(plan, values),
        ),
        parameter(
            :pupil_mask,
            schema_element_type(PYRAMID_PUPIL_MASK_V1),
            configuration.pupil_size,
            PYRAMID_PUPIL_MASK_V1;
            name="pupil-mask",
            replace=(plan, values) -> _replace_pyramid_image_mask(plan, values),
        ),
    )

    prepare(configuration) = begin
        pupil_pixels = Base.checked_mul(
            configuration.pupil_size[1],
            configuration.pupil_size[2],
        )
        isnothing(configuration.pupil_mask) ||
            length(configuration.pupil_mask) == pupil_pixels || throw(
            DimensionMismatch(
                "pupil_mask must contain $pupil_pixels row-major values",
            ),
        )
        pupil_mask = isnothing(configuration.pupil_mask) ?
                     trues(pupil_pixels) : configuration.pupil_mask
        plan = PyramidPixelImagePlan(
            configuration.image_size,
            configuration.pupil_size,
            _configured_pyramid_image_origins(configuration.pupil_origins),
            pupil_mask;
            ordered_sum=configuration.ordered_sum,
            parallel_sum=configuration.parallel_sum,
            minimum_mean_pupil_intensity=configuration.minimum_mean_pupil_intensity,
        )
        (plan=plan, workspace=PyramidPixelWorkspace(plan.normalization))
    end

    process!(plan, workspace) = begin
        _check_pyramid_pixel_image_execution(
            reconstruction_pixels,
            mean_pupil_intensity,
            workspace,
            plan,
            image,
        )
        result = _stage_pyramid_pixel_image!(workspace, plan, image)
        _finish_pyramid_pupil_image!(
            result,
            reconstruction_pixels,
            mean_pupil_intensity,
            workspace,
            plan,
        )
    end
end

PyramidPupilImageF32Configuration(image_size, pupil_size, pupil_origins, pupil_mask) =
    PyramidPupilImageF32Configuration(image_size, pupil_size, pupil_origins, pupil_mask,
        false, false, nothing)

PyramidPupilImageF32Configuration(image_size, pupil_size, pupil_origins, pupil_mask, ordered_sum) =
    PyramidPupilImageF32Configuration(image_size, pupil_size, pupil_origins, pupil_mask,
        ordered_sum, false, nothing)
