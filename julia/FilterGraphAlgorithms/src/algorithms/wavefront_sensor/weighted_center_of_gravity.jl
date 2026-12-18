"""
Prepared calibrated per-pixel weighted center-of-gravity measurement for one
selected detector region.

The prepared dimensionless weight at each selected pixel multiplies its
calibrated value before flux and coordinate moments are accumulated. Weights
are finite and nonnegative, but are deliberately not normalized. Pixel
thresholding remains in calibrated-pixel units, while the flux threshold
applies to the weighted flux Σ(wᵢ·Iᵢ). A non-finite pixel makes the measurement
invalid even when its prepared weight is zero. CPU X/Y moments use Float32
fused multiply-add after the weighted pixel has rounded to Float32; flux uses
ordinary ordered addition.
"""
struct WeightedCenterOfGravityPlan <: AbstractAlgorithmPlan
    x_coordinates::Vector{Float32}
    y_coordinates::Vector{Float32}
    weights::Vector{Float32}
    reference_x::Float32
    reference_y::Float32
    pixel_threshold_enabled::Bool
    pixel_threshold::Float32
    flux_threshold::Float32
end

function WeightedCenterOfGravityPlan(
    x_coordinates,
    y_coordinates,
    weights,
    reference_centroid,
    pixel_threshold::Union{Nothing,Float32},
    flux_threshold::Float32,
)
    center_of_gravity = CenterOfGravityPlan(
        x_coordinates,
        y_coordinates,
        reference_centroid,
        pixel_threshold,
        flux_threshold,
    )
    length(weights) == length(center_of_gravity.x_coordinates) || throw(
        DimensionMismatch("center-of-gravity weight extent does not match pixel count"),
    )
    prepared_weights = collect(Float32, weights)
    all(weight -> isfinite(weight) && weight >= 0.0f0, prepared_weights) || throw(
        ArgumentError("center-of-gravity weights must be finite and nonnegative"),
    )
    return WeightedCenterOfGravityPlan(
        center_of_gravity.x_coordinates,
        center_of_gravity.y_coordinates,
        prepared_weights,
        center_of_gravity.reference_x,
        center_of_gravity.reference_y,
        center_of_gravity.pixel_threshold_enabled,
        center_of_gravity.pixel_threshold,
        center_of_gravity.flux_threshold,
    )
end

function _replace_weighted_center_of_gravity_coordinates(
    plan::WeightedCenterOfGravityPlan,
    values,
)
    return WeightedCenterOfGravityPlan(
        view(values, :, 1),
        view(values, :, 2),
        plan.weights,
        (plan.reference_x, plan.reference_y),
        plan.pixel_threshold_enabled ? plan.pixel_threshold : nothing,
        plan.flux_threshold,
    )
end

function _replace_weighted_center_of_gravity_weights(
    plan::WeightedCenterOfGravityPlan,
    values,
)
    return WeightedCenterOfGravityPlan(
        plan.x_coordinates,
        plan.y_coordinates,
        values,
        (plan.reference_x, plan.reference_y),
        plan.pixel_threshold_enabled ? plan.pixel_threshold : nothing,
        plan.flux_threshold,
    )
end

@inline function _center_of_gravity_aliases_plan(
    array,
    plan::WeightedCenterOfGravityPlan,
)
    return Base.mightalias(array, plan.x_coordinates) ||
        Base.mightalias(array, plan.y_coordinates) ||
        Base.mightalias(array, plan.weights)
end

property_schema(::Type{WeightedCenterOfGravityPlan}) =
    property_schema(CenterOfGravityPlan)

property_values(plan::WeightedCenterOfGravityPlan) = _centroid_properties(plan)

function replace_properties(plan::WeightedCenterOfGravityPlan, values::NamedTuple)
    return WeightedCenterOfGravityPlan(
        plan.x_coordinates, plan.y_coordinates, plan.weights, _centroid_settings(values)...,
    )
end

"""
Compute a weighted center of gravity for one selected pixel vector. Publishes
reference-relative X/Y offsets in pixel-coordinate units, weighted flux in
input-pixel units (weights are dimensionless), and validity.
"""
@algorithm WeightedCenterOfGravityF32 begin
    label = "weighted-center-of-gravity-f32"
    properties = :runtime

    """
    Set pixel count, one initial `(X, Y)` coordinate pair and one initial weight
    per selected pixel. Reference and threshold values are runtime properties;
    coordinates and weights also have parameter ports.
    """
    @configuration WeightedCenterOfGravityF32Configuration begin
        pixel_count::Int => graph_rebuild
        initial_coordinates::Vector{Vector{Float32}} => construction
        initial_weights::Vector{Float32} => construction
    end

    ports(configuration) = (
        input(
            :pixels,
            schema_element_type(CENTER_OF_GRAVITY_PIXELS_V1),
            (configuration.pixel_count,),
            CENTER_OF_GRAVITY_PIXELS_V1,
        ),
        output(
            :centroid_offset,
            schema_element_type(CENTER_OF_GRAVITY_OFFSET_V1),
            (2,),
            CENTER_OF_GRAVITY_OFFSET_V1;
            name="centroid-offset",
            metadata_from=:pixels,
        ),
        output(
            :flux,
            schema_element_type(WEIGHTED_CENTER_OF_GRAVITY_FLUX_V1),
            (1,),
            WEIGHTED_CENTER_OF_GRAVITY_FLUX_V1;
            metadata_from=:pixels,
        ),
        output(
            :validity,
            schema_element_type(CENTER_OF_GRAVITY_VALIDITY_V1),
            (1,),
            CENTER_OF_GRAVITY_VALIDITY_V1;
            metadata_from=:pixels,
        ),
        parameter(
            :coordinates,
            schema_element_type(CENTER_OF_GRAVITY_COORDINATES_V1),
            (configuration.pixel_count, 2),
            CENTER_OF_GRAVITY_COORDINATES_V1;
            replace=(plan, values) ->
                _replace_weighted_center_of_gravity_coordinates(plan, values),
        ),
        parameter(
            :weights,
            schema_element_type(CENTER_OF_GRAVITY_WEIGHTS_V1),
            (configuration.pixel_count,),
            CENTER_OF_GRAVITY_WEIGHTS_V1;
            replace=(plan, values) ->
                _replace_weighted_center_of_gravity_weights(plan, values),
        ),
    )

    prepare(configuration) = begin
        configuration.pixel_count > 0 ||
            throw(ArgumentError("pixel_count must be positive"))
        x, y = _configured_center_of_gravity_coordinates(
            configuration.initial_coordinates,
            configuration.pixel_count,
        )
        WeightedCenterOfGravityPlan(
            x,
            y,
            configuration.initial_weights,
            (0.0f0, 0.0f0),
            nothing,
            0.0f0,
        )
    end

    process!(plan) = begin
        _check_centroid_outputs(centroid_offset, flux, validity, plan, pixels)
        _centroid_pixels!(centroid_offset, flux, validity, plan, pixels, plan.weights)
    end
end

function _weighted_centroid!(centroid_offset, flux, validity, pixels, x_coordinates,
        y_coordinates, weights, reference_x, reference_y, pixel_threshold_enabled,
        pixel_threshold, flux_threshold)
    # The device adapter passes arrays and scalars separately.
    settings = (; x_coordinates, y_coordinates, reference_x, reference_y,
        pixel_threshold_enabled, pixel_threshold, flux_threshold)
    return _centroid_pixels!(centroid_offset, flux, validity, settings, pixels, weights)
end
