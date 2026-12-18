function _pack_pyramid_signal!(ordered, signal)
    input_index = 1
    for component in 1:2
        for coordinate in 1:size(signal, 1)
            value = signal[coordinate, component]
            isfinite(value) || return nothing
            ordered[input_index] = value
            input_index += 1
        end
    end
    return ordered
end

# A contiguous Julia matrix already stores the X column followed by Y.
# Use an immutable vector wrapper. vec(::Matrix) allocates a new array header.
function _pack_pyramid_signal!(::Vector{T}, signal::Matrix{T}) where {T}
    ordered = Base.ReshapedArray(signal, (length(signal),), ())
    return _reconstructor_all_finite(ordered) ? ordered : nothing
end

_process_pyramid_reconstruction!(reconstructed, workspace, plan, signal) =
    _reconstruct_pairs!(_pack_pyramid_signal!, reconstructed, workspace, plan, signal)

"""
Map a selected two-coordinate pyramid differential signal through a dense
reconstructor to a Float32 reconstructed vector. Matrix coefficients define
the conversion from normalized signal units to output units.
"""
@algorithm PyramidReconstructorF32 begin
    label = "pwfs-reconstructor-f32"
    failure = DenseReconstructionFailure
    operation = DenseF32Operation()

    """
    Set reconstructed count, selected coordinate count, and output schema.
    The optional initial matrix maps the flattened two-coordinate signal to the
    reconstructed vector and may be replaced at the reconstructor parameter port.
    """
    @configuration PyramidReconstructorF32Configuration begin
        reconstructed_count::Int => graph_rebuild
        selected_coordinate_count::Int => graph_rebuild
        initial_reconstructor::Union{Nothing,Vector{Float32}} => construction
        reconstructed_schema::String => graph_rebuild
    end

    ports(configuration) = (
        input(
            :signal,
            schema_element_type(PYRAMID_I4Q_SIGNAL_V1),
            (configuration.selected_coordinate_count, 2),
            PYRAMID_I4Q_SIGNAL_V1;
            name="signal",
        ),
        output(
            :reconstructed,
            Float32,
            (configuration.reconstructed_count,),
            configuration.reconstructed_schema;
            metadata_from=:signal,
        ),
        parameter(
            :reconstructor,
            schema_element_type(PYRAMID_I4Q_RECONSTRUCTOR_V1),
            (
                configuration.reconstructed_count,
                Base.Checked.checked_mul(
                    configuration.selected_coordinate_count,
                    2,
                ),
            ),
            PYRAMID_I4Q_RECONSTRUCTOR_V1;
            replace=(_plan, values) -> _owned_dense_reconstructor(values),
        ),
    )

    prepare(configuration) = begin
        signal_count = Base.Checked.checked_mul(
            configuration.selected_coordinate_count,
            2,
        )
        plan = DenseReconstructorPlan(
            Float32,
            configuration.reconstructed_count,
            signal_count,
            configuration.initial_reconstructor,
        )
        (plan=plan, workspace=DenseReconstructorWorkspace(plan))
    end

    process!(plan, workspace) = begin
        _process_pyramid_reconstruction!(
            reconstructed,
            workspace,
            plan,
            signal,
        )
    end
end
