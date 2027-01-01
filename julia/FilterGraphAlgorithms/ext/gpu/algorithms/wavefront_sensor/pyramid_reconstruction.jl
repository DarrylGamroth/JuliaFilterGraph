import FilterGraphAlgorithms:
    DenseReconstructionNonFiniteInput,
    DenseReconstructionNonFiniteOutput,
    DenseReconstructorPlan,
    DenseReconstructorWorkspace,
    PreparedAlgorithm,
    DenseVectorReconstructorF32,
    complete!,
    enqueue!,
    preflight,
    reset!

const PYRAMID_RECONSTRUCTION_DEFAULT_LANES = 256

@inline function _projection_partial(
    weights::NamedTuple{(:pyramid,)}, input, row, lane, ::Val{Lanes}, value, ::Type,
) where {Lanes}
    selected_coordinate_count = size(input, 1)
    for component in 1:2
        for coordinate in lane:Lanes:selected_coordinate_count
            matrix_column = (component - 1) * selected_coordinate_count + coordinate
            @inbounds value = fma(
                weights.pyramid[matrix_column, row],
                input[coordinate, component],
                value,
            )
        end
    end
    return value
end

struct PyramidReconstruction{
    ValidateInput,
    Reconstruct,
    ValidateOutput,
    O,
    S,
    R,
    I,
    L,
}
    validate_input!::ValidateInput
    reconstruct!::Reconstruct
    validate_output!::ValidateOutput
    output::O
    frame_status::S
    transposed_reconstructor::R
    input::I
    lanes::L
    input_failure::Int32
    output_failure::Int32
end

function _prepare_i4q_capture(
    ::CompleteTransition,
    device,
    prepared::PreparedAlgorithm{
        DenseVectorReconstructorF32,
        <:DenseReconstructorPlan,
        <:DenseReconstructorWorkspace,
    },
    outputs::Tuple,
    inputs::Tuple,
    frame_status,
    node_index::Int32,
    workgroups=nothing,
)
    length(outputs) == 1 || throw(
        ArgumentError("DenseVectorReconstructorF32 capture requires one output"),
    )
    length(inputs) == 1 || throw(
        ArgumentError("DenseVectorReconstructorF32 capture requires one input"),
    )
    output = only(outputs)
    input = only(inputs)
    FilterGraphAlgorithms._validate_declared_array(
        FilterGraphAlgorithms.algorithm_format(prepared, Symbol("ordered-input")),
        input,
    )
    FilterGraphAlgorithms._validate_declared_array(
        FilterGraphAlgorithms.algorithm_format(prepared, :output),
        output,
    )
    _require_capture_array("pyramid I4Q signal input", input, device)
    _require_capture_array("reconstructed controller output", output, device)
    _require_capture_array("captured frame status", frame_status, device)

    transposed_reconstructor =
        _capture_array(device, permutedims(prepared.plan.matrix))
    lanes = isnothing(workgroups) ?
            PYRAMID_RECONSTRUCTION_DEFAULT_LANES :
            workgroups.pyramid_reconstruction_lanes
    _require_reduction_lanes(lanes)
    backend = KernelAbstractions.get_backend(output)
    return PyramidReconstruction(
        _validate_projection_values!(
            backend,
            VALIDATION_WORKGROUP_SIZE,
        ),
        _transposed_projection!(
            backend,
            (lanes, 1),
        ),
        _validate_projection_values!(
            backend,
            VALIDATION_WORKGROUP_SIZE,
        ),
        output,
        frame_status,
        transposed_reconstructor,
        input,
        Val(lanes),
        _failure_code(node_index, DenseReconstructionNonFiniteInput),
        _failure_code(node_index, DenseReconstructionNonFiniteOutput),
    )
end

preflight(::PyramidReconstruction) = nothing

function enqueue!(captured::PyramidReconstruction)
    captured.validate_input!(
        captured.frame_status,
        captured.input,
        captured.input_failure;
        ndrange=VALIDATION_WORKGROUP_SIZE,
    )
    captured.reconstruct!(
        captured.output,
        captured.frame_status,
        (; pyramid=captured.transposed_reconstructor),
        captured.input,
        captured.lanes,
        Val(eltype(captured.output));
        ndrange=(
            _lane_count(captured.lanes),
            length(captured.output),
        ),
    )
    captured.validate_output!(
        captured.frame_status,
        captured.output,
        captured.output_failure;
        ndrange=VALIDATION_WORKGROUP_SIZE,
    )
    return nothing
end

function complete!(
    captured::PyramidReconstruction,
    status::Int32,
)
    status == captured.input_failure && return DenseReconstructionNonFiniteInput
    status == captured.output_failure && return DenseReconstructionNonFiniteOutput
    return nothing
end

reset!(captured::PyramidReconstruction) = captured

FilterGraphAlgorithms.preserves_inputs(::PyramidReconstruction) = true
FilterGraphAlgorithms.finite_output(::PyramidReconstruction, ::Val{1}) = true
FilterGraphAlgorithms.validation_bindings(c::PyramidReconstruction) =
    (; inputs=(c.input,), outputs=(c.output,), status=c.frame_status)

function FilterGraphAlgorithms.prepare_validation(c::PyramidReconstruction, proofs::Tuple{Bool})
    only(proofs) || return c
    return PyramidReconstruction(
        _FiniteInput(), c.reconstruct!, c.validate_output!, c.output, c.frame_status,
        c.transposed_reconstructor, c.input, c.lanes, c.input_failure, c.output_failure,
    )
end
