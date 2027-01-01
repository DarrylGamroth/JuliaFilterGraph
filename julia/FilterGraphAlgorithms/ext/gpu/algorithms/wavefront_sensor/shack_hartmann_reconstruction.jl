import FilterGraphAlgorithms:
    DenseReconstructionNonFiniteInput,
    DenseReconstructionNonFiniteOutput,
    complete!,
    enqueue!,
    preflight,
    reset!

const SHACK_HARTMANN_RECONSTRUCTION_DEFAULT_LANES = 128

@inline function _projection_partial(
    weights::NamedTuple{(:x, :y)}, input, row, lane, ::Val{Lanes}, value, ::Type,
) where {Lanes}
    for subaperture in lane:Lanes:size(input, 1)
        @inbounds begin
            value = fma(
                _projection_coefficient(weights.x, subaperture, row),
                input[subaperture, 1],
                value,
            )
            value = fma(
                _projection_coefficient(weights.y, subaperture, row),
                input[subaperture, 2],
                value,
            )
        end
    end
    return value
end

struct ShackHartmannReconstruction{
    ValidateInput,
    Reconstruct,
    ValidateOutput,
    Output,
    Status,
    XReconstructor,
    YReconstructor,
    Slopes,
    L,
}
    validate_input!::ValidateInput
    reconstruct!::Reconstruct
    validate_output!::ValidateOutput
    output::Output
    frame_status::Status
    x_reconstructor::XReconstructor
    y_reconstructor::YReconstructor
    slopes::Slopes
    lanes::L
    input_failure::Int32
    output_failure::Int32
end

function _prepare_shack_hartmann_capture(
    ::CompleteTransition,
    device,
    prepared,
    outputs::Tuple,
    inputs::Tuple,
    frame_status,
    node_index::Int32,
    workgroups=nothing,
)
    length(outputs) == 1 || throw(
        ArgumentError(
            "Shack–Hartmann reconstruction capture requires one output",
        ),
    )
    length(inputs) == 1 || throw(
        ArgumentError(
            "Shack–Hartmann reconstruction capture requires one input",
        ),
    )
    output = only(outputs)
    slopes = only(inputs)
    FilterGraphAlgorithms._validate_declared_array(
        FilterGraphAlgorithms.algorithm_format(prepared, Symbol("ordered-input")),
        slopes,
    )
    FilterGraphAlgorithms._validate_declared_array(
        FilterGraphAlgorithms.algorithm_format(prepared, :output),
        output,
    )
    _require_capture_array("Shack-Hartmann slope input", slopes, device)
    _require_capture_array("reconstructed controller output", output, device)
    _require_capture_array("captured frame status", frame_status, device)

    matrix = prepared.plan.matrix
    x_reconstructor = _capture_transposed_coefficients(device, matrix, 1:2:size(matrix, 2))
    y_reconstructor = _capture_transposed_coefficients(device, matrix, 2:2:size(matrix, 2))
    lanes = isnothing(workgroups) ?
            SHACK_HARTMANN_RECONSTRUCTION_DEFAULT_LANES :
            workgroups.shack_hartmann_reconstruction_lanes
    _require_reduction_lanes(lanes)
    backend = KernelAbstractions.get_backend(output)
    return ShackHartmannReconstruction(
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
        x_reconstructor,
        y_reconstructor,
        slopes,
        Val(lanes),
        _failure_code(node_index, DenseReconstructionNonFiniteInput),
        _failure_code(node_index, DenseReconstructionNonFiniteOutput),
    )
end

preflight(::ShackHartmannReconstruction) = nothing

function enqueue!(
    captured::ShackHartmannReconstruction,
)
    captured.validate_input!(
        captured.frame_status,
        captured.slopes,
        captured.input_failure;
        ndrange=VALIDATION_WORKGROUP_SIZE,
    )
    captured.reconstruct!(
        captured.output,
        captured.frame_status,
        (; x=captured.x_reconstructor, y=captured.y_reconstructor),
        captured.slopes,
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
    captured::ShackHartmannReconstruction,
    status::Int32,
)
    status == captured.input_failure && return DenseReconstructionNonFiniteInput
    status == captured.output_failure && return DenseReconstructionNonFiniteOutput
    return nothing
end

reset!(captured::ShackHartmannReconstruction) =
    captured

FilterGraphAlgorithms.preserves_inputs(::ShackHartmannReconstruction) = true
FilterGraphAlgorithms.finite_output(::ShackHartmannReconstruction, ::Val{1}) = true
FilterGraphAlgorithms.validation_bindings(c::ShackHartmannReconstruction) =
    (; inputs=(c.slopes,), outputs=(c.output,), status=c.frame_status)

function FilterGraphAlgorithms.prepare_validation(c::ShackHartmannReconstruction, proofs::Tuple{Bool})
    only(proofs) || return c
    return ShackHartmannReconstruction(
        _FiniteInput(), c.reconstruct!, c.validate_output!, c.output, c.frame_status,
        c.x_reconstructor, c.y_reconstructor, c.slopes, c.lanes,
        c.input_failure, c.output_failure,
    )
end
