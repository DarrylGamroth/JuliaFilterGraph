import FilterGraphAlgorithms:
    DenseReconstructionNonFiniteInput,
    DenseReconstructionNonFiniteOutput,
    DenseReconstructorPlan,
    DenseVectorReconstructorF32,
    PreparedAlgorithm,
    _supports_validation_reuse,
    complete!,
    enqueue!,
    preflight,
    reset!
using LinearAlgebra: Diagonal

struct DenseVectorReconstruction{
    ValidateInput,
    Project,
    ValidateOutput,
    O,
    S,
    R,
    I,
}
    validate_input!::ValidateInput
    reconstruct::Project
    validate_output!::ValidateOutput
    output::O
    frame_status::S
    reconstructor::R
    input::I
    input_failure::Int32
    output_failure::Int32
end


_prepare_dense_vector_projection(device, matrix, output, input, _status, lanes) =
    _prepare_projection(device, matrix, output, input, lanes)

struct CompactReconstructorProjection{Launch,Coefficients}
    project!::Launch
    coefficients::Coefficients
    finite_for_finite_input::Bool
end

_compact_projection_bounded(device, matrix) = false
_finite_dense_reconstruction_output(projection::CompactReconstructorProjection, ::_FiniteInput) =
    projection.finite_for_finite_input

_capture_reconstructor(device, matrix::FilterGraphAlgorithms._WideVectorProjection) =
    _capture_array(device, matrix.coefficients)
_capture_reconstructor(device, matrix::Diagonal) = _capture_array(device, matrix.diag)
_capture_reconstructor(device, matrix::FilterGraphAlgorithms._UniformReconstructor) = matrix.scale
_capture_reconstructor(device, matrix::FilterGraphAlgorithms._SelectionReconstructor) =
    _capture_array(device, matrix.columns)

_is_identity_reconstructor(::Any) = false
_is_identity_reconstructor(matrix::FilterGraphAlgorithms._UniformReconstructor) = isone(matrix.scale)

function _prepare_dense_vector_projection(
    device, matrix::Union{Diagonal,FilterGraphAlgorithms._WideVectorProjection,
        FilterGraphAlgorithms._UniformReconstructor,
        FilterGraphAlgorithms._SelectionReconstructor}, output, input, _status, _lanes,
)
    size(matrix) == (length(output), length(input)) ||
        throw(DimensionMismatch("compact reconstructor dimensions"))
    if matrix isa FilterGraphAlgorithms._WideVectorProjection && length(input) != 2
        # The reduction order is part of the feedback contract, independent
        # of the graph's preferred workgroup size for ordinary dense products.
        lanes = 32
        _require_capture_workgroup(device, lanes; shared_memory=lanes * sizeof(Float64))
        backend = KernelAbstractions.get_backend(output)
        return KAProjection(
            _transposed_projection!(backend, (lanes, 1)),
            _capture_array(device, permutedims(matrix.coefficients)),
            Val(lanes), Val(Float64),
        )
    end
    if _is_identity_reconstructor(matrix)
        return _prepare_projection_execution(
            FilterGraphAlgorithms.IdentityProjection(), device, matrix, output, input,
        )
    end
    _require_capture_workgroup(device, PROJECTION_WORKGROUP_SIZE)
    backend = KernelAbstractions.get_backend(output)
    return CompactReconstructorProjection(
        _compact_reconstructor_projection!(backend, PROJECTION_WORKGROUP_SIZE),
        _capture_reconstructor(device, matrix),
        _compact_projection_bounded(device, matrix),
    )
end

@inline _reconstruct_coordinate(matrix::AbstractMatrix{Float32}, input, row) =
    FilterGraphAlgorithms._two_axis_projection(matrix, input, row)
@inline _reconstruct_coordinate(scale::AbstractFloat, input, row) = @inbounds scale * input[row]
@inline _reconstruct_coordinate(diagonal::AbstractVector{<:AbstractFloat}, input, row) =
    @inbounds diagonal[row] * input[row]
@inline _reconstruct_coordinate(columns::AbstractVector{<:Integer}, input, row) =
    @inbounds input[columns[row]]

# Input validation covers all coordinates, including those omitted by a compact
# projection. On a rejected frame, leave the candidate untouched.
@kernel function _compact_reconstructor_projection!(output, status, coefficients, input)
    row = @index(Global, Linear)
    if row <= length(output) && @inbounds(iszero(status[1]))
        @inbounds output[row] = _reconstruct_coordinate(coefficients, input, row)
    end
end

function _enqueue_projection!(projection::CompactReconstructorProjection, output, status, input)
    projection.project!(output, status, projection.coefficients, input; ndrange=length(output))
    return nothing
end

_projection_matrix(::CompactReconstructorProjection) = nothing

# A compact array of column indices performs no floating-point arithmetic.
# Diagonal coefficients and uniform scales keep their ordinary output check.
function _projection_with_finite_input(
    project::CompactReconstructorProjection{K,C}, validate!,
) where {K,C<:AbstractVector{<:Integer}}
    _supports_validation_reuse(KernelAbstractions.get_backend(project.coefficients)) ||
        return project, validate!
    return project, _FiniteInput()
end

_finalize_reconstruction(device, matrix, captured) = captured

function _prepare_capture(
    protocol::CompleteTransition,
    device,
    prepared::PreparedAlgorithm{DenseVectorReconstructorF32,
        <:DenseReconstructorPlan},
    outputs::Tuple,
    inputs::Tuple,
    frame_status,
    node_index::Int32,
    workgroups=nothing,
)
    # The prepared measurement coordinates select the same reduction on every replay.
    order = prepared.plan.coordinates
    if order === :axis_major
        return _prepare_i4q_capture(protocol, device, prepared, outputs, inputs,
            frame_status, node_index, workgroups)
    elseif order === :interleaved
        return _prepare_shack_hartmann_capture(protocol, device, prepared, outputs, inputs,
            frame_status, node_index, workgroups)
    elseif order === :pupil_major
        return _prepare_pupil_capture(protocol, device, prepared, outputs, inputs,
            frame_status, node_index, workgroups)
    end
    backend = _check_capture_ports(device, prepared, outputs, inputs, frame_status)
    output = only(outputs)
    input = only(inputs)

    lanes = isnothing(workgroups) ?
            COOPERATIVE_PROJECTION_DEFAULT_LANES :
            workgroups.projection_lanes
    reconstruct = _prepare_dense_vector_projection(
        device,
        prepared.plan.matrix,
        output,
        input,
        frame_status,
        lanes,
    )
    captured = DenseVectorReconstruction(
        _validate_projection_values!(
            backend,
            VALIDATION_WORKGROUP_SIZE,
        ),
        reconstruct,
        _validate_projection_values!(
            backend,
            VALIDATION_WORKGROUP_SIZE,
        ),
        output,
        frame_status,
        _projection_matrix(reconstruct),
        input,
        _failure_code(
            node_index,
            DenseReconstructionNonFiniteInput,
        ),
        _failure_code(
            node_index,
            DenseReconstructionNonFiniteOutput,
        ),
    )
    return _finalize_reconstruction(device, prepared.plan.matrix, captured)
end

preflight(::DenseVectorReconstruction) = nothing

enqueue!(captured::DenseVectorReconstruction) =
    _enqueue_dense_vector_reconstruction!(captured.reconstruct, captured)

_finite_dense_reconstruction_output(projection, validate_input!) = false

_enqueue_dense_vector_reconstruction!(projection, captured::DenseVectorReconstruction) =
    _enqueue_validated_projection!(projection, captured)

function _enqueue_validated_projection!(projection, captured::DenseVectorReconstruction)
    captured.validate_input!(
        captured.frame_status,
        captured.input,
        captured.input_failure;
        ndrange=VALIDATION_WORKGROUP_SIZE,
    )
    _enqueue_projection!(
        projection,
        captured.output,
        captured.frame_status,
        captured.input,
    )
    if !_finite_dense_reconstruction_output(projection, captured.validate_input!)
        captured.validate_output!(
            captured.frame_status,
            captured.output,
            captured.output_failure;
            ndrange=VALIDATION_WORKGROUP_SIZE,
        )
    end
    return nothing
end

function complete!(
    captured::DenseVectorReconstruction,
    status::Int32,
)
    status == captured.input_failure &&
        return DenseReconstructionNonFiniteInput
    status == captured.output_failure &&
        return DenseReconstructionNonFiniteOutput
    return nothing
end

reset!(captured::DenseVectorReconstruction) = captured

FilterGraphAlgorithms.validation_bindings(c::DenseVectorReconstruction) =
    (; inputs=(c.input,), outputs=(c.output,), status=c.frame_status)

FilterGraphAlgorithms.preserves_inputs(::DenseVectorReconstruction) = true

# CUDA qualifies using the validated dense output as a proof for later nodes.
FilterGraphAlgorithms.finite_output(c::DenseVectorReconstruction, ::Val{1}) =
    _supports_validation_reuse(KernelAbstractions.get_backend(c.frame_status))

function FilterGraphAlgorithms.prepare_validation(c::DenseVectorReconstruction, proofs::Tuple{Bool})
    only(proofs) || return c
    project, validate! = _projection_with_finite_input(c.reconstruct, c.validate_output!)
    return DenseVectorReconstruction(
        _FiniteInput(), project, validate!, c.output, c.frame_status,
        c.reconstructor, c.input, c.input_failure, c.output_failure,
    )
end
