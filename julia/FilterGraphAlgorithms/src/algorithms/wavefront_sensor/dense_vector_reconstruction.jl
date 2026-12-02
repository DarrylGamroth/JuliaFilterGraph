# Avoid a second matrix and a scatter when only a small amount of coefficient
# data would be skipped. This CPU crossover is expressed in bytes per product.
function _vector_packing_capacity(plan::DenseReconstructorPlan{Float32,Matrix{Float32}})
    rows, columns = size(plan.matrix)
    rows_to_omit = cld((64 * 1024) ÷ sizeof(Float32), columns)
    return max(0, rows - rows_to_omit)
end

_vector_packing_capacity(::DenseReconstructorPlan) = 0
_prepare_vector_reconstructor(plan::DenseReconstructorPlan) = plan
function _prepare_vector_reconstructor(plan::DenseReconstructorPlan{Float32,Matrix{Float32}})
    active = _packable_reconstructor_rows(plan.matrix, _vector_packing_capacity(plan))
    return _prepare_packed_reconstructor(plan, active)
end

function _replace_vector_reconstructor(plan, values)
    return _prepare_vector_reconstructor(_replace_dense_reconstructor_storage(plan, values))
end

# Indexed destinations can refer to the same element more than once. Keep the
# ordinary matrix product for wrappers outside the strided CPU vector interface.
function _multiply_vector_rows!(output, plan, input, scratch, execution, check_input)
    return _multiply_dense_reconstructor!(output, plan, input, check_input)
end

function _multiply_vector_rows!(output::StridedVector{Float32}, plan, input::StridedVector{Float32},
        scratch, execution::_PackedReconstructorRows{Float32}, check_input)
    # Every value within the finite magnitude bound is also finite. An
    # exceptional input goes through the original checked or trusted product.
    limit = execution.safe_input_limit
    safe = true
    @simd for value in input
        safe &= abs(value) <= limit
    end
    if _use_packed_rows(safe)
        return _multiply_packed_rows!(output, execution.active_rows, execution.coefficients, input, scratch)
    end
    return _multiply_dense_reconstructor!(output, plan, input, check_input)
end

function _process_dense_vector_reconstruction!(
    output::AbstractVector{T},
    workspace::DenseReconstructorWorkspace{T},
    plan::DenseReconstructorPlan{T},
    input::AbstractVector{T},
    check_input::Val=Val(true),
) where {T<:Union{Float32,Float64}}
    Base.require_one_based_indexing(output, input)
    matrix = plan.matrix
    length(output) == size(matrix, 1) || throw(
        DimensionMismatch("dense reconstruction output has an incompatible extent"),
    )
    length(input) == size(matrix, 2) || throw(
        DimensionMismatch("dense reconstruction input has an incompatible extent"),
    )
    Base.mightalias(output, input) && throw(
        ArgumentError("dense reconstruction input and output storage must not alias"),
    )
    Base.mightalias(output, matrix) && throw(
        ArgumentError("dense reconstruction output must not alias the prepared matrix"),
    )
    scratch = workspace.packed_output
    _validate_packed_storage(output, input, scratch, matrix, plan.execution)
    return _multiply_vector_rows!(output, plan, input, scratch, plan.execution, check_input)
end

"""
Float32 dense matrix reconstruction from one explicitly ordered input vector to
declared output coordinates. The matrix rows are output coordinates and columns
are the input vector order. It applies no slope ordering, scale, sign, or unit
conversion. It defaults to `NoCapture()`; a loaded CUDA or AMDGPU extension
may qualify captured execution for a selected device.

A direct [`process!`](@ref) call returns `DenseReconstructionNonFiniteInput`
without writing the caller output when an input value is nonfinite. It returns
`DenseReconstructionNonFiniteOutput` after an overflowing matrix product has
written the direct caller output. A Graph supplies private Node output storage,
so either failure withholds the previously published external output.
"""
@algorithm DenseVectorReconstructorF32 begin
    label = "dense-vector-reconstructor-f32"
    failure = DenseReconstructionFailure
    operation = DenseF32Operation()

    """
    Configuration for [`DenseVectorReconstructorF32`](@ref). `initial_reconstructor`
    is an optional row-major matrix whose rows are output coordinates and columns
    are the declared ordered input coordinates. `coefficient_storage` defaults
    to `"fp32"`. Set it to `"fp16"` for row-scaled Float16 coefficients with
    Float32 ports and accumulation. On the CPU, the FP32 plan can skip exactly zero
    output rows while preserving the declared coordinate order. Rebinding the matrix
    recomputes the active rows. The packed product can change FP32 rounding on the
    retained rows. Extreme finite inputs use the original matrix.
    """
    @configuration DenseVectorReconstructorF32Configuration begin
        input_count::Int => graph_rebuild
        output_count::Int => graph_rebuild
        initial_reconstructor::Union{Nothing,Vector{Float32}} => construction
        input_schema::String => graph_rebuild
        output_schema::String => graph_rebuild
        reconstructor_schema::String => graph_rebuild
        (coefficient_storage::String = "fp32") => graph_rebuild
    end

    ports(configuration) = (
        input(
            :ordered_input,
            Float32,
            (configuration.input_count,),
            configuration.input_schema;
            name="ordered-input",
        ),
        output(
            :output,
            Float32,
            (configuration.output_count,),
            configuration.output_schema;
            metadata_from=:ordered_input,
        ),
        parameter(
            :reconstructor,
            Float32,
            (configuration.output_count, configuration.input_count),
            configuration.reconstructor_schema;
            replace=_replace_vector_reconstructor,
        ),
    )

    prepare(configuration) = begin
        plan = DenseReconstructorPlan(
            Float32,
            configuration.output_count,
            configuration.input_count,
            configuration.initial_reconstructor,
        )
        plan = _configure_dense_reconstructor_storage(plan, configuration.coefficient_storage)
        # Parameter replacement keeps the workspace. Reserve space for any
        # eligible row count of this shape, including an initially dense fit.
        workspace = _prepared_dense_reconstructor_workspace(
            Float32[], zeros(Float32, _vector_packing_capacity(plan)),
        )
        if !isnothing(configuration.initial_reconstructor)
            plan = _prepare_vector_reconstructor(plan)
        end
        (plan=plan, workspace=workspace)
    end

    process!(plan, workspace) = _process_dense_vector_reconstruction!(output, workspace, plan, ordered_input)
end

capture_support(::Type{DenseVectorReconstructorF32}, device) = NoCapture()

function _process_finite_input!(output, prepared::PreparedAlgorithm{DenseVectorReconstructorF32},
        input, _metadata)
    return _process_dense_vector_reconstruction!(output, prepared.workspace, prepared.plan, input, Val(false))
end
