# Widen operands before multiplication. The visible vector still rounds to Float32.
struct _WideVectorProjection <: AbstractMatrix{Float32}
    coefficients::Matrix{Float32}
end

Base.size(matrix::_WideVectorProjection) = size(matrix.coefficients)
Base.dataids(matrix::_WideVectorProjection) = Base.dataids(matrix.coefficients)
Base.getindex(matrix::_WideVectorProjection, row::Int, column::Int) =
    matrix.coefficients[row, column]

@inline function _two_axis_projection(matrix, input, row)
    @inbounds begin
        x = Float64(matrix[row, 1]) * Float64(input[1])
        return Float32(fma(Float64(matrix[row, 2]), Float64(input[2]), x))
    end
end

# Match the GPU's fixed 32-lane reduction. Keeping the partial sums in tuples
# avoids adding mutable scratch to the matrix or allocating during processing.
@inline _pair_partials(x, ::Val{N}) where {N} = ntuple(i -> x[i] + x[i + N], Val(N))

@inline function _wide_projection(matrix, input, row)
    # A single row is contiguous. Linear indexing lets the compiler load
    # adjacent weights directly instead of gathering at a runtime stride.
    if size(matrix, 1) == 1
        return _wide_dot(matrix, input)
    end
    return _wide_dot(@view(matrix[row, :]), input)
end

function _wide_dot(weights, input)
    # Visit adjacent columns together, retaining the CUDA lane order.
    partial = ntuple(_ -> 0.0, Val(32))
    full = length(input) - length(input) % 32
    for base in 0:32:(full - 1)
        previous = partial
        partial = ntuple(Val(32)) do lane
            column = base + lane
            @inbounds fma(Float64(weights[column]), Float64(input[column]), previous[lane])
        end
    end
    if full < length(input)
        tail = partial
        partial = ntuple(Val(32)) do lane
            column = full + lane
            column > length(input) && return tail[lane]
            @inbounds fma(Float64(weights[column]), Float64(input[column]), tail[lane])
        end
    end
    sums16 = _pair_partials(partial, Val(16))
    sums8 = _pair_partials(sums16, Val(8))
    sums4 = _pair_partials(sums8, Val(4))
    sums2 = _pair_partials(sums4, Val(2))
    return Float32(sums2[1] + sums2[2])
end

# Matrix columns identify scientific coordinates independently of how the
# producer stores them. Never infer the X/Y convention from a 2-D shape.
function _projection_coordinates(input, calibration, output)
    for (signal, matrix, order) in (
            (PYRAMID_I4Q_SIGNAL_V1, PYRAMID_I4Q_RECONSTRUCTOR_V1, :axis_major),
            (SHACK_HARTMANN_SLOPES_V1, SHWFS_RECONSTRUCTOR_V1, :interleaved),
            (PYRAMID_RECONSTRUCTION_PIXELS_V1, PWFS_RECONSTRUCTOR_V1, :pupil_major))
        if input == signal || calibration == matrix
            input == signal && calibration == matrix ||
                throw(ArgumentError("measurement and reconstructor schemas disagree"))
            return order
        end
    end
    if calibration == SCC_RECONSTRUCTOR_V1
        input == SCC_SELECTED_PIXEL_RESIDUALS_V1 && output == CONTROLLER_RESIDUAL_ERROR_V1 ||
            throw(ArgumentError("SCC calibration requires selected residuals and controller error"))
        return :residuals
    end
    return :vector
end

_is_pupil_projection(::Any) = false
_is_pupil_projection(plan::DenseReconstructorPlan) = plan.coordinates === :pupil_major

function _projection_shape(order, columns)
    if order in (:axis_major, :interleaved)
        iseven(columns) || throw(ArgumentError("paired reconstruction needs two columns per location"))
        return (columns ÷ 2, 2)
    elseif order === :pupil_major
        iszero(rem(columns, PYRAMID_PUPIL_COUNT)) ||
            throw(ArgumentError("pupil reconstruction needs four equal pupil blocks"))
        return (PYRAMID_PUPIL_COUNT, columns ÷ PYRAMID_PUPIL_COUNT)
    end
    return (columns,)
end

function _projection_input_shape(config)
    order = _projection_coordinates(config.input_schema, config.reconstructor_schema, config.output_schema)
    return _projection_shape(order, config.input_count)
end

_with_coordinates(plan::DenseReconstructorPlan{T,M}, order) where {T,M} =
    DenseReconstructorPlan{T,M}(plan.matrix, plan.execution, plan.inspect_structure, order)

function _measurement_matrix(order, rows, columns, initial, storage)
    _projection_shape(order, columns)
    order === :axis_major && storage != "fp32" &&
        throw(ArgumentError("I4Q reconstruction requires fp32 coefficient storage"))
    plan = DenseReconstructorPlan(Float32, rows, columns, initial)
    if order === :pupil_major && storage == "fp32-row-major"
        plan = _prepare_row_major_pupil_reconstructor(plan)
    else
        plan = _configure_dense_reconstructor_storage(plan, storage)
        if order === :pupil_major
            plan = _prepare_pyramid_pupil_reconstructor(plan, nothing)
        end
    end
    return _with_coordinates(plan, order)
end

function _prepare_measurement_projection(order, rows, columns, initial, storage)
    plan = _measurement_matrix(order, rows, columns, initial, storage)
    # A replacement pupil calibration can activate any number of output rows.
    workspace = _prepared_dense_reconstructor_workspace(
        zeros(Float32, order === :residuals ? 0 : columns),
        zeros(Float32, order === :pupil_major ? rows : 0),
    )
    return (plan=plan, workspace=workspace)
end

function _prepare_linear_reconstruction(configuration)
    order = _projection_coordinates(configuration.input_schema,
        configuration.reconstructor_schema, configuration.output_schema)
    # SCC residuals already have vector order. Preserve compact selection
    # and diagonal storage when requested on the generic declaration.
    structured = configuration.coefficient_storage == "structured-fp32"
    if order !== :vector && !(order === :residuals && structured)
        return _prepare_measurement_projection(order, configuration.output_count,
            configuration.input_count, configuration.initial_reconstructor,
            configuration.coefficient_storage)
    end
    rows, columns = configuration.output_count, configuration.input_count
    initial = configuration.initial_reconstructor
    inspect_structure = structured
    if inspect_structure
        _validate_dense_reconstructor_dimensions(rows, columns, Float32)
        plan = _initial_structured_vector_plan(rows, columns, initial)
    else
        plan = _configure_dense_reconstructor_storage(
            DenseReconstructorPlan(Float32, rows, columns, initial), configuration.coefficient_storage)
    end
    if _requires_fp64_projection(configuration)
        plan = _wide_vector_plan(plan.matrix)
    end
    # Parameter replacement keeps the workspace. Reserve space for any
    # eligible row count of this shape, including an initially dense fit.
    workspace = _prepared_dense_reconstructor_workspace(
        Float32[], zeros(Float32, _vector_packing_capacity(plan)),
    )
    if !isnothing(configuration.initial_reconstructor)
        plan = _prepare_vector_reconstructor(plan)
    end
    (plan=_bindable_vector_plan(plan, inspect_structure), workspace=workspace)
end

function _process_dense_vector_reconstruction!(output::AbstractVector, workspace, plan,
        input::AbstractMatrix, ::Val=Val(true))
    if plan.coordinates === :axis_major
        return _process_pyramid_reconstruction!(output, workspace, plan, input)
    elseif plan.coordinates === :interleaved
        return _process_shack_hartmann_reconstruction!(output, workspace, plan, input)
    elseif plan.coordinates === :pupil_major
        return _process_pyramid_pupil_reconstruction!(output, workspace, plan, input)
    end
    throw(DimensionMismatch("vector reconstruction requires a vector input"))
end

function _requires_fp64_projection(configuration)
    configuration.coefficient_storage == "fp32" || return false
    ports = (configuration.input_schema, configuration.output_schema)
    return (configuration.input_count == 2 &&
            (configuration.reconstructor_schema == TIP_TILT_TO_ACTUATORS_V1 ||
             ports == (CENTER_OF_GRAVITY_OFFSET_V1, CONTROLLER_RESIDUAL_ERROR_V1))) ||
        ports == (NATIVE_PDM_CONSTRAINT_FEEDBACK_V1, CONTROLLER_CONSTRAINT_FEEDBACK_V1)
end

function LinearAlgebra.mul!(output::AbstractVector{Float32}, matrix::_WideVectorProjection,
        input::AbstractVector{Float32})
    Base.require_one_based_indexing(output, input)
    size(matrix) == (length(output), length(input)) ||
        throw(DimensionMismatch("incompatible projection dimensions"))
    project = length(input) == 2 ? _two_axis_projection : _wide_projection
    for row in eachindex(output)
        output[row] = project(matrix.coefficients, input, row)
    end
    return output
end

_wide_vector_plan(matrix) = _prepared_dense_reconstructor_plan(
    _WideVectorProjection(convert(Matrix{Float32}, matrix)),
)

function _replace_vector_reconstructor(
    ::DenseReconstructorPlan{Float32,_WideVectorProjection}, values,
)
    return _wide_vector_plan(_owned_dense_reconstructor(values).matrix)
end

# Avoid a second matrix and a scatter when only a small amount of coefficient
# data would be skipped. This CPU crossover is expressed in bytes per product.
function _vector_packing_capacity(plan::DenseReconstructorPlan{Float32,<:_VectorMatrix})
    rows, columns = size(plan.matrix)
    rows_to_omit = cld((64 * 1024) ÷ sizeof(Float32), columns)
    return max(0, rows - rows_to_omit)
end

_vector_packing_capacity(::DenseReconstructorPlan) = 0
_prepare_vector_reconstructor(plan::DenseReconstructorPlan) = plan

# The row-major product improves short results on the replay. Keep the
# column-major product for calibrations that retain most output rows.
_prefer_row_major_vector_rows(matrix, active) = length(active) <= size(matrix, 1) ÷ 2

function _prepare_vector_reconstructor(plan::DenseReconstructorPlan{Float32,Matrix{Float32}})
    active = _packable_reconstructor_rows(plan.matrix, _vector_packing_capacity(plan))
    isnothing(active) && return plan
    return _prepare_packed_reconstructor(plan, active;
        row_major=_prefer_row_major_vector_rows(plan.matrix, active))
end

_vector_storage(plan) = nothing
function _vector_storage(plan::_BindableVectorPlan)
    plan.coordinates === :vector && !plan.inspect_structure &&
        plan.matrix isa Matrix{Float32} || return nothing
    return plan.matrix
end

function _reuse_vector_plan(plan::_BindableVectorPlan, matrix)
    dense = _prepared_dense_reconstructor_plan(matrix)
    return _bindable_vector_plan(_prepare_vector_reconstructor(dense), plan.inspect_structure)
end

function _replace_vector_reconstructor(plan::_BindableVectorPlan, values)
    replacement = plan.inspect_structure ? _structured_vector_plan(values) : DenseReconstructorPlan(values)
    return _bindable_vector_plan(_prepare_vector_reconstructor(replacement), plan.inspect_structure)
end

function _replace_vector_reconstructor(plan, values)
    order = plan.coordinates
    if order !== :vector
        replacement = order === :pupil_major ? _replace_pyramid_pupil_reconstructor(plan, values) :
                      _replace_dense_reconstructor_storage(plan, values)
        return _with_coordinates(replacement, order)
    end
    return _prepare_vector_reconstructor(_replace_dense_reconstructor_storage(plan, values))
end

# Indexed destinations can refer to the same element more than once. Keep the
# ordinary matrix product for wrappers outside the strided CPU vector interface.
function _multiply_vector_rows!(output, matrix, input, scratch, execution, check_input)
    return _multiply_checked_reconstructor!(output, matrix, input, check_input)
end

function _multiply_vector_rows!(output::StridedVector{Float32}, matrix, input::StridedVector{Float32},
        scratch, execution::_PackedReconstructorRows{Float32}, check_input)
    # Every value within the finite magnitude bound is also finite. An
    # exceptional input goes through the original checked or trusted product.
    limit = execution.safe_input_limit
    safe = true
    @simd for value in input
        safe &= abs(value) <= limit
    end
    if _use_packed_rows(safe)
        active = execution.active_rows
        coefficients = execution.coefficients
        if _prefer_row_major_vector_rows(matrix, active)
            return _multiply_packed_rows!(output, active, transpose(coefficients), input, scratch)
        end
        return _multiply_packed_rows!(output, active, coefficients, input, scratch)
    end
    return _multiply_checked_reconstructor!(output, matrix, input, check_input)
end

function _process_dense_vector_reconstruction!(
    output::AbstractVector{T},
    workspace::DenseReconstructorWorkspace{T},
    plan::DenseReconstructorPlan{T},
    input::AbstractVector{T},
    check_input::Val=Val(true),
) where {T<:AbstractFloat}
    plan.coordinates in (:vector, :residuals) || throw(DimensionMismatch("expected a measurement matrix"))
    execution = plan.execution
    if isnothing(execution)
        return _process_vector_matrix!(output, workspace, plan.matrix, nothing, input, check_input)
    end
    # Only ordinary dense matrices have a second packed CPU representation.
    return _process_vector_matrix!(output, workspace, plan.matrix::Matrix{T}, execution, input, check_input)
end

function _process_vector_matrix!(output, workspace, matrix::AbstractMatrix, execution, input, check_input)
    Base.require_one_based_indexing(output, input)
    length(output) == size(matrix, 1) || throw(
        DimensionMismatch("dense reconstruction output has an incompatible extent"),
    )
    length(input) == size(matrix, 2) || throw(
        DimensionMismatch("dense reconstruction input has an incompatible extent"),
    )
    Base.mightalias(output, input) && throw(
        ArgumentError("dense reconstruction input and output storage must not alias"),
    )
    _aliases_reconstructor(output, matrix) && throw(
        ArgumentError("dense reconstruction output must not alias the prepared matrix"),
    )
    scratch = workspace.packed_output
    _validate_packed_storage(output, input, scratch, matrix, execution)
    return _multiply_vector_rows!(output, matrix, input, scratch, execution, check_input)
end

"""
Project a Float32 measurement into the output coordinates of a calibration.
The input and matrix schemas determine the column order at preparation. Other
vectors already follow the matrix columns. No scale, sign or unit conversion
is applied. It defaults to `NoCapture()`; a loaded CUDA or AMDGPU extension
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
    `input_count` counts matrix columns. The input and calibration schemas select
    I4Q (all X then all Y), Shack–Hartmann (successive X/Y pairs), four pupil
    blocks, SCC residuals or an ordered vector. Mismatched standard coordinates
    reject during preparation. No sensor preprocessing is performed here.
    `initial_reconstructor`
    accepts a flat row-major calibration, a Julia matrix with output coordinates
    in its rows, or a square `UniformScaling`. Typed diagonal and selection
    calibrations retain compact storage. For vector inputs, including selected
    SCC residuals, set `coefficient_storage="structured-fp32"`
    to recognize exact diagonal, uniform scale, and one-input-per-row selections
    in ordinary FP32 calibration arrays at preparation and replacement. Compact
    operators use scalar multiplication or copying, including their signed-zero
    behavior. With default FP32 storage, a two-column `TIP_TILT_TO_ACTUATORS_V1`
    calibration projects both axes in Float64 and rounds once to Float32 before
    any downstream subtraction. The same rule applies to two-coordinate
    `CENTER_OF_GRAVITY_OFFSET_V1` to `CONTROLLER_RESIDUAL_ERROR_V1` projections.
    `NATIVE_PDM_CONSTRAINT_FEEDBACK_V1` to `CONTROLLER_CONSTRAINT_FEEDBACK_V1`
    projections also accumulate in Float64. For widths other than two, each of
    32 partial sums visits every 32nd column. Add pairs at offsets 16, 8, 4,
    2 and 1, then round to Float32 and check the result. Intermediate products
    can exceed the Float32 range and still cancel to a finite output.
    `coefficient_storage` defaults
    to `"fp32"`. I4Q requires this format. For other inputs, set it to
    `"fp16"` for row-scaled Float16 coefficients with
    Float32 ports and accumulation. On the CPU, the FP32 plan can skip exactly zero
    output rows while preserving the declared coordinate order. Rebinding the matrix
    recomputes the active rows. The packed product can change FP32 rounding on the
    retained rows. Extreme finite inputs use the original matrix. For pupil
    coordinates, "fp32-row-major" opts into row-major CPU SIMD. This can retain
    a second FP32 matrix when a bound on rounding between reduction orders
    permits it. SIMD requires a plain Float32 output vector, a bound of 1e-7
    per coordinate, round-to-nearest arithmetic and gradual underflow.
    """
    @configuration DenseVectorReconstructorF32Configuration begin
        input_count::Int => graph_rebuild
        output_count::Int => graph_rebuild
        initial_reconstructor::Union{Nothing,AbstractVector,AbstractMatrix{Float32},UniformScaling} => construction
        input_schema::String => graph_rebuild
        output_schema::String => graph_rebuild
        reconstructor_schema::String => graph_rebuild
        (coefficient_storage::String = "fp32") => graph_rebuild
    end

    ports(configuration) = (
        input(
            :ordered_input,
            Float32,
            _projection_input_shape(configuration),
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
            reuse=(storage=_vector_storage, prepare=_reuse_vector_plan),
        ),
    )

    prepare(configuration) = _prepare_linear_reconstruction(configuration)

    process!(plan, workspace) = _process_dense_vector_reconstruction!(output, workspace, plan, ordered_input)
end

capture_support(::Type{DenseVectorReconstructorF32}, device) = NoCapture()

function _process_finite_input!(output, prepared::PreparedAlgorithm{DenseVectorReconstructorF32},
        input, _metadata)
    return _process_dense_vector_reconstruction!(output, prepared.workspace, prepared.plan, input, Val(false))
end
