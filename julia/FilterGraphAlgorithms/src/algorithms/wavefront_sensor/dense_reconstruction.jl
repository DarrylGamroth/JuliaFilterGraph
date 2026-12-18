# Optional CPU representations. The original matrix remains authoritative
# for device preparation and exceptional finite inputs.
struct _PackedReconstructorRows{T}
    active_rows::Vector{Int}
    coefficients::Matrix{T}
    safe_input_limit::T
end

struct _RowMajorPupilReconstruction
    coefficients::Matrix{Float32}
    safe_input_limit::Float32
end

"""
    DenseReconstructorPlan(matrix)

Prepare a finite, nonempty dense reconstruction matrix. Rows are reconstructed
coordinates and columns follow the semantic ordering declared by the input
port. Preparation takes an owned copy. Diagonal matrices, sized uniform scales,
and sparse matrices selecting one input per output retain compact storage.
Other matrices use Julia column-major storage.
"""
struct DenseReconstructorPlan{
    T<:AbstractFloat,
    M<:AbstractMatrix{T},
} <: AbstractAlgorithmPlan
    matrix::M
    # Keep the Plan type stable across dense/packed parameter replacement.
    execution::Union{Nothing,_PackedReconstructorRows{T},_RowMajorPupilReconstruction}

    # Choose the representation of subsequent row-major calibration bindings.
    inspect_structure::Bool
    coordinates::Symbol

    DenseReconstructorPlan{T,M}(
        matrix::M,
        execution::Union{Nothing,_PackedReconstructorRows{T},_RowMajorPupilReconstruction}=nothing,
        inspect_structure::Bool=false,
        coordinates::Symbol=:vector,
    ) where {
        T<:AbstractFloat,
        M<:AbstractMatrix{T},
    } = new{T,M}(matrix, execution, inspect_structure, coordinates)
end

# Inspect stored bits so subnormal coefficients remain active even in flush-to-zero mode.
# Omitting a row containing negative zero could change the sign of its output.
function _packable_reconstructor_rows(matrix, maximum_active)
    maximum_active > 0 || return nothing
    active = Int[]
    for row in axes(matrix, 1)
        nonzero = false
        negative_zero = false
        for column in axes(matrix, 2)
            bits = reinterpret(UInt32, matrix[row, column])
            if !iszero(bits & 0x7fffffff)
                nonzero = true
                break
            end
            negative_zero |= bits == 0x80000000
        end
        if nonzero
            push!(active, row)
            length(active) <= maximum_active || return nothing
        elseif negative_zero
            return nothing
        end
    end
    return isempty(active) ? nothing : active
end

function _reconstructor_row_bound(matrix::Matrix{Float32}, rows)
    bound = 0.0
    for row in rows
        total = 0.0
        for column in axes(matrix, 2)
            total += abs(Float64(matrix[row, column]))
        end
        bound = max(bound, total)
    end
    return bound
end

function _prepare_packed_reconstructor(
    plan::DenseReconstructorPlan{Float32,Matrix{Float32}}, active; row_major::Bool=false,
)
    isnothing(active) && return plan
    matrix = plan.matrix
    columns = size(matrix, 2)
    # Packing can select another vendor GEMV kernel/reduction order. Restrict
    # it to inputs for which products and every partial absolute sum fit with
    # eightfold headroom. Extreme finite inputs use the original matrix and
    # original leading dimension, retaining its overflow/failure observations.
    rounding = columns * Float64(eps(Float32))
    rounding < 0.25 || return plan
    row_bound = _reconstructor_row_bound(matrix, active)
    limit = Float32((Float64(floatmax(Float32)) / 8 / max(1.0, row_bound)) * (1 - rounding))
    coefficients = row_major ? permutedims(@view matrix[active, :]) : matrix[active, :]
    execution = _PackedReconstructorRows(active, coefficients, limit)
    return DenseReconstructorPlan{Float32,Matrix{Float32}}(matrix, execution)
end

function _prepared_dense_reconstructor_plan(matrix::M) where {
    T<:AbstractFloat,
    M<:AbstractMatrix{T},
}
    return DenseReconstructorPlan{T,M}(matrix)
end

DenseReconstructorPlan(matrix::AbstractMatrix) = _owned_dense_reconstructor(matrix)

function _owned_dense_reconstructor(
    matrix::AbstractMatrix{T},
) where {T<:AbstractFloat}
    Base.require_one_based_indexing(matrix)
    isempty(matrix) &&
        throw(ArgumentError("reconstructor matrix must be nonempty"))
    all(isfinite, matrix) ||
        throw(ArgumentError("reconstructor coefficients must be finite"))
    return _prepared_dense_reconstructor_plan(Matrix(matrix))
end

function DenseReconstructorPlan(
    ::Type{T},
    rows::Int,
    columns::Int,
    row_major_values::Union{Nothing,AbstractVector},
) where {T<:AbstractFloat}
    _validate_dense_reconstructor_dimensions(rows, columns, T)
    matrix = zeros(T, rows, columns)
    if !isnothing(row_major_values)
        Base.require_one_based_indexing(row_major_values)
        length(row_major_values) == Base.Checked.checked_mul(rows, columns) ||
            throw(
                DimensionMismatch(
                    "initial reconstructor extent does not match its dimensions",
                ),
            )
        for row in 1:rows, column in 1:columns
            matrix[row, column] =
                row_major_values[(row - 1) * columns + column]
        end
    end
    return DenseReconstructorPlan(matrix)
end

# Decode bits rather than converting a Float32 subnormal under a caller's DAZ
# mode. Packing is deterministic even if arithmetic modes change before use.
function _float32_coefficient_as_float64(value::Float32)
    bits = reinterpret(UInt32, value)
    exponent = Int((bits >> 23) & 0xff)
    significand = bits & 0x007fffff
    exponent == 0 || (significand |= 0x00800000)
    result = ldexp(Float64(significand), exponent == 0 ? -149 : exponent - 150)
    return iszero(bits & 0x80000000) ? result : -result
end
# The parameter port remains Float32. This matrix owns the packed coefficients
# and presents their decoded values to the ordinary incremental CPU path.
struct _ScaledFloat16Reconstructor <: AbstractMatrix{Float32}
    coefficients::Matrix{Float16}
    scales::Vector{Float32}
end

Base.size(matrix::_ScaledFloat16Reconstructor) = size(matrix.coefficients)
Base.dataids(matrix::_ScaledFloat16Reconstructor) =
    (Base.dataids(matrix.coefficients)..., Base.dataids(matrix.scales)...)

@inline function Base.getindex(matrix::_ScaledFloat16Reconstructor, row::Int, column::Int)
    @boundscheck checkbounds(matrix, row, column)
    @inbounds return Float32(matrix.coefficients[row, column]) * matrix.scales[row]
end

function _scaled_fp16_reconstructor_plan(matrix::AbstractMatrix{Float32})
    Base.require_one_based_indexing(matrix)
    isempty(matrix) && throw(ArgumentError("reconstructor matrix must be nonempty"))
    all(isfinite, matrix) || throw(ArgumentError("reconstructor coefficients must be finite"))
    coefficients = Matrix{Float16}(undef, size(matrix))
    scales = Vector{Float32}(undef, size(matrix, 1))
    for row in axes(matrix, 1)
        peak = maximum(abs ∘ _float32_coefficient_as_float64, view(matrix, row, :))
        shift = iszero(peak) ? 0 : exponent(peak)
        scales[row] = Float32(ldexp(1.0, shift), RoundNearest)
        for column in axes(matrix, 2)
            coefficient = Float16(ldexp(_float32_coefficient_as_float64(matrix[row, column]), -shift), RoundNearest)
            abs(ldexp(Float64(coefficient), shift)) <= Float64(floatmax(Float32)) ||
                throw(ArgumentError("scaled FP16 reconstructor coefficient exceeds Float32 range"))
            coefficients[row, column] = coefficient
        end
    end
    return _prepared_dense_reconstructor_plan(_ScaledFloat16Reconstructor(coefficients, scales))
end

# Stream each packed column contiguously, widening coefficients for Float32 FMA.
function LinearAlgebra.mul!(output::AbstractVector{Float32}, matrix::_ScaledFloat16Reconstructor,
        input::AbstractVector{Float32})
    Base.require_one_based_indexing(output, input)
    length(output) == size(matrix, 1) && length(input) == size(matrix, 2) ||
        throw(DimensionMismatch("scaled reconstructor dimensions"))
    fill!(output, 0f0)
    for column in axes(matrix, 2)
        @inbounds measurement = input[column]
        @inbounds @simd for row in axes(matrix, 1)
            coefficient = Float32(matrix.coefficients[row, column]) * matrix.scales[row]
            output[row] = fma(coefficient, measurement, output[row])
        end
    end
    return output
end

_replace_dense_reconstructor_storage(plan, values) = _owned_dense_reconstructor(values)
_replace_dense_reconstructor_storage(
    ::DenseReconstructorPlan{Float32,_ScaledFloat16Reconstructor}, values,
) = _scaled_fp16_reconstructor_plan(values)

function _configure_dense_reconstructor_storage(plan, storage)
    storage == "fp32" && return plan
    storage == "fp16" && return _scaled_fp16_reconstructor_plan(plan.matrix)
    throw(ArgumentError("unsupported reconstructor coefficient storage $(repr(storage))"))
end

"""
Fixed input-ordering and packed-output scratch for one dense reconstruction
Algorithm instance. Matrix inputs use the ordered buffer to follow the FGN
port order. An already ordered vector needs only the packed-output buffer.
Reconstruction has no committed mathematical state.
"""
struct DenseReconstructorWorkspace{
    T<:AbstractFloat,
    V<:AbstractVector{T},
}
    ordered_input::V
    packed_output::V
end

function _prepared_dense_reconstructor_workspace(values::V, packed_output::V=similar(values, 0)) where {
    T<:AbstractFloat,
    V<:AbstractVector{T},
}
    return DenseReconstructorWorkspace{T,V}(values, packed_output)
end

function DenseReconstructorWorkspace(
    plan::DenseReconstructorPlan{T},
) where {T}
    return _prepared_dense_reconstructor_workspace(
        zeros(T, size(plan.matrix, 2)),
        zeros(T, isnothing(plan.execution) ? 0 : size(plan.matrix, 1)),
    )
end

commit!(workspace::DenseReconstructorWorkspace) = workspace
discard!(workspace::DenseReconstructorWorkspace) = workspace

function reset!(workspace::DenseReconstructorWorkspace)
    fill!(workspace.ordered_input, zero(eltype(workspace.ordered_input)))
    fill!(workspace.packed_output, zero(eltype(workspace.packed_output)))
    return workspace
end

"""Expected numerical rejection from a dense wavefront reconstruction."""
@enum DenseReconstructionFailure::UInt8 begin
    DenseReconstructionNonFiniteInput = 1
    DenseReconstructionNonFiniteOutput = 2
end

@doc "A dense reconstruction input contains a non-finite value." DenseReconstructionNonFiniteInput
@doc "Dense matrix reconstruction produced a non-finite output coordinate." DenseReconstructionNonFiniteOutput

function _validate_dense_reconstructor_dimensions(
    rows::Int,
    columns::Int,
    ::Type{T},
) where {T}
    rows > 0 || throw(ArgumentError("reconstructed extent must be positive"))
    columns > 0 || throw(ArgumentError("reconstructor input extent must be positive"))
    element_count = Base.Checked.checked_mul(rows, columns)
    byte_count = Base.Checked.checked_mul(element_count, Base.elsize(Vector{T}))
    UInt64(byte_count) <= UInt64(typemax(UInt32)) || throw(
        ArgumentError("reconstructor byte extent must fit UInt32"),
    )
    return nothing
end

_aliases_reconstructor(output, matrix) = Base.mightalias(output, matrix)
_aliases_reconstructor(output, matrix::Diagonal) = Base.mightalias(output, matrix.diag)

function _validate_dense_reconstruction_storage(
    reconstructed::AbstractVector{T},
    workspace::DenseReconstructorWorkspace{T},
    plan::DenseReconstructorPlan{T},
    input::AbstractMatrix{T},
) where {T}
    matrix = plan.matrix
    length(reconstructed) == size(matrix, 1) || throw(
        DimensionMismatch("reconstructed output has an incompatible extent"),
    )
    length(workspace.ordered_input) == size(matrix, 2) || throw(
        DimensionMismatch("reconstruction Workspace has an incompatible extent"),
    )
    Base.mightalias(reconstructed, input) && throw(
        ArgumentError("reconstructed output must not alias reconstruction input"),
    )
    _aliases_reconstructor(reconstructed, matrix) && throw(
        ArgumentError("reconstructed output must not alias the prepared matrix"),
    )
    Base.mightalias(reconstructed, workspace.ordered_input) && throw(
        ArgumentError("reconstructed output must not alias Workspace scratch"),
    )
    Base.mightalias(input, workspace.ordered_input) && throw(
        ArgumentError("reconstruction input must not alias Workspace scratch"),
    )
    return nothing
end

# Share the checked boundary, but let the sensor choose the matrix column order.
function _reconstruct_pairs!(
    pack!::F, reconstructed::AbstractVector{T}, workspace::DenseReconstructorWorkspace{T},
    plan::DenseReconstructorPlan{T}, pairs::AbstractMatrix{T},
) where {F,T}
    _validate_dense_reconstruction_storage(reconstructed, workspace, plan, pairs)
    columns = size(plan.matrix, 2)
    iseven(columns) && size(pairs) == (columns ÷ 2, 2) ||
        throw(DimensionMismatch("reconstruction requires one X/Y pair per two matrix columns"))
    ordered = pack!(workspace.ordered_input, pairs)
    isnothing(ordered) && return DenseReconstructionNonFiniteInput
    return _multiply_dense_reconstructor!(reconstructed, plan, ordered, Val(false))
end

function _validate_packed_storage(output, input, scratch, matrix, execution::_PackedReconstructorRows)
    Base.require_one_based_indexing(output, scratch)
    length(scratch) >= length(execution.active_rows) ||
        throw(DimensionMismatch("packed reconstruction scratch has an incompatible extent"))
    (Base.mightalias(output, scratch) || Base.mightalias(input, scratch) ||
     Base.mightalias(output, execution.coefficients) || Base.mightalias(output, execution.active_rows) ||
     Base.mightalias(scratch, matrix) || Base.mightalias(scratch, execution.coefficients) ||
     Base.mightalias(scratch, execution.active_rows)) &&
        throw(ArgumentError("reconstruction buffers overlap packed coefficients, row indices or scratch"))
    return nothing
end

_validate_packed_storage(output, input, scratch, matrix, ::Nothing) = nothing

# The caller can change FP modes after preparation. The packed layout and
# expansion of omitted rows as +0 are qualified under round-to-nearest with
# gradual underflow. Other modes retain the original GEMV and its signed zeros.
_use_packed_rows(safe) = safe && !get_zero_subnormals() && rounding(Float32) === RoundNearest

function _multiply_packed_rows!(reconstructed, rows, coefficients, input, scratch)
    # The view borrows fixed Workspace storage; all original input columns and
    # stored active-row coefficients participate in the vendor GEMV unchanged.
    mul!(@view(scratch[1:length(rows)]), coefficients, input)
    fill!(reconstructed, zero(eltype(reconstructed)))
    for row in eachindex(rows)
        reconstructed[rows[row]] = scratch[row]
    end
    for value in reconstructed
        isfinite(value) || return DenseReconstructionNonFiniteOutput
    end
    return nothing
end

function _multiply_dense_reconstructor!(
    reconstructed::AbstractVector{T},
    workspace::DenseReconstructorWorkspace{T},
    plan::DenseReconstructorPlan{T},
) where {T}
    mul!(reconstructed, plan.matrix, workspace.ordered_input)
    for value in reconstructed
        isfinite(value) || return DenseReconstructionNonFiniteOutput
    end
    return nothing
end

# Only the Boolean validity check is reduced across SIMD lanes. General array
# wrappers keep their short-circuit traversal.
_reconstructor_all_finite(values::AbstractVector) = all(isfinite, values)
_reconstructor_all_finite(values::StridedVector) = mapreduce(isfinite, &, values; init=true)

"""Apply a prepared dense reconstruction matrix to an ordered vector."""
function _multiply_dense_reconstructor!(
    reconstructed::AbstractVector{T},
    plan::DenseReconstructorPlan{T},
    input::AbstractVector{T},
    ::Val{CheckInput}=Val(true),
) where {T,CheckInput}
    return _multiply_checked_reconstructor!(reconstructed, plan.matrix, input, Val(CheckInput))
end

function _multiply_checked_reconstructor!(reconstructed, matrix, input, ::Val{CheckInput}) where {CheckInput}
    if CheckInput && !_reconstructor_all_finite(input)
        return DenseReconstructionNonFiniteInput
    end
    mul!(reconstructed, matrix, input)
    _reconstructor_all_finite(reconstructed) || return DenseReconstructionNonFiniteOutput
    return nothing
end
