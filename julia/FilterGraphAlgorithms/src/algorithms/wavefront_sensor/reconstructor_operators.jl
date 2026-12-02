# Give a uniform scale the dimensions declared by the graph. A selection
# stores one input column per output row, including repeated selections.
struct _UniformReconstructor{T} <: AbstractMatrix{T}
    scale::T
    count::Int
end

struct _SelectionReconstructor{T} <: AbstractMatrix{T}
    columns::Vector{Int}
    input_count::Int
end

Base.size(A::_UniformReconstructor) = (A.count, A.count)
Base.size(A::_SelectionReconstructor) = (length(A.columns), A.input_count)
Base.dataids(::_UniformReconstructor) = ()
Base.dataids(A::_SelectionReconstructor) = Base.dataids(A.columns)

@inline function Base.getindex(A::_UniformReconstructor{T}, i::Int, j::Int) where {T}
    @boundscheck checkbounds(A, i, j)
    return i == j ? A.scale : zero(T)
end

@inline function Base.getindex(A::_SelectionReconstructor{T}, i::Int, j::Int) where {T}
    @boundscheck checkbounds(A, i, j)
    return @inbounds A.columns[i] == j ? one(T) : zero(T)
end

function LinearAlgebra.mul!(y::AbstractVector{T}, A::_UniformReconstructor{T},
        x::AbstractVector{T}) where {T}
    Base.require_one_based_indexing(x, y)
    length(x) == length(y) == A.count || throw(DimensionMismatch("uniform scale dimensions"))
    if isone(A.scale)
        copyto!(y, x)
    else
        y .= A.scale .* x
    end
    return y
end

function LinearAlgebra.mul!(y::AbstractVector{T}, A::_SelectionReconstructor{T},
        x::AbstractVector{T}) where {T}
    Base.require_one_based_indexing(x, y)
    size(A) == (length(y), length(x)) || throw(DimensionMismatch("selection dimensions"))
    for i in eachindex(A.columns)
        y[i] = x[A.columns[i]]
    end
    return y
end

function DenseReconstructorPlan(A::Diagonal{T}) where {T<:Union{Float32,Float64}}
    Base.require_one_based_indexing(A)
    isempty(A.diag) && throw(ArgumentError("reconstructor matrix must be nonempty"))
    all(isfinite, A.diag) || throw(ArgumentError("reconstructor coefficients must be finite"))
    return _prepared_dense_reconstructor_plan(Diagonal(Vector{T}(A.diag)))
end

function DenseReconstructorPlan(::Type{T}, rows::Int, columns::Int, scale::UniformScaling) where {T<:Union{Float32,Float64}}
    _validate_dense_reconstructor_dimensions(rows, columns, T)
    rows == columns || throw(DimensionMismatch("uniform scaling requires a square reconstructor"))
    gain = T(scale.λ)
    isfinite(gain) || throw(ArgumentError("reconstructor scale must be finite"))
    return _prepared_dense_reconstructor_plan(_UniformReconstructor(gain, rows))
end

function DenseReconstructorPlan(::Type{T}, rows::Int, columns::Int, A::AbstractMatrix{T}) where {T<:Union{Float32,Float64}}
    _validate_dense_reconstructor_dimensions(rows, columns, T)
    size(A) == (rows, columns) || throw(DimensionMismatch("initial reconstructor dimensions"))
    return DenseReconstructorPlan(A)
end

_column_entries(A::AbstractMatrix, j) = pairs(@view A[:, j])
_column_entries(A::SparseMatrixCSC, j) =
    ((rowvals(A)[k], nonzeros(A)[k]) for k in nzrange(A, j))

# Inspect exact stored values once. Only positive structural zero may disappear.
# Sparse calibration products need a visit only to the explicitly stored entries.
function _exact_reconstructor(A::AbstractMatrix{T}) where {T}
    rows, columns = size(A)
    diagonal = rows == columns
    selection = true
    gains = diagonal ? zeros(T, rows) : T[]
    selected = zeros(Int, rows)
    for column in 1:columns, (row, value) in _column_entries(A, column)
        value === zero(T) && continue
        if diagonal && row == column
            gains[row] = value
        else
            diagonal = false
        end
        if selection && isone(value) && iszero(selected[row])
            selected[row] = column
        else
            selection = false
        end
        diagonal || selection || return nothing
    end
    if diagonal
        return all(isequal(first(gains)), gains) ?
            _UniformReconstructor(first(gains), rows) : Diagonal(gains)
    end
    return selection && all(!iszero, selected) ? _SelectionReconstructor{T}(selected, columns) : nothing
end

function DenseReconstructorPlan(A::SparseMatrixCSC{T}) where {T<:Union{Float32,Float64}}
    isempty(A) && throw(ArgumentError("reconstructor matrix must be nonempty"))
    all(isfinite, nonzeros(A)) || throw(ArgumentError("reconstructor coefficients must be finite"))
    compact = _exact_reconstructor(A)
    isnothing(compact) && return _owned_dense_reconstructor(A)
    return _prepared_dense_reconstructor_plan(compact)
end

# Inspect ordinary host calibrations before taking an owned copy. A flat wire
# calibration is viewed in row-major order and a missing square fit is 0I.
function _structured_vector_plan(A::Union{StridedMatrix{Float32},Transpose{Float32,Matrix{Float32}}})
    Base.require_one_based_indexing(A)
    isempty(A) && throw(ArgumentError("reconstructor matrix must be nonempty"))
    compact = _exact_reconstructor(A)
    isnothing(compact) && return _owned_dense_reconstructor(A)
    all(isfinite, A) || throw(ArgumentError("reconstructor coefficients must be finite"))
    return _prepared_dense_reconstructor_plan(compact)
end

_structured_vector_plan(A::Union{Diagonal{Float32},SparseMatrixCSC{Float32}}) = DenseReconstructorPlan(A)
function _structured_vector_plan(A::AbstractMatrix{Float32})
    Base.require_one_based_indexing(A)
    return _structured_vector_plan(Matrix(A))
end

function _initial_structured_vector_plan(rows, columns, A::AbstractMatrix{Float32})
    size(A) == (rows, columns) || throw(DimensionMismatch("initial reconstructor dimensions"))
    return _structured_vector_plan(A)
end

_initial_structured_vector_plan(rows, columns, scale::UniformScaling) =
    DenseReconstructorPlan(Float32, rows, columns, scale)
function _initial_structured_vector_plan(rows, columns, ::Nothing)
    return rows == columns ? _prepared_dense_reconstructor_plan(_UniformReconstructor(0f0, rows)) :
        _prepared_dense_reconstructor_plan(zeros(Float32, rows, columns))
end

function _initial_structured_vector_plan(rows, columns, values::AbstractVector)
    Base.require_one_based_indexing(values)
    length(values) == rows * columns || throw(DimensionMismatch("initial reconstructor dimensions"))
    A = transpose(reshape(convert(Vector{Float32}, values), columns, rows))
    return _structured_vector_plan(A)
end

# Graph parameter replacement must preserve its concrete plan type. The matrix
# field may change representation without changing the declared FP32 port.
const _VectorMatrix = Union{Matrix{Float32},Diagonal{Float32,Vector{Float32}},
    _UniformReconstructor{Float32},_SelectionReconstructor{Float32}}
const _BindableVectorPlan = DenseReconstructorPlan{Float32,_VectorMatrix}
_bindable_vector_plan(plan::DenseReconstructorPlan{Float32,<:_VectorMatrix}, inspect_structure) =
    _BindableVectorPlan(plan.matrix, plan.execution, inspect_structure)
_bindable_vector_plan(plan, inspect_structure) = plan
