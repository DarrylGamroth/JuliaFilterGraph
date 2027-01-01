"""
    LocalFilterBankPlan(input_count, widths, ranks, indices, coefficients)

Apply a sequence of small dense filters to gathers of one measurement vector.
Each block consumes the next `widths[b]` zero-based indices and produces the
next `ranks[b]` outputs. Overlap and repeated indices are allowed. Coefficients
are concatenated column-major (rank × width), in output-unit/input-unit.
Each row starts at zero and accumulates one fused multiply-add per gather
in the stated order. The plan owns the calibration.
"""
struct LocalFilterBankPlan{T<:AbstractFloat} <: AbstractAlgorithmPlan
    input_count::Int
    widths::Vector{Int}
    ranks::Vector{Int}
    indices::Vector{Int}
    coefficients::Vector{T}
    output_count::Int

    function LocalFilterBankPlan(input_count::Integer, widths::AbstractVector{<:Integer},
        ranks::AbstractVector{<:Integer}, indices::AbstractVector{<:Integer},
        coefficients::AbstractVector{T}) where {T<:AbstractFloat}
        Base.require_one_based_indexing(widths, ranks, indices, coefficients)
        outputs, terms = _local_dimensions(input_count, widths, ranks, indices)
        length(coefficients) == terms || throw(DimensionMismatch("filter coefficient count"))
        all(isfinite, coefficients) || throw(ArgumentError("nonfinite filter coefficient"))
        return new{T}(input_count, Vector{Int}(widths), Vector{Int}(ranks),
            Vector{Int}(indices), Vector{T}(coefficients), outputs)
    end
end

function _local_dimensions(count, widths, ranks, indices)
    count > 0 && !isempty(widths) && length(widths) == length(ranks) ||
        throw(ArgumentError("invalid filter bank extent"))
    gathered = outputs = terms = 0
    for k in eachindex(widths, ranks)
        width, rank = Int(widths[k]), Int(ranks[k])
        width > 0 && rank > 0 || throw(ArgumentError("empty filter block"))
        gathered = Base.checked_add(gathered, width)
        outputs = Base.checked_add(outputs, rank)
        terms = Base.checked_add(terms, Base.checked_mul(width, rank))
    end
    gathered == length(indices) || throw(DimensionMismatch("filter gather count"))
    all(i -> 0 <= i < count, indices) || throw(ArgumentError("invalid filter index"))
    return outputs, terms
end

"""Staged output for one owner. A failed block never publishes an output prefix."""
struct LocalFilterBankWorkspace{T<:AbstractFloat}
    candidate::Vector{T}
end
LocalFilterBankWorkspace(plan::LocalFilterBankPlan{T}) where {T} =
    LocalFilterBankWorkspace(zeros(T, plan.output_count))
commit!(w::LocalFilterBankWorkspace) = w
discard!(w::LocalFilterBankWorkspace) = w
reset!(w::LocalFilterBankWorkspace) = w

"""Reason a bank rejected a sample before publication."""
@enum LocalFilterBankFailure::UInt8 begin
    LocalFilterNonFiniteInput = 1
    LocalFilterNonFiniteOutput = 2
end

# Parallelize independent output rows. Each lane sees the original gather
# order, so this is the same reduction on narrow and wide SIMD targets.
@inline function _local_lanes!(y, plan::LocalFilterBankPlan{Float32}, x,
    block, term, index, width, ::Val{N}) where {N}
    # Check the full contiguous slices once per block. The indirect input
    # access still needs its own check, including for externally mutated plans.
    0 <= term <= length(plan.coefficients) && 0 < width <= (length(plan.coefficients)-term) ÷ N &&
        0 <= index <= length(plan.indices)-width || throw(DimensionMismatch("filter block"))
    sums = zero(Vec{N,Float32})
    for k in 1:width
        source = @inbounds plan.indices[index+k]
        value = x[source+1]
        base = term + N*(k-1)
        column = @inbounds vload(Vec{N,Float32}, plan.coefficients, base+1)
        sums = fma(column, value, sums)
    end
    for j in 1:N
        y[block+j] = sums[j]
    end
end

@doc "An input coordinate is nonfinite, including an ungathered coordinate." LocalFilterNonFiniteInput
@doc "An accumulated filter response is nonfinite." LocalFilterNonFiniteOutput

function process!(out::AbstractVector{T}, work::LocalFilterBankWorkspace{T},
    plan::LocalFilterBankPlan{T}, x::AbstractVector{T}) where {T}
    Base.require_one_based_indexing(out, x)
    y = work.candidate
    length(out) == length(y) == plan.output_count && length(x) == plan.input_count ||
        throw(DimensionMismatch("filter bank storage"))
    (Base.mightalias(out, x) || Base.mightalias(out, y) || Base.mightalias(x, y) ||
        Base.mightalias(out, plan.coefficients) || Base.mightalias(y, plan.coefficients)) &&
        throw(ArgumentError("overlapping filter bank storage"))
    mapreduce(isfinite, &, x; init=true) || return LocalFilterNonFiniteInput
    fill!(y, zero(T))
    index = term = block = 0
    for k in eachindex(plan.widths, plan.ranks)
        rank, width = plan.ranks[k], plan.widths[k]
        if rank == 1
            value = zero(T)
            for i in 1:width
                source = plan.indices[index + i] + 1
                value = fma(plan.coefficients[term + i], x[source], value)
            end
            y[block + 1] = value
        elseif T === Float32 && rank == 8
            _local_lanes!(y, plan, x, block, term, index, width, Val(8))
        elseif T === Float32 && rank == 4
            _local_lanes!(y, plan, x, block, term, index, width, Val(4))
        else
            for i in 1:width
                value = x[plan.indices[index+i]+1]
                base = term + (i-1)*rank
                @simd for j in 1:rank
                    y[block+j] = fma(plan.coefficients[base+j], value, y[block+j])
                end
            end
        end
        index += width
        term += rank*width
        block += rank
    end
    mapreduce(isfinite, &, y; init=true) || return LocalFilterNonFiniteOutput
    copyto!(out, y)
    return nothing
end

_replace_local_bank(plan, values) = LocalFilterBankPlan(plan.input_count,
    plan.widths, plan.ranks, plan.indices, vec(values))

_local_dimensions(c) = _local_dimensions(c.input_count, c.widths, c.ranks, c.indices)

"""
Apply calibrated local matrices in gather order with Float32 fused multiply-add.
Reject a nonfinite input or result without publishing. See [`LocalFilterBankPlan`](@ref).
"""
@algorithm LocalFilterBankF32 begin
    label = "local-filter-bank-f32"
    failure = LocalFilterBankFailure
    """
    Supply positive widths and output ranks in block order. Concatenate zero-based
    input indices. The coefficients parameter replaces all column-major rank × width
    blocks together. Use nothing for a zero initial map.
    """
    @configuration LocalFilterBankF32Configuration begin
        input_count::Int => graph_rebuild
        widths::Vector{Int} => graph_rebuild
        ranks::Vector{Int} => graph_rebuild
        indices::Vector{Int} => graph_rebuild
        input_schema::String => graph_rebuild
        output_schema::String => graph_rebuild
        coefficient_schema::String => graph_rebuild
        initial_coefficients::Union{Nothing,Vector{Float32}} => construction
    end
    ports(configuration) = (
        input(:ordered_input, Float32, (configuration.input_count,),
            configuration.input_schema; name="ordered-input"),
        output(:output, Float32, (first(_local_dimensions(configuration)),),
            configuration.output_schema; metadata_from=:ordered_input),
        parameter(:coefficients, Float32, (last(_local_dimensions(configuration)),),
            configuration.coefficient_schema; replace=_replace_local_bank),
    )
    prepare(configuration) = begin
        data = configuration.initial_coefficients
        if isnothing(data)
            data = zeros(Float32, last(_local_dimensions(configuration)))
        end
        plan = LocalFilterBankPlan(configuration.input_count, configuration.widths,
            configuration.ranks, configuration.indices, data)
        (plan=plan, workspace=LocalFilterBankWorkspace(plan))
    end
    process!(plan, workspace) = process!(output, workspace, plan, ordered_input)
end
