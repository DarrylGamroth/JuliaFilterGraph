# A declaration may expose a read-only coefficient array and a constructor
# for a validated, exclusively owned replacement. Only the serial control
# owner supplies such storage. All other callers use the normal constructor.
_parameter_reuse(prepared, name) = nothing

struct _InactiveParameter{N,A<:AbstractArray{Float32,N},D} <: AbstractArray{Float32,N}
    source::A
    destination::D
end
Base.size(candidate::_InactiveParameter) = size(candidate.source)
Base.axes(candidate::_InactiveParameter) = axes(candidate.source)
Base.getindex(candidate::_InactiveParameter{N}, i::Vararg{Int,N}) where {N} =
    candidate.source[i...]

_copy_parameter!(dest, source) = copyto!(dest, source)

function _reuse_parameter!(contract, plan, candidate::_InactiveParameter)
    dest, source = candidate.destination, candidate.source
    Base.require_one_based_indexing(source)
    active = contract.storage(plan)
    size(dest) == size(active) && length(dest) == length(source) ||
        throw(DimensionMismatch("parameter storage extent"))
    (Base.mightalias(dest, source) || Base.mightalias(dest, active)) &&
        throw(ArgumentError("inactive parameter storage aliases a live array"))
    if hasproperty(contract, :pack!)
        contract.pack!(dest, plan, source)
    else
        _copy_parameter!(dest, source)
    end
    all(isfinite, dest) || throw(ArgumentError("parameter coefficients must be finite"))
    return contract.prepare(plan, dest)
end
