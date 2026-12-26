# Per external parameter, shared only by the serial control writer. The caller's
# startup array is never a write destination, even after the first adoption.
mutable struct ParameterStorage{A,F}
    index::Int
    storage::F
    first::A
    second::Union{Nothing,A}
    third::Union{Nothing,A}
end

_spare_storage(active) = nothing
_spare_storage(active::Union{Vector{Float32},Matrix{Float32}}) = similar(active)
_spare_storage(active::NamedTuple{(:canonical,:transposed)}) = map(similar, active)

function _reserve_parameter!(owner, key, ::FilterGraphs.ParameterInput{I,Name}) where {I,Name}
    prepared = owner.graph.nodes[I].prepared
    contract = FilterGraphAlgorithms._parameter_reuse(prepared, Val(Name))
    isnothing(contract) && return
    spare = _spare_storage(contract.storage(prepared.plan))
    isnothing(spare) && return
    owner.parameter_storage[key] = ParameterStorage(I, contract.storage, spare, nothing, nothing)
    return nothing
end

function _reserve_parameters!(owner)
    owner.join === nothing && !owner.defer_first_input &&
        all(isnothing, owner.parameter_transaction.derived) || return
    for (key, route) in pairs(owner.graph.parameter_routes)
        _reserve_parameter!(owner, key, route)
    end
end

function FilterGraphAlgorithms._copy_parameter!(
    dest::Matrix{Float32}, source::RowMajorBorrowedArray{Float32,2,false},
)
    # The borrowed bytes are column-major in the reversed shape. Perform the
    # tiled permutation directly into the exclusively owned inactive matrix.
    wire = UnsafeArray(source.data, reverse(size(source)))
    return permutedims!(dest, wire, (2, 1))
end

# Called under the shared control slot. Never write the active or checkpointed
# array. Failed preparation can dirty only storage fully refilled on retry.
function _inactive_update(owner, snapshot, update)
    name = FilterGraphs._parameter_name(first(update))
    slot = get(owner.parameter_storage, name, nothing)
    isnothing(slot) && return update
    source = last(update)
    # Sparse, diagonal and custom containers keep their declared constructors.
    source isa Union{StridedArray{Float32},BorrowedArray{Float32,N,false} where N,
        RowMajorBorrowedArray{Float32,N,false} where N} || return update
    active = slot.storage(snapshot.plans[slot.index])
    isnothing(active) && return update
    retained = owner.retained_parameters
    saved = nothing
    if retained !== nothing && retained.successor === snapshot
        saved = slot.storage(retained.saved.plans[slot.index])
        saved === active || retained.triple || return nothing
    end
    if slot.first !== active && slot.first !== saved
        destination = slot.first
    elseif isnothing(slot.second)
        destination = slot.second = _spare_storage(slot.first)
    elseif slot.second !== active && slot.second !== saved
        destination = slot.second
    else
        # Two distinct internal arrays are in use. Startup storage belongs to
        # the caller and never counts as a writable destination.
        retained !== nothing && retained.triple || return nothing
        if isnothing(slot.third)
            slot.third = _spare_storage(slot.first)
        end
        destination = slot.third
    end
    return name => FilterGraphAlgorithms._InactiveParameter(source, destination)
end

# Keep dispatch on concrete borrowed inputs off the shared control state machine.
@noinline function _storage_transaction(owner, snapshot, updates)
    candidates = map(update -> _inactive_update(owner, snapshot, update), updates)
    any(isnothing, candidates) && return nothing
    return @noinline FilterGraphs._prepare_parameter_transaction(owner.graph, candidates...)
end
