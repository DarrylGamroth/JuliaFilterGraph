# This cache is private to the serial parameter writer. Never recycle a plan
# supplied by the caller at startup, even if it happens to own a dense Matrix.
mutable struct ReconstructorStorage
    index::Int
    first::Matrix{Float32}
    second::Union{Nothing,Matrix{Float32}}
end

_reconstructor_storage(graph, route) = nothing
function _reconstructor_storage(
    graph, ::FilterGraphs.ParameterInput{I,:reconstructor},
) where {I}
    node = graph.nodes[I]
    node isa FilterGraphs.PreparedNode{DenseVectorReconstructorF32} || return nothing
    plan = node.prepared.plan
    plan isa FilterGraphAlgorithms._BindableVectorPlan &&
        plan.coordinates === :vector && !plan.inspect_structure &&
        plan.matrix isa Matrix{Float32} || return nothing
    return ReconstructorStorage(I, similar(plan.matrix), nothing)
end

function _reserve_reconstructors!(owner)
    owner.join === nothing && !owner.defer_first_input &&
        all(isnothing, owner.parameter_transaction.derived) || return
    for (key, route) in pairs(owner.graph.parameter_routes)
        storage = _reconstructor_storage(owner.graph, route)
        isnothing(storage) || (owner.reconstructors[key] = storage)
    end
end

# This wrapper passes through the normal declared-port validation, candidate
# preparation and row-packing code. Only materialization into owned storage
# changes. It never escapes the worker or becomes part of the prepared Plan.
struct InactiveReconstructor{A<:AbstractMatrix{Float32}} <: AbstractMatrix{Float32}
    source::A
    destination::Matrix{Float32}
end
Base.size(candidate::InactiveReconstructor) = size(candidate.source)
Base.axes(candidate::InactiveReconstructor) = axes(candidate.source)
Base.getindex(candidate::InactiveReconstructor, i::Int, j::Int) = candidate.source[i, j]

_copy_reconstructor!(dest, source) = copyto!(dest, source)
function _copy_reconstructor!(dest, source::RowMajorBorrowedArray{Float32,2,false})
    # The borrowed bytes are column-major in the reversed shape. Use the
    # tiled permutation directly into the graph's inactive matrix.
    wire = UnsafeArray(source.data, reverse(size(source)))
    return permutedims!(dest, wire, (2, 1))
end

function FilterGraphAlgorithms._owned_dense_reconstructor(candidate::InactiveReconstructor)
    dest, source = candidate.destination, candidate.source
    Base.require_one_based_indexing(source)
    size(source) == size(dest) || throw(DimensionMismatch("reconstructor dimensions"))
    Base.mightalias(dest, source) && throw(ArgumentError("the inactive matrix aliases its input"))
    _copy_reconstructor!(dest, source)
    all(isfinite, dest) || throw(ArgumentError("reconstructor coefficients must be finite"))
    return FilterGraphAlgorithms._prepared_dense_reconstructor_plan(dest)
end

# Called only after claiming the shared control slot. Pending adoption,
# supersession and rollback are excluded while writing. A failed validation
# may dirty an inactive matrix, which the next attempt overwrites completely.
function _reconstructor_update(owner, snapshot, update)
    name = FilterGraphs._parameter_name(first(update))
    storage = get(owner.reconstructors, name, nothing)
    storage === nothing && return update
    source = last(update)
    # Leave sparse, diagonal and custom containers to their declared constructors.
    source isa Union{StridedMatrix{Float32},BorrowedArray{Float32,2,false},
        RowMajorBorrowedArray{Float32,2,false}} || return update
    active = snapshot.plans[storage.index].matrix
    retained = owner.retained_parameters
    if retained !== nothing && retained.successor === snapshot
        # Keep the previous calibration until it is restored or the owner
        # checkpoints the current one. Native callers retry on a busy slot.
        retained.saved.plans[storage.index].matrix === active || return nothing
    end
    if active !== storage.first
        destination = storage.first
    else
        # Provision the second private slot only on a forward update from
        # the first. Repeated rollback to the startup plan needs just one.
        if storage.second === nothing
            storage.second = similar(storage.first)
        end
        destination = storage.second
    end
    return name => InactiveReconstructor(source, destination)
end

# Keep dispatch for the concrete borrowed input and the wrapped update on
# the cold side of the shared, unspecialized control state machine.
@noinline function _reconstructor_transaction(owner, snapshot, updates)
    candidates = map(update -> _reconstructor_update(owner, snapshot, update), updates)
    any(isnothing, candidates) && return nothing
    return @noinline FilterGraphs._prepare_parameter_transaction(owner.graph, candidates...)
end
