# Acquisition matching pins one producer domain for the owner's lifetime.
mutable struct SynchronizedAcquisitionMatch{B}
    has_identity::Bool
    domain::NTuple{16,UInt8}
    generation::UInt64
    domain_changed::Bool
    buffer::B
end

SynchronizedAcquisitionMatch(buffer) = SynchronizedAcquisitionMatch(
    false, ntuple(_ -> UInt8(0), 16), UInt64(0), false, buffer,
)

mutable struct SynchronizedInputState{R}
    active::Bool
    sequence::UInt64
    has_last_sequence::Bool
    last_sequence::UInt64
    corrupted::Bool
    discontinuity::Bool
    received::R
end

function SynchronizedInputState(input_formats::NamedTuple)
    received = map(_ -> Ref(false), values(input_formats))
    return SynchronizedInputState(
        false,
        UInt64(0),
        false,
        UInt64(0),
        false,
        false,
        received,
    )
end

struct SynchronizedInputWindow{B,M,S}
    input_buffers::B
    input_metadata::M
    state::S
end

SynchronizedInputWindow(formats::NamedTuple) = SynchronizedInputWindow(
    _external_buffers(formats), _external_output_metadata(formats), SynchronizedInputState(formats),
)

mutable struct SynchronizedAcquisitionBuffer{W}
    windows::Vector{W}
    port_sequences::Vector{Union{Nothing,UInt64}}
    retired_through::Union{Nothing,UInt64}
    last_terminal_sequence::Union{Nothing,UInt64}
    first_expired_sequence::Union{Nothing,UInt64}
    generation_changed::Bool
end

function _synchronized_match(match, depth, formats, first_window)
    match === :sequence && return Val(:sequence)
    depth == 1 && return SynchronizedAcquisitionMatch(nothing)
    windows = Vector{typeof(first_window)}(undef, depth)
    windows[1] = first_window
    for slot in 2:depth
        windows[slot] = SynchronizedInputWindow(formats)
    end
    port_sequences = Vector{Union{Nothing,UInt64}}(nothing, length(formats))
    return SynchronizedAcquisitionMatch(SynchronizedAcquisitionBuffer(
        windows, port_sequences, nothing, nothing, nothing, false,
    ))
end

function _synchronized_buffer_depth(match, depth, formats)
    match in (:sequence, :acquisition) || throw(
        ArgumentError("synchronized match must be :sequence or :acquisition"),
    )
    match === :sequence && depth != 1 && throw(
        ArgumentError("synchronized sequence matching requires buffer_depth=1"),
    )
    return _prepared_input_buffer_depth(depth, formats,
        sizeof(FilterGraphAlgorithms.SampleMetadata), "synchronized acquisition")
end

function _prepared_input_buffer_depth(depth, formats, metadata_bytes, context)
    0 < depth <= typemax(Int) || throw(ArgumentError("buffer_depth must be a positive Int"))
    if depth > 1
        bytes = sum(values(formats); init=BigInt(sizeof(Int))) do format
            prod(big, format.shape; init=BigInt(1)) * sizeof(format.element_type) + metadata_bytes
        end
        depth <= typemax(Int) ÷ bytes || throw(
            ArgumentError("$context buffer size exceeds Int"),
        )
    end
    return Int(depth)
end

mutable struct SynchronizedInputCounters
    arrivals::UInt64
    completed_windows::UInt64
    expired_windows::UInt64
    corrupted_windows::UInt64
    rejected_windows::UInt64
    aborted_windows::UInt64
    stale_arrivals::UInt64
    duplicate_arrivals::UInt64
    discontinuities::UInt64
    incoherent_arrivals::UInt64
    domain_changes::UInt64
    overflow_windows::UInt64
end

SynchronizedInputCounters() =
    SynchronizedInputCounters(ntuple(_ -> UInt64(0), Val(12))...)

"""
    PreparedSynchronizedInputs

Prepared all-required input windows for a Graph whose external data Ports have
the same rate. Each window owns preallocated storage for every Port. The Graph
runs only after every Port has supplied the same sample or acquisition sequence.
"""
struct PreparedSynchronizedInputs{G,B,M,S,Match}
    graph::G
    input_buffers::B
    input_metadata::M
    state::S
    counters::SynchronizedInputCounters
    match::Match
end

@inline _any_true(::Tuple{}) = false

@inline function _any_true(values::Tuple)
    first(values) && return true
    return _any_true(Base.tail(values))
end

@inline _has_conditional_node_output(::Tuple{}) = false

@inline function _has_conditional_node_output(nodes::Tuple)
    _any_true(first(nodes).output_conditional) && return true
    return _has_conditional_node_output(Base.tail(nodes))
end

function _require_synchronized_input_rates(formats::Tuple)
    rate = first(formats).rate
    for format in Base.tail(formats)
        format.rate == rate || throw(
            ArgumentError("all synchronized Graph input Ports must have the same rate"),
        )
    end
    return rate
end

"""
    prepare_synchronized_inputs(graph; match=:sequence, buffer_depth=1)

Prepare an equal-rate, all-required arrival window for a Graph with at least
two external data inputs. The returned owner copies each arrival into bounded
storage and performs no waiting. A host timer may abandon an incomplete window
with [`expire!`](@ref).

`match=:sequence` associates arrivals by sample sequence. A discontinuity marks
an admitted window. Replays of closed sequences and arrivals older than the
pending window are dropped, including flagged arrivals. Drain the previous
stream and call `reset!(synchronized)` before reusing sequence numbers.

`match=:acquisition`
matches the full source domain, generation and physical acquisition sequence.
Publication sequences and Header PTS may differ between contributors. The first valid identity pins the
source domain for this owner's lifetime. A different domain permanently closes
admission; reconstruct the owner after producer replacement. Generations must
increase, and the Graph resets once on the first valid arrival from each newer
generation. Late older generations and backward sequences are dropped, even
when marked discontinuous.

`buffer_depth` is the maximum number of pending acquisitions. Depth one
replaces the pending window on a newer arrival. Depths above one allow skew
between Ports, with increasing physical acquisition sequences on each Port.
Preparation allocates storage for every configured input shape at every depth slot.
When a Port advances, any older pending window still missing that Port expires.
Opening a feasible window at capacity evicts the oldest pending window. Capacity
evictions increment `overflow_windows` and `expired_windows`. Retired arrivals
count as `stale_arrivals`.

This first synchronized-input slice admits only terminal Algorithms. General
progressive scheduling remains a separate per-Port/edge concern.
"""
function prepare_synchronized_inputs(graph::PreparedGraph;
        match::Symbol=:sequence, buffer_depth::Integer=1)
    length(graph.input_formats) >= 2 || throw(
        ArgumentError("synchronized input processing requires at least two external data Ports"),
    )
    _require_synchronized_input_rates(values(graph.input_formats))
    _has_conditional_node_output(graph.nodes) && throw(
        ArgumentError("synchronized input processing requires terminal Algorithm outputs"),
    )

    depth = _synchronized_buffer_depth(match, buffer_depth, graph.input_formats)
    window = SynchronizedInputWindow(graph.input_formats)
    matching = _synchronized_match(match, depth, graph.input_formats, window)
    synchronized = PreparedSynchronizedInputs(
        graph,
        window.input_buffers,
        window.input_metadata,
        window.state,
        SynchronizedInputCounters(),
        matching,
    )
    output_type = _external_buffer_type(graph.output_formats)
    for input in values(window.input_buffers)
        precompile(
            process!,
            (
                output_type,
                typeof(synchronized),
                Symbol,
                typeof(input),
                FilterGraphAlgorithms.SampleMetadata,
            ),
        )
    end
    precompile(expire!, (typeof(synchronized),))
    precompile(reset!, (typeof(synchronized),))
    precompile(synchronized_input_counters, (typeof(synchronized),))
    return synchronized
end

@inline _clear_received!(::Tuple{}) = nothing

@inline function _clear_received!(received::Tuple)
    first(received)[] = false
    return _clear_received!(Base.tail(received))
end

@inline _all_received(::Tuple{}) = true

@inline function _all_received(received::Tuple)
    first(received)[] || return false
    return _all_received(Base.tail(received))
end

@inline _clear_metadata!(::Tuple{}) = nothing

@inline function _clear_metadata!(metadata::Tuple)
    first(metadata).present = false
    return _clear_metadata!(Base.tail(metadata))
end

@inline function _open_synchronized_window!(state, sequence::UInt64, discontinuity::Bool)
    _clear_received!(state.received)
    state.active = true
    state.sequence = sequence
    state.corrupted = false
    state.discontinuity = discontinuity
    return nothing
end

@inline function _close_synchronized_window!(state)
    state.has_last_sequence = true
    state.last_sequence = state.sequence
    _clear_synchronized_window!(state)
    return nothing
end

@inline function _clear_synchronized_window!(state)
    state.active = false
    state.corrupted = false
    state.discontinuity = false
    _clear_received!(state.received)
    return nothing
end

@inline function _admit_synchronized_sequence!(
    synchronized::PreparedSynchronizedInputs,
    sequence::UInt64,
    discontinuity::Bool,
    acquisition::Bool,
)
    state = synchronized.state
    counters = synchronized.counters

    if state.active
        if sequence < state.sequence
            counters.stale_arrivals += UInt64(1)
            return false
        elseif sequence == state.sequence
            if discontinuity && !state.discontinuity
                counters.discontinuities += UInt64(1)
                state.discontinuity = true
            end
            return true
        end

        counters.expired_windows += UInt64(1)
        acquisition && (counters.overflow_windows += UInt64(1))
        _close_synchronized_window!(state)
        discontinuity = true
    elseif state.has_last_sequence
        if sequence <= state.last_sequence
            counters.stale_arrivals += UInt64(1)
            return false
        end
        discontinuity |= sequence - state.last_sequence != UInt64(1)
    end

    discontinuity && (counters.discontinuities += UInt64(1))
    _open_synchronized_window!(state, sequence, discontinuity)
    return true
end

@inline _admit_synchronized_match!(synchronized, metadata, ::Val{:sequence}, ::Val) =
    Int(_admit_synchronized_sequence!(synchronized, metadata.sequence, metadata.discontinuity, false))

@inline _synchronized_acquisition_buffer(::Val{:sequence}) = nothing
@inline _synchronized_acquisition_buffer(match::SynchronizedAcquisitionMatch) = match.buffer

@inline _synchronized_window(synchronized, slot) =
    _synchronized_window(synchronized, slot, _synchronized_acquisition_buffer(synchronized.match))
@inline _synchronized_window(synchronized, slot, ::Nothing) = synchronized
@inline _synchronized_window(synchronized, slot, buffer::SynchronizedAcquisitionBuffer) =
    buffer.windows[slot]

@inline function _completes_synchronized_window(state, sequence, port)
    state.active && state.sequence == sequence && !state.corrupted || return false
    for (index, received) in pairs(state.received)
        received[] == (index != port) || return false
    end
    return true
end

@inline function _completing_synchronized_slot(synchronized, metadata, port)
    match = synchronized.match
    identity = FilterGraphAlgorithms.sample_acquisition_identity(metadata)
    identity !== nothing && match.has_identity && !match.domain_changed && !metadata.corrupted &&
        identity.domain == match.domain && identity.generation == match.generation || return 0
    return _completing_synchronized_slot(synchronized, identity.sequence, port, match.buffer)
end

@inline _completing_synchronized_slot(synchronized, sequence, port, ::Nothing) =
    Int(_completes_synchronized_window(synchronized.state, sequence, port))

function _completing_synchronized_slot(synchronized, sequence, port, buffer::SynchronizedAcquisitionBuffer)
    for slot in eachindex(buffer.windows)
        _completes_synchronized_window(buffer.windows[slot].state, sequence, port) && return slot
    end
    return 0
end

@inline function _expire_synchronized_windows!(synchronized, ::Nothing)
    state = synchronized.state
    state.active || return nothing
    synchronized.counters.expired_windows += UInt64(1)
    _close_synchronized_window!(state)
    return nothing
end

@inline function _retire_synchronized_through!(buffer, sequence)
    retired_through = buffer.retired_through
    if retired_through === nothing || sequence > retired_through
        buffer.retired_through = sequence
    end
    return nothing
end

@inline function _expire_synchronized_window!(counters, buffer, state)
    first_expired = buffer.first_expired_sequence
    if first_expired === nothing || state.sequence < first_expired
        buffer.first_expired_sequence = state.sequence
    end
    counters.expired_windows += UInt64(1)
    _clear_synchronized_window!(state)
    return nothing
end

function _expire_synchronized_windows!(synchronized, buffer::SynchronizedAcquisitionBuffer)
    for window in buffer.windows
        state = window.state
        state.active || continue
        _retire_synchronized_through!(buffer, state.sequence)
        _expire_synchronized_window!(synchronized.counters, buffer, state)
    end
    return nothing
end

@inline function _reject_incoherent_arrival!(synchronized, buffer)
    synchronized.counters.incoherent_arrivals += UInt64(1)
    _expire_synchronized_windows!(synchronized, buffer)
    return nothing
end

@inline function _begin_synchronized_generation!(synchronized, ::Nothing, sequence)
    state = synchronized.state
    state.has_last_sequence = false
    synchronized.counters.discontinuities += UInt64(1)
    _open_synchronized_window!(state, sequence, true)
    return nothing
end

function _begin_synchronized_generation!(synchronized, buffer::SynchronizedAcquisitionBuffer, sequence)
    buffer.retired_through = nothing
    buffer.last_terminal_sequence = nothing
    buffer.first_expired_sequence = nothing
    buffer.generation_changed = true
    fill!(buffer.port_sequences, nothing)
    return nothing
end

@inline function _synchronized_acquisition!(
    synchronized,
    metadata::FilterGraphAlgorithms.SampleMetadata,
    matching::SynchronizedAcquisitionMatch,
)
    matching.domain_changed && return _reject_incoherent_arrival!(synchronized, matching.buffer)
    identity = FilterGraphAlgorithms.sample_acquisition_identity(metadata)
    isnothing(identity) &&
        return _reject_incoherent_arrival!(synchronized, matching.buffer)

    if matching.has_identity
        if identity.domain != matching.domain
            matching.domain_changed = true
            synchronized.counters.domain_changes += UInt64(1)
            return _reject_incoherent_arrival!(synchronized, matching.buffer)
        end
        if identity.generation < matching.generation
            synchronized.counters.stale_arrivals += UInt64(1)
            return nothing
        end
    end

    # A corrupt arrival can retire an old window but cannot adopt a generation
    # or reset scientific state using an untrusted Header.
    if metadata.corrupted &&
            (!matching.has_identity || identity.generation > matching.generation)
        synchronized.counters.corrupted_windows += UInt64(1)
        _expire_synchronized_windows!(synchronized, matching.buffer)
        return nothing
    end

    if !matching.has_identity
        matching.has_identity = true
        matching.domain = identity.domain
        matching.generation = identity.generation
    elseif identity.generation > matching.generation
        _expire_synchronized_windows!(synchronized, matching.buffer)
        reset!(synchronized.graph)
        matching.generation = identity.generation
        _begin_synchronized_generation!(synchronized, matching.buffer, identity.sequence)
    end

    return identity
end

@inline function _admit_synchronized_match!(synchronized, metadata, matching::SynchronizedAcquisitionMatch, index::Val)
    identity = _synchronized_acquisition!(synchronized, metadata, matching)
    identity === nothing && return 0
    return _admit_synchronized_acquisition!(synchronized, identity.sequence, metadata.discontinuity,
        matching.buffer, index)
end

@inline _admit_synchronized_acquisition!(synchronized, sequence, discontinuity, ::Nothing, ::Val) =
    Int(_admit_synchronized_sequence!(synchronized, sequence, discontinuity, true))

function _oldest_synchronized_slot(buffer::SynchronizedAcquisitionBuffer)
    oldest = 0
    for slot in eachindex(buffer.windows)
        state = buffer.windows[slot].state
        if state.active && (iszero(oldest) || state.sequence < buffer.windows[oldest].state.sequence)
            oldest = slot
        end
    end
    return oldest
end

@inline function _stale_synchronized_arrival!(counters)
    counters.stale_arrivals += UInt64(1)
    return 0
end

function _admit_synchronized_acquisition!(synchronized, sequence, discontinuity,
        buffer::SynchronizedAcquisitionBuffer, ::Val{Index}) where {Index}
    counters = synchronized.counters
    retired_through = buffer.retired_through
    retired_through !== nothing && sequence <= retired_through &&
        return _stale_synchronized_arrival!(counters)
    previous = buffer.port_sequences[Index]
    previous !== nothing && sequence < previous && return _stale_synchronized_arrival!(counters)

    free = 0
    existing = 0
    for slot in eachindex(buffer.windows)
        state = buffer.windows[slot].state
        if state.active
            if state.sequence == sequence
                existing = slot
            elseif state.sequence < sequence && !getfield(state.received, Index)[]
                # Only this window becomes infeasible. An earlier window can
                # already hold this Port and still await a different Port.
                _expire_synchronized_window!(counters, buffer, state)
            end
        end
        state.active || (free = slot)
    end

    if !iszero(existing)
        buffer.port_sequences[Index] = sequence
        state = buffer.windows[existing].state
        if discontinuity && !state.discontinuity
            counters.discontinuities += UInt64(1)
            state.discontinuity = true
        end
        return existing
    end
    previous == sequence && return _stale_synchronized_arrival!(counters)

    buffer.port_sequences[Index] = sequence
    for port_sequence in buffer.port_sequences
        port_sequence !== nothing && sequence < port_sequence &&
            return _stale_synchronized_arrival!(counters)
    end

    if iszero(free)
        free = _oldest_synchronized_slot(buffer)
        state = buffer.windows[free].state
        _retire_synchronized_through!(buffer, state.sequence)
        _expire_synchronized_window!(counters, buffer, state)
        counters.overflow_windows += UInt64(1)
    end
    discontinuity && (counters.discontinuities += UInt64(1))
    _open_synchronized_window!(buffer.windows[free].state, sequence, discontinuity)
    return free
end

@inline function _synchronized_metadata(synchronized, window)
    if window.state.discontinuity
        for slot in values(window.input_metadata)
            slot.present && (slot.value = _metadata_with_discontinuity(slot.value))
        end
    end
    admitted = _admitted_metadata_values(Base.values(window.input_metadata))
    return NamedTuple{keys(synchronized.graph.input_formats)}(admitted)
end

@inline _mark_synchronized_discontinuity!(counters, state, ::Nothing) = nothing

@inline function _mark_synchronized_discontinuity!(counters, state, buffer::SynchronizedAcquisitionBuffer)
    last = buffer.last_terminal_sequence
    first_expired = buffer.first_expired_sequence
    gap = last === nothing ? first_expired !== nothing && first_expired < state.sequence :
        state.sequence - last != UInt64(1)
    if !state.discontinuity && (gap || buffer.generation_changed)
        counters.discontinuities += UInt64(1)
        state.discontinuity = true
    end
    buffer.generation_changed = false
    return nothing
end

@inline _finish_synchronized_window!(state, ::Nothing) = _close_synchronized_window!(state)

@inline function _finish_synchronized_window!(state, buffer::SynchronizedAcquisitionBuffer)
    _retire_synchronized_through!(buffer, state.sequence)
    buffer.last_terminal_sequence = state.sequence
    _clear_synchronized_window!(state)
    return nothing
end

@inline function _finish_synchronized_window_candidate!(
    outputs::NamedTuple,
    synchronized::PreparedSynchronizedInputs,
    slot::Int,
    candidate! = _process_candidate_admitted!,
)
    counters = synchronized.counters
    buffer = _synchronized_acquisition_buffer(synchronized.match)
    window = _synchronized_window(synchronized, slot, buffer)
    state = window.state
    if state.corrupted
        counters.corrupted_windows += UInt64(1)
        _finish_synchronized_window!(state, buffer)
        return _unavailable_result(synchronized.graph)
    end

    _mark_synchronized_discontinuity!(counters, state, buffer)
    result = try
        candidate!(
            outputs,
            synchronized.graph,
            window.input_buffers,
            _synchronized_metadata(synchronized, window),
        )
    catch
        counters.aborted_windows += UInt64(1)
        _finish_synchronized_window!(state, buffer)
        rethrow()
    end
    if !(result isa NamedTuple)
        counters.rejected_windows += UInt64(1)
        _finish_synchronized_window!(state, buffer)
        return result
    end
    if !result.terminal
        counters.aborted_windows += UInt64(1)
        _finish_synchronized_window!(state, buffer)
        error("a prepared synchronized-input Graph produced deferred output")
    end

    _finish_synchronized_window!(state, buffer)
    return result
end

@inline function _admit_synchronized_input!(
    synchronized::PreparedSynchronizedInputs,
    input,
    metadata::FilterGraphAlgorithms.SampleMetadata,
    index::Val{Index},
) where {Index}
    counters = synchronized.counters
    counters.arrivals += UInt64(1)
    slot = _admit_synchronized_match!(synchronized, metadata, synchronized.match, index)
    iszero(slot) && return 0
    window = _synchronized_window(synchronized, slot)
    state = window.state

    received = getfield(state.received, Index)
    if received[]
        counters.duplicate_arrivals += UInt64(1)
        return 0
    end

    if !metadata.corrupted
        copyto!(getfield(window.input_buffers, Index), input)
    end
    stored_metadata = state.discontinuity ? _metadata_with_discontinuity(metadata) : metadata
    _store_metadata!(getfield(window.input_metadata, Index), stored_metadata)
    received[] = true
    state.corrupted |= metadata.corrupted
    return slot
end

@inline _synchronized_window_ready(synchronized, slot) =
    !iszero(slot) && _all_received(_synchronized_window(synchronized, slot).state.received)

@inline function _process_synchronized_candidate_admitted!(outputs::NamedTuple,
    synchronized::PreparedSynchronizedInputs,input,metadata::FilterGraphAlgorithms.SampleMetadata,index::Val)
    slot = _admit_synchronized_input!(synchronized,input,metadata,index)
    _synchronized_window_ready(synchronized, slot) ||
        return _unavailable_result(synchronized.graph)
    return _finish_synchronized_window_candidate!(outputs, synchronized, slot)
end

@inline function _process_synchronized_named!(
    outputs,
    synchronized,
    input_name::Symbol,
    input,
    metadata,
    ::Tuple{},
    ::Val,
)
    throw(ArgumentError("unknown synchronized Graph input Port '$input_name'"))
end

@inline function _process_synchronized_named!(
    outputs,
    synchronized,
    input_name::Symbol,
    input,
    metadata,
    input_names::Tuple,
    ::Val{Index},
) where {Index}
    if input_name === first(input_names)
        format = getfield(synchronized.graph.input_formats, Index)
        FilterGraphAlgorithms._validate_declared_array(format, input, ("Graph input", input_name))
        return _process_synchronized_candidate_admitted!(
            outputs,
            synchronized,
            input,
            metadata,
            Val(Index),
        )
    end
    return _process_synchronized_named!(
        outputs,
        synchronized,
        input_name,
        input,
        metadata,
        Base.tail(input_names),
        Val(Index + 1),
    )
end

"""
    process!(outputs, synchronized, input_name, input, metadata)

Accept one complete external input arrival. Incomplete, stale, duplicate, or
corrupted windows return an all-false output-availability `NamedTuple`. The
arrival that completes a valid window processes the Graph and returns its
availability or declared Algorithm failure.

`metadata` is required because an all-required window must associate arrivals
with an explicit sample sequence. The input is copied into prepared storage;
the caller retains ownership and may reuse its buffer after this call returns.
"""
function process!(
    outputs::NamedTuple,
    synchronized::PreparedSynchronizedInputs,
    input_name::Symbol,
    input::AbstractArray,
    metadata::FilterGraphAlgorithms.SampleMetadata,
)
    outputs = _validate_external_arrays(:output, synchronized.graph.output_formats, outputs)
    _validate_external_output_aliases!(keys(synchronized.graph.output_formats), values(outputs))
    result = _process_synchronized_named!(
        outputs,
        synchronized,
        input_name,
        input,
        metadata,
        keys(synchronized.graph.input_formats),
        Val(1),
    )
    result isa NamedTuple || return result
    result.terminal && (synchronized.counters.completed_windows += UInt64(1))
    return result.availability
end

"""
    expire!(synchronized) -> Bool

Abandon the oldest pending input window at a serialized host timer boundary.
Returns `true` when a window was pending. This function never waits and never
invokes the Graph.
"""
expire!(synchronized::PreparedSynchronizedInputs) =
    _expire_synchronized!(synchronized, _synchronized_acquisition_buffer(synchronized.match))

function _expire_synchronized!(synchronized, ::Nothing)
    synchronized.state.active || return false
    _expire_synchronized_windows!(synchronized, nothing)
    return true
end

function _expire_synchronized!(synchronized, buffer::SynchronizedAcquisitionBuffer)
    slot = _oldest_synchronized_slot(buffer)
    iszero(slot) && return false
    state = buffer.windows[slot].state
    _retire_synchronized_through!(buffer, state.sequence)
    _expire_synchronized_window!(synchronized.counters, buffer, state)
    return true
end

"""
    synchronized_input_counters(synchronized::PreparedSynchronizedInputs)

Return an allocation-free snapshot of synchronized-input counters.
"""
@inline function synchronized_input_counters(synchronized::PreparedSynchronizedInputs)
    counters = synchronized.counters
    return (
        arrivals=counters.arrivals,
        completed_windows=counters.completed_windows,
        expired_windows=counters.expired_windows,
        corrupted_windows=counters.corrupted_windows,
        rejected_windows=counters.rejected_windows,
        aborted_windows=counters.aborted_windows,
        stale_arrivals=counters.stale_arrivals,
        duplicate_arrivals=counters.duplicate_arrivals,
        discontinuities=counters.discontinuities,
        incoherent_arrivals=counters.incoherent_arrivals,
        domain_changes=counters.domain_changes,
        overflow_windows=counters.overflow_windows,
    )
end

function _clear_synchronized_input_counters!(synchronized::PreparedSynchronizedInputs)
    counters = synchronized.counters
    counters.arrivals = UInt64(0)
    counters.completed_windows = UInt64(0)
    counters.expired_windows = UInt64(0)
    counters.corrupted_windows = UInt64(0)
    counters.rejected_windows = UInt64(0)
    counters.aborted_windows = UInt64(0)
    counters.stale_arrivals = UInt64(0)
    counters.duplicate_arrivals = UInt64(0)
    counters.discontinuities = UInt64(0)
    counters.incoherent_arrivals = UInt64(0)
    counters.domain_changes = UInt64(0)
    counters.overflow_windows = UInt64(0)
    return synchronized
end

function _reset_synchronized_sequence!(state, ::Val{:sequence})
    state.has_last_sequence = false
    state.last_sequence = UInt64(0)
    return nothing
end

function _reset_synchronized_sequence!(state, ::SynchronizedAcquisitionMatch)
    if state.active
        state.has_last_sequence = true
        state.last_sequence = state.sequence
    end
    return nothing
end

function reset!(synchronized::PreparedSynchronizedInputs)
    reset!(synchronized.graph)
    _reset_synchronized_inputs!(synchronized, _synchronized_acquisition_buffer(synchronized.match))
    return synchronized
end

function _reset_synchronized_inputs!(synchronized, ::Nothing)
    state = synchronized.state
    _reset_synchronized_sequence!(state, synchronized.match)
    state.sequence = UInt64(0)
    _clear_synchronized_window!(state)
    _clear_metadata!(values(synchronized.input_metadata))
    return nothing
end

function _reset_synchronized_inputs!(synchronized, buffer::SynchronizedAcquisitionBuffer)
    for window in buffer.windows
        state = window.state
        state.active && _retire_synchronized_through!(buffer, state.sequence)
        _clear_synchronized_window!(state)
        _clear_metadata!(values(window.input_metadata))
    end
    buffer.last_terminal_sequence = buffer.retired_through
    buffer.first_expired_sequence = nothing
    buffer.generation_changed = false
    return nothing
end
