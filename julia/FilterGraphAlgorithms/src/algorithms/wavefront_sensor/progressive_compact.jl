# Execution strategy for CompactReconstructorF32. One row means one full
# horizontal line of each measurement plane, in the calibration coordinates.
mutable struct _CompactReadout
    const rows::Int
    const order::Vector{Int}
    next::Int
    exposure::Union{Nothing,SampleMetadata}
end

"""
    compact_readout(side, rows, order)

Prepare a sequence guard. Each element of `order` is the zero-based first
row of a contiguous strip of `rows` lines. Cover the square exactly once.
Use an extended monotonically increasing exposure ID, even across tag wrap.
"""
function compact_readout(side::Int, rows::Int, order)
    side > 0 && 0 < rows <= side && side % rows == 0 ||
        throw(ArgumentError("invalid compact block height"))
    offsets = collect(Int, order)
    sort(offsets) == 0:rows:(side - 1) ||
        throw(ArgumentError("compact blocks must partition each plane"))
    return _CompactReadout(rows, offsets, 1, nothing)
end

# Discard a partial exposure without allowing a replay of its sequence.
discard!(r::_CompactReadout) = (r.next = 1; r)

function reset!(r::_CompactReadout)
    r.next = 1
    r.exposure = nothing
    return r
end

"""
    accept_compact_block!(readout, metadata::SampleMetadata)

Validate the next release before dispatch. An error abandons the exposure.
Return true only on the last block. Call `reset!` on acquisition restart.
"""
function accept_compact_block!(r::_CompactReadout, metadata::SampleMetadata)
    last, terminal = r.exposure, metadata.terminal
    valid = if isnothing(last)
        true
    elseif r.next != 1
        _same_row_block_metadata(last, metadata)
    elseif metadata.has_acquisition_identity != last.has_acquisition_identity
        false
    elseif metadata.has_acquisition_identity
        a, b = last.acquisition_identity, metadata.acquisition_identity
        a.domain == b.domain && a.generation == b.generation && a.sequence < b.sequence
    else
        last.sequence < metadata.sequence
    end
    if !valid || metadata.corrupted || metadata.discontinuity ||
            metadata.offset != r.order[r.next] || terminal != (r.next == length(r.order))
        discard!(r)
        throw(ArgumentError("invalid compact exposure, row order or terminal marker"))
    end
    r.exposure = metadata
    r.next = terminal ? 1 : r.next + 1
    return terminal
end

# The last arriving member owns the batch. Canonical storage lets the
# horizontal products run in sorted order without permuting the vertical sum.
function _compact_batches(r::_CompactReadout, batch_size::Int)
    n = length(r.order)
    batch_size > 0 && n % batch_size == 0 ||
        throw(ArgumentError("batch size must divide the compact strip count"))
    batches = [Int[] for _ in 1:n]
    for last in batch_size:batch_size:n
        batches[r.order[last] ÷ r.rows + 1] = sort(r.order[(last - batch_size + 1):last])
    end
    return batches
end

# A group of eight outputs shares one CUDA thread block. Assign the
# entire group to the release containing its latest required row.
# Depend on all fetched values, even those multiplied by a zero weight.
function _stencil_batches(r, bases, indices, interval)
    order, rows = r.order, r.rows
    n = length(order)
    interval > 0 && n % interval == 0 ||
        throw(ArgumentError("stencil interval must divide the strip count"))
    side = n * rows
    arrival = invperm([offset ÷ rows + 1 for offset in order])
    batches = [Int32[] for _ in order]
    for start in 1:8:length(bases)
        last = 1
        for i in start:min(start + 7, length(bases))
            y = Int(bases[i]) ÷ side
            for line in y:(y + 15)
                last = max(last, arrival[line ÷ rows + 1])
            end
            for pixel in view(indices, :, i)
                line = Int(pixel) ÷ side % side
                last = max(last, arrival[line ÷ rows + 1])
            end
        end
        slot = order[cld(last, interval) * interval] ÷ rows + 1
        push!(batches[slot], (start - 1) ÷ 8)
    end
    return batches
end

struct _ProgressiveCompact
    batches::Vector{Vector{Int}}
    plan::_CompactPlan
    workspace::_CompactWorkspace
    readout::_CompactReadout
    input::Vector{Float32}
    partials::Matrix{Float32}
    prefix::Union{Nothing,Matrix{Float32}}
    groups::Union{Nothing,Vector{Vector{Int32}}}
end

"""
    prepare_progressive_compact(prepared, rows, order; row_partials=false,
        batch_size=1, split_stencil=false, stencil_interval=0)

Freeze an FP32 compact calibration and allocate private per-exposure scratch.
Reprepare after replacing the calibration. Defer horizontal products until all
`batch_size` strips of a group are available. This positive count must divide
the strip count. The final block computes R*x in the original order by default.
Opt into `row_partials` to compute residual row products early, changing
rounding to a fixed two-level, 32-lane reduction independent of arrival order.
For a shared stencil and the original residual, `split_stencil` stores 32
unreduced FP32 values per output before computing R*x. CPU stages run serially.
With a positive `stencil_interval`, stage newly ready groups every such number
of input strips. The interval must divide the strip count. Zero waits for the
terminal strip. Each group covers eight consecutive outputs or the final tail.
"""
function prepare_progressive_compact(prepared::PreparedAlgorithm{CompactReconstructorF32},
        rows::Int, order; row_partials::Bool=false, batch_size::Int=1,
        split_stencil::Bool=false, stencil_interval::Int=0)
    p = prepared.plan
    iszero(p.protected) || throw(ArgumentError("progressive compact requires FP32"))
    split_stencil && (row_partials || isempty(p.bank)) &&
        throw(ArgumentError("split requires a shared stencil and the original residual"))
    prefix = split_stencil ? zeros(Float32, 32, length(p.rows)) : nothing
    _, side, channels = size(p.horizontal)
    readout = compact_readout(side, rows, order)
    !iszero(stencil_interval) && !split_stencil &&
        throw(ArgumentError("early stencil requires split_stencil"))
    groups = iszero(stencil_interval) ? nothing :
        _stencil_batches(readout, p.bases, p.indices, stencil_interval)
    partials = zeros(Float32, row_partials ? side * channels : 0, size(p.right, 2))
    return _ProgressiveCompact(_compact_batches(readout, batch_size), p,
        deepcopy(prepared.workspace), readout,
        zeros(Float32, size(p.right, 1)), partials, prefix, groups)
end

reset!(s::_ProgressiveCompact) = (reset!(s.readout); s)
discard!(s::_ProgressiveCompact) = (discard!(s.readout); s)

function _compact_partials!(s, rows)
    p, lanes = s.plan, s.workspace.lanes
    _, side, channels = size(p.horizontal)
    @inbounds for m in axes(s.partials, 2), c in 1:channels, row in rows
        r = (c - 1) * side + row
        fill!(lanes, 0f0)
        for k in 1:side
            j = (r - 1) * side + k
            lane = mod1(k, 32)
            lanes[lane] = fma(p.right[j, m], s.input[j], lanes[lane])
        end
        s.partials[r, m] = _compact_lane_sum!(lanes)
    end
    return nothing
end

function _compact_reduce_rows!(s)
    lanes = s.workspace.lanes
    @inbounds for m in axes(s.partials, 2)
        fill!(lanes, 0f0)
        for r in axes(s.partials, 1)
            lanes[mod1(r, 32)] += s.partials[r, m]
        end
        s.workspace.low[m] = _compact_lane_sum!(lanes)
    end
    return nothing
end

"""
    process_compact_block!(out, state, block, metadata::SampleMetadata)

Submit a packed FP32 vector in plane, row, column order (column fastest).
`false` defers, `true` publishes, and numerical failures return the compact
failure code. Caller storage is unchanged unless the entire exposure succeeds.
"""
function process_compact_block!(out::AbstractVector{Float32}, s::_ProgressiveCompact,
        block::AbstractVector{Float32}, metadata::SampleMetadata)
    p, w, r = s.plan, s.workspace, s.readout
    _, side, channels = size(p.horizontal)
    n = side * r.rows
    terminal = accept_compact_block!(r, metadata)
    offset = Int(metadata.offset)
    if length(block) != n * channels || length(out) != length(p.rows) ||
            firstindex(block) != 1 || firstindex(out) != 1
        discard!(r)
        throw(DimensionMismatch("expected one-based compact block and output vectors"))
    end
    if !all(isfinite, block)
        discard!(r)
        return DenseReconstructionNonFiniteInput
    end
    for c in 0:(channels - 1)
        copyto!(s.input, (c * side + offset) * side + 1, block, c * n + 1, n)
    end
    rows = (offset + 1):(offset + r.rows)
    for start in s.batches[offset ÷ r.rows + 1]
        _compact_horizontal!(w, p, s.input, (start + 1):(start + r.rows))
    end
    isempty(s.partials) || _compact_partials!(s, rows)
    if !isnothing(s.groups)
        for group in s.groups[offset ÷ r.rows + 1]
            start = 8 * Int(group) + 1
            for i in start:min(start + 7, length(p.rows))
                _compact_sparse_lanes!(view(s.prefix, :, i), p, s.input, i)
            end
        end
    end
    terminal || return false
    if !isnothing(s.prefix) && isnothing(s.groups)
        for i in eachindex(p.rows)
            _compact_sparse_lanes!(view(s.prefix, :, i), p, s.input, i)
        end
    end
    if isempty(s.partials)
        _compact_residual!(w, p, s.input)
    else
        _compact_reduce_rows!(s)
    end
    status = _compact_finish!(out, w, p, s.input, s.prefix)
    return isnothing(status) ? true : status
end
