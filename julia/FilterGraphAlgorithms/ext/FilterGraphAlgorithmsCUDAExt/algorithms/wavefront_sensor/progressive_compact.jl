# One warp per (mode, channel, row). Input and intermediate stay in
# canonical full-plane storage throughout the exposure.
@kernel function _compact_row_partials!(partials, input, right, side, start, count)
    i = @index(Global, Linear) - 1
    lane = i % 32 + 1
    row = start + (i ÷ 32) % count + 1
    mode = i ÷ 32 ÷ count + 1
    total = 0f0
    @inbounds for column in lane:32:side
        j = (row - 1) * side + column
        total = fma(right[j, mode], input[j], total)
    end
    value = _compact_warp_sum(total)
    @inbounds if lane == 1
        partials[row, mode] = value
    end
end

@kernel function _compact_row_reduce!(low, partials)
    i = @index(Global, Linear) - 1
    lane = i % 32 + 1
    mode = i ÷ 32 + 1
    total = 0f0
    @inbounds for row in lane:32:size(partials, 1)
        total += partials[row, mode]
    end
    value = _compact_warp_sum(total)
    @inbounds if lane == 1
        low[mode] = value
    end
end

# Each listed thread block owns its original eight outputs. The tail
# guard precedes all coefficient and pixel reads. Scratch stays canonical.
@kernel function _compact_ready_lanes!(prefix, input, weights, indices, bank,
        bases, groups, side, ready)
    i = @index(Global, Linear) - 1
    @inbounds j = Int(ready[i ÷ 256 + 1]) * 256 + i % 256
    if j < length(prefix)
        @inbounds prefix[j + 1] = _stencil_lane(input, weights, indices, bank,
            bases, groups, side, j ÷ 32 + 1, j % 32 + 1)
    end
end

struct _ProgressiveCompactCapture{C,R,V,P,H,L,S}
    capture::C
    readout::R
    strips::V
    partials::P
    overlap_residual::Bool
    stencil::S
    rows!::H
    reduce!::L
end

# Adjacent rows use the ordinary strided product. For disjoint ranges,
# retain device pointer tables so no packing or allocation enters a replay.
function _compact_batch(device, b, offsets, rows, coalesce)
    isempty(offsets) && return nothing
    if last(offsets) - first(offsets) == rows * (length(offsets) - 1)
        range = (first(offsets) + 1):(last(offsets) + rows)
        return (view(b.planes, :, range, :), view(b.mid, :, range, :))
    end
    # Coalesce equally sized adjacent runs for the early schedule. This
    # preserves the wider disjoint GEMM used with coarse strip delivery.
    if coalesce
        width = something(findfirst(!=(rows), diff(offsets)), 1)
        if width > 1 && length(offsets) % width == 0 &&
                all(i -> (i % width == 0) == (offsets[i + 1] != offsets[i] + rows),
                    1:(length(offsets) - 1))
            offsets = offsets[1:width:end]
            rows *= width
        end
    end
    side, width, channels = size(b.horizontal)
    count = length(offsets) * channels
    max(side, width, count) <= typemax(Cint) ||
        throw(ArgumentError("compact batch exceeds cuBLAS dimensions"))
    function addresses(array, step)
        return _capture_array(device,
            [pointer(array, 1 + c * stride(array, 3) + offset * step)
             for c in 0:(channels - 1) for offset in offsets])
    end
    return (; weights=addresses(b.horizontal, 0), input=addresses(b.planes, side),
        output=addresses(b.mid, width), rows)
end

function _compact_product!(b, strips::Tuple)
    planes, mid = strips
    CUDA.CUBLAS.gemm_strided_batched!('T', 'N', b.alpha, b.horizontal, planes, b.beta, mid)
    return nothing
end

function _compact_product!(b, strips::NamedTuple)
    # The capture retains all three arrays and their parent allocations.
    table(a) = CUDA.CuPtr{Ptr{Float32}}(pointer(a))
    blas = CUDA.CUBLAS
    side, width = size(b.horizontal, 1), size(b.horizontal, 2)
    blas.cublasSgemmBatched(blas.handle(), 'T', 'N', width, strips.rows, side,
        b.alpha, table(strips.weights), side, table(strips.input), side,
        b.beta, table(strips.output), width, length(strips.output))
    return nothing
end

"""
    prepare_progressive_compact(capture, rows, order; row_partials=false,
        batch_size=1, overlap_residual=false, split_stencil=false, stencil_interval=0)

Prepare an exclusive progressive view of a compact CUDA capture. Keep
released input rows stable and ordered on the same stream through completion.
The caller owns status initialization, stream synchronization and publication.
Each group of `batch_size` accepted strips issues one horizontal product.
`overlap_residual` forks the full residual alongside the final batch during
supported graph capture. Uncaptured execution is serial. This option requires
the original residual. With `overlap_residual`, `split_stencil` also starts the
shared stencil and its exceptions independently, storing 32 unreduced FP32
values per output. A positive `stencil_interval` stages newly ready eight-site
groups every such number of strips, coalescing equal contiguous runs within
disjoint horizontal products. Zero keeps the terminal split. Requalify FP32
rounding for the chosen product shape. Prepare outside graph capture.
"""
function FilterGraphAlgorithms.prepare_progressive_compact(c::_CompactCapture,
        rows::Int, order; row_partials::Bool=false, batch_size::Int=1,
        overlap_residual::Bool=false, split_stencil::Bool=false, stencil_interval::Int=0)
    overlap_residual && row_partials &&
        throw(ArgumentError("overlap requires the original residual"))
    preflight(c)
    b = c.buffers
    isnothing(b.mixed) || throw(ArgumentError("progressive compact requires FP32"))
    split_stencil && (!overlap_residual || isempty(b.bank)) &&
        throw(ArgumentError("split requires a shared stencil and residual overlap"))
    device = CUDA.device(b.input)
    _require_current_device(device)
    readout = FilterGraphAlgorithms.compact_readout(b.side, rows, order)
    batches = FilterGraphAlgorithms._compact_batches(readout, batch_size)
    early = !iszero(stencil_interval)
    early && !split_stencil && throw(ArgumentError("early stencil requires split_stencil"))
    ready = if early
        # Read the validated, frozen calibration once at preparation.
        groups = FilterGraphAlgorithms._stencil_batches(readout, Array(b.bases),
            Array(b.indices), stencil_interval)
        map(g -> isempty(g) ? nothing : _capture_array(device, g), groups)
    end
    strips = map(offsets -> _compact_batch(device, b, offsets, rows, early), batches)
    backend = KernelAbstractions.get_backend(b.output)
    total = size(b.planes, 3) * b.side
    partials = row_partials ? _capture_zeros(device, Float32, total, length(b.low)) : nothing
    stencil = split_stencil ? (;
        lanes=_capture_zeros(device, Float32, 32 * length(b.output)),
        ready, ready! = _compact_ready_lanes!(backend, 256),
        gather! = _compact_stencil_lanes!(backend, 256),
        finish! = _compact_finish_stencil!(backend, 256)) : nothing
    return _ProgressiveCompactCapture(c, readout, strips, partials, overlap_residual, stencil,
        _compact_row_partials!(backend, 256), _compact_row_reduce!(backend, 256))
end

# Only the final grid selection needs both chains. The inner join owns
# the residual and all per-lane sums, independent of either grid product.
function _compact_gather!(b, s, slot)
    if isnothing(s.ready)
        s.gather!(s.lanes, b.input, b.weights, b.indices, b.bank,
            b.bases, b.groups, b.side; ndrange=length(s.lanes))
    else
        ready = s.ready[slot]
        isnothing(ready) || s.ready!(s.lanes, b.input, b.weights, b.indices,
            b.bank, b.bases, b.groups, b.side, ready; ndrange=256 * length(ready))
    end
    return nothing
end

function _compact_split_stencil!(b, s, product, stream, slot)
    n = length(s.lanes)
    _compact_fork(
        () -> begin
            _compact_product!(b, product)
            CUDA.CUBLAS.gemm!('N', 'N', b.alpha, b.stacked, b.vertical, b.beta, b.grid)
        end,
        () -> begin
            if !isnothing(s.ready) && isnothing(s.ready[slot])
                _compact_residual!(b, stream)
            else
                _compact_fork(() -> _compact_residual!(b, stream),
                    () -> _compact_gather!(b, s, slot), stream)
            end
            s.finish!(b.correction, s.lanes, b.left, b.residual; ndrange=n)
        end, stream)
    return nothing
end

reset!(p::_ProgressiveCompactCapture) = (reset!(p.readout); p)
FilterGraphAlgorithms.discard!(p::_ProgressiveCompactCapture) =
    (FilterGraphAlgorithms.discard!(p.readout); p)
complete!(p::_ProgressiveCompactCapture, status::Int32) = complete!(p.capture, status)

"""
    process_compact_block!(progressive_capture, metadata::SampleMetadata)

Enqueue the released strip of the resident input. True means the terminal
work was submitted. Check status after synchronization before publishing.
Captured replays require the same metadata guard at each live submission.
"""
function FilterGraphAlgorithms.process_compact_block!(p::_ProgressiveCompactCapture,
        metadata::FilterGraphAlgorithms.SampleMetadata)
    preflight(p.capture)
    b, r = p.capture.buffers, p.readout
    terminal = FilterGraphAlgorithms.accept_compact_block!(r, metadata)
    offset = Int(metadata.offset)
    product = p.strips[offset ÷ r.rows + 1]
    if terminal && p.overlap_residual
        _enqueue_compact!(p.capture, p, product)
        return true
    end
    s = p.stencil
    slot = offset ÷ r.rows + 1
    if !isnothing(s) && !isnothing(s.ready) && !isnothing(s.ready[slot])
        if isnothing(product)
            _compact_gather!(b, s, slot)
        else
            # During standalone strip capture there may be no sensing root.
            fork = isdefined(CUDACore, :capture_frontier) &&
                CUDA.driver_version() >= v"12.3" && CUDACore.is_capturing() &&
                !isempty(CUDACore.capture_frontier(CUDA.stream()))
            _compact_fork(() -> _compact_product!(b, product),
                () -> _compact_gather!(b, s, slot), fork ? CUDA.stream() : nothing)
        end
    else
        isnothing(product) || _compact_product!(b, product)
    end
    if !isnothing(p.partials)
        for channel in 0:(size(b.planes, 3) - 1)
            start = channel * b.side + offset
            p.rows!(p.partials, b.input, b.right, b.side, start, r.rows;
                ndrange=32 * length(b.low) * r.rows)
        end
    end
    terminal && _enqueue_compact!(p.capture, p)
    return terminal
end
