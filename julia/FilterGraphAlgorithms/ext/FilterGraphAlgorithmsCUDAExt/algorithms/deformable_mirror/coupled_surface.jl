# Private CUDA preparation for a separable influence model. The caller owns
# the command queue and commits only after an independent acceptance check.
module CoupledSurface
using CUDA
import FilterGraphAlgorithms as FGA

const CPU = FGA.CoupledSurface

function prepare(args...; kwargs...)
    p = CPU.prepare(args...; kwargs...)
    words = CUDA.zeros(UInt32,cld(length(p.left),32))
    pages = CUDA.zeros(UInt32,cld(length(p.left),1024))
    # Positive-x and positive-y edges in calibration order. Repeated
    # pairs need the general ordered scan if they violate the bound.
    links = zeros(Int32,2,length(p.index))
    for e in eachindex(p.left)
        a = p.left[e]
        axis = p.right[e] == a+1 ? 1 : 2
        links[axis,a] = iszero(links[axis,a]) ? e : -1
    end
    return (; map(x -> x isa Array ? CuArray(x) : x, p)..., links=CuArray(links),
        words, pages, info=CUDA.zeros(Int32,6))
end

# One warp gathers and applies each local gradient. Broadcast products in
# calibration order to preserve the scalar FP64 sum and its rounding points.
# Every site in a gradient is unique. Adjacent gradients may overlap.
@inline function project_warp!(m, u, edge, lane)
    @inbounds begin
        first = m.offsets[edge]
        last = m.offsets[edge + Int32(1)]
        d = 0.0
        for base in first:Int32(32):(last-Int32(1))
            r = base + lane
            term = r <= last ? m.weights[r]*u[m.ids[r]] : 0.0
            for source in Int32(1):min(Int32(32), last-base)
                d += CUDA.shfl_sync(CUDA.FULL_MASK, term, source)
            end
        end
        if abs(d) > m.bound
            step = (d - copysign(m.bound-m.inset, d))/m.norm2[edge]
            for r in (first+lane):Int32(32):last
                k = m.ids[r]
                u[k] = clamp(u[k] - step*m.weights[r], m.lo[k], m.hi[k])
            end
        end
        CUDA.sync_warp()
    end
    return
end

# One warp checks all unordered pairs among up to eight first endpoints.
# Each of the eight positions is paired with the next four on the ring.
# The gradient lies in [-radius, radius+1]² relative to that endpoint.
@inline function disjoint(batch, count, lane, n, reach)
    i = lane & Int32(7)
    j = (i + Int32(1) + (lane >> 3)) & Int32(7)
    overlap = false
    @inbounds if i < count && j < count
        a = batch[i+Int32(9)]
        b = batch[j+Int32(9)]
        overlap = abs(rem(a,n)-rem(b,n)) <= reach && abs(div(a,n)-div(b,n)) <= reach
    end
    return !CUDA.vote_any_sync(CUDA.FULL_MASK, overlap)
end

# Each lane retains at most two sites. No site is repeated within
# a gradient. Read the next gradient only after the preceding warp sync.
@inline function gradient_site(m, u, r, last)
    r > last && return (Int32(0), 0.0, 0.0)
    @inbounds begin
        k = m.ids[r]
        return (k, m.weights[r], Float64(u[k]))
    end
end

@inline function ordered_sum(d, term)
    # Trailing +0 terms have no effect on the decision at a positive bound.
    for source in Int32(1):Int32(32)
        d += CUDA.shfl_sync(CUDA.FULL_MASK, term, source)
    end
    return d
end

@inline function project_edge!(m, u, edge, lane, ::Val{Packed}) where {Packed}
    @inbounds begin
        first = m.offsets[edge]
        last = m.offsets[edge + Int32(1)]
        if !Packed || last-first > 64
            return project_warp!(m, u, edge, lane)
        end
        a = gradient_site(m, u, first+lane, last)
        # Keep padded offsets within the plan's Int32 headroom of 32.
        b = last-first > 32 ? gradient_site(m, u, first+lane+Int32(32), last) :
            (Int32(0), 0.0, 0.0)
        d = ordered_sum(0.0, a[2]*a[3])
        d = ordered_sum(d, b[2]*b[3])
        if abs(d) > m.bound
            step = (d - copysign(m.bound-m.inset, d))/m.norm2[edge]
            for (k, weight, value) in (a, b)
                if k != 0
                    u[k] = clamp(value - step*weight, m.lo[k], m.hi[k])
                end
            end
        end
        CUDA.sync_warp()
    end
    return
end

# The clipped five-point stencil has fixed offsets, including at holes
# and the boundary. Skip missing terms to keep the full FMA sequence.
@inline function horizontal5!(m, u, a, x, y, n)
    v = 0.0
    @inbounds for dx in Int32(-2):Int32(2)
        i = x + dx
        if 1 <= i <= n
            k = m.index[i,y]
            k > 0 && (v = fma(m.basis[i,x], Float64(u[k]), v))
        end
    end
    @inbounds m.temp[a] = v
    return
end

@inline function vertical5(m, x, y, n)
    v = 0.0
    @inbounds for dy in Int32(-2):Int32(2)
        j = y + dy
        if 1 <= j <= n
            v = fma(m.basis[j,y], m.temp[x,j], v)
        end
    end
    return v
end

@inline function horizontal!(m, u, a, x, y, width, n)
    @inbounds begin
        v = 0.0
        for i in max(Int32(1),x-width):min(n,x+width)
            k = m.index[i,y]
            if k > 0
                v = fma(m.basis[i,x], Float64(u[k]), v)
            end
        end
        m.temp[a] = v
    end
    return
end

@inline function vertical!(m, a, x, y, width, n)
    @inbounds begin
        v = 0.0
        for j in max(Int32(1),y-width):min(n,y+width)
            v = fma(m.basis[j,y], m.temp[x,j], v)
        end
        m.surface[a] = v
    end
    return
end

# For radius <= 3 and screen half-width <= 2, one edge can change
# screened values in [-5,6]² about its first endpoint. A 16² block
# covers [-7,8]², including one pitch of spread and the incoming edges.
@inline function tile_anchor(batch, count, lane, n)
    @inbounds a = batch[9]
    count == 1 && return a
    outside = false
    @inbounds if lane < count
        b = batch[lane+Int32(9)]
        outside = abs(rem(a,n)-rem(b,n)) > 1 || abs(div(a,n)-div(b,n)) > 1
    end
    return CUDA.vote_any_sync(CUDA.FULL_MASK, outside) ? Int32(-1) : a
end

# Zero means certified clear. A negative value requires the general
# scan, including its full-width retry on a marginal difference.
@inline function candidate(m, e, a, b)
    iszero(e) && return Int32(0)
    @inbounds d = abs(m.surface[a]-m.surface[b])
    abs(d-m.bound) <= m.margin && return Int32(-1)
    return d <= m.bound ? Int32(0) : e
end

# Only block zero can have projected a batch of at most eight. Continue
# there while exactly one unambiguous edge remains. On exit the two
# cached arrays equal a fresh narrow evaluation over the entire grid.
@inline function recheck_tile!(m, u, tile, n, width, id, step, packed)
    next_edge = CUDA.CuStaticSharedArray(Int32, 1)
    @inbounds while true
        CUDA.sync_threads()
        x = rem(tile,n) + ((id-Int32(1)) & Int32(15)) - Int32(6)
        y = div(tile,n) + ((id-Int32(1)) >> 4) - Int32(6)
        valid = 1 <= x <= n && 1 <= y <= n
        a = (y-Int32(1))*n + x
        valid && horizontal!(m, u, a, x, y, width, n)
        CUDA.sync_threads()
        valid && vertical!(m, a, x, y, width, n)
        CUDA.sync_threads()
        e = Int32(0)
        if valid
            ex = candidate(m, m.links[1,a], a, a+Int32(1))
            ey = candidate(m, m.links[2,a], a, a+n)
            e = iszero(ex) ? ey : iszero(ey) ? ex : Int32(-1)
        end
        count = CUDA.sync_threads_count(!iszero(e))
        if count != 1 || step == m.cap
            if id == 1
                m.info[2] = iszero(count)
                m.info[3] = step
            end
            break
        end
        !iszero(e) && (next_edge[1] = e)
        CUDA.sync_threads()
        edge = next_edge[1]
        if edge < 0
            id == 1 && (m.info[3] = step)
            break
        end
        tile = m.left[edge]-Int32(1)
        id <= 32 && project_edge!(m, u, edge, id, packed)
        step += Int32(1)
    end
    return
end

# Each outgoing link is one original edge ID. A repeated pair has no
# unique ID and needs the ordered scan.
@inline function record_edge!(m, e, d, width)
    @inbounds begin
        if width < m.width && abs(d-m.bound) <= m.margin
            CUDA.atomic_or!(pointer(m.info,5), Int32(1))
        end
        bad = !(d <= m.bound)
        if bad
            bit = Int32(e) - Int32(1)
            word = bit >> 5
            CUDA.atomic_or!(pointer(m.words,word+1), UInt32(1) << (bit & 31))
            CUDA.atomic_or!(pointer(m.pages,(word >> 5)+1), UInt32(1) << (word & 31))
            slot = CUDA.atomic_add!(pointer(m.info,1), Int32(1))
            if slot < 8
                m.batch[slot+Int32(1)] = e
                m.batch[slot+Int32(9)] = m.left[e]-Int32(1)
            end
        end
    end
    return
end

function solve!(m, u, prior, ::Val{N}, packed::Val{Packed},
        ::Val{Recheck}, ::Val{Fused}) where {N,Packed,Recheck,Fused}
    grid = CUDA.CG.this_grid()
    id = CUDA.CG.thread_rank(grid)
    stride = CUDA.CG.num_threads(grid)
    n = N
    @inbounds begin
        if id == 1
            m.info[1] = m.info[2] = m.info[3] = m.info[4] = m.info[5] = m.info[6] = 0
        end
        for h in id:stride:length(u)
            lo, hi = FGA.pdm_slew_bounds(prior[h], -m.stroke, m.stroke, m.slew)
            m.lo[h], m.hi[h] = lo, hi
            u[h] = clamp(u[h], lo, hi)
        end
        CUDA.CG.sync(grid)
        sweep = Int32(0)
        cached = false
        width = m.narrow
        while true
            if id == 1
                m.info[1] = m.info[5] = 0
            end
            for i in id:stride:length(m.words)
                m.words[i] = 0
            end
            for i in id:stride:length(m.pages)
                m.pages[i] = 0
            end
            if Fused && width == m.narrow && (!Recheck || !cached)
                # Each complete warp owns 32 consecutive x sites. Publish
                # both arrays for local rechecks. No thread reads a surface
                # another warp is still writing. Recompute only the halo
                # from the immutable horizontal pass.
                for a in id:stride:n*n
                    x = mod(a-Int32(1), n)+Int32(1)
                    y = div(a-Int32(1), n)+Int32(1)
                    horizontal5!(m, u, a, x, y, n)
                end
                CUDA.CG.sync(grid)
                for a in id:stride:n*n
                    x = mod(a-Int32(1), n)+Int32(1)
                    y = div(a-Int32(1), n)+Int32(1)
                    ex, ey = m.links[1,a], m.links[2,a]
                    v = vertical5(m, x, y, n)
                    m.surface[a] = v
                    right = CUDA.shfl_down_sync(CUDA.FULL_MASK, v, 1)
                    if ex != 0
                        if iszero(x & Int32(31))
                            right = vertical5(m, x+Int32(1), y, n)
                        end
                        record_edge!(m, ex, abs(v-right), width)
                    end
                    if ey != 0
                        top = vertical5(m, x, y+Int32(1), n)
                        record_edge!(m, ey, abs(v-top), width)
                    end
                end
            else
                if !Recheck || !cached
                    for a in id:stride:n*n
                        x = mod(a-Int32(1), n)+Int32(1)
                        y = div(a-Int32(1), n)+Int32(1)
                        horizontal!(m, u, a, x, y, width, n)
                    end
                    CUDA.CG.sync(grid)
                    for a in id:stride:n*n
                        x = mod(a-Int32(1), n)+Int32(1)
                        y = div(a-Int32(1), n)+Int32(1)
                        vertical!(m, a, x, y, width, n)
                    end
                end
                CUDA.CG.sync(grid)
                for e in id:stride:length(m.left)
                    d = abs(m.surface[m.left[e]] - m.surface[m.right[e]])
                    record_edge!(m, e, d, width)
                end
            end
            CUDA.CG.sync(grid)
            # Never change the command on an inconclusive screen. All
            # blocks retry together, without spending a projection sweep.
            if m.info[5] != 0
                CUDA.CG.sync(grid)
                if id == 1
                    m.info[6] += Int32(1)
                end
                cached = false
                width = m.width
                continue
            end
            bad_count = m.info[1]
            if bad_count == 0 || sweep == m.cap
                if id == 1
                    m.info[3] = sweep
                    m.info[4] = bad_count > 0
                end
                if bad_count > 0
                    for k in id:stride:length(u)
                        u[k] = prior[k]
                    end
                end
                break
            end
            # Each participating warp makes the same decision. Only
            # disjoint writes may use the unordered atomic slot order.
            # Every warp reads the same published batch before reuse.
            # Never mix a full-width cache with the narrower next pass.
            tile = Int32(-1)
            if Recheck && width < m.width && bad_count <= 8
                tile = tile_anchor(m.batch, bad_count, (Int32(id)-Int32(1)) & Int32(31), n)
            end
            group = (Int32(id)-Int32(1)) >> 5
            if group == 0 || (bad_count <= 8 && group < bad_count)
                lane = (Int32(id)-Int32(1)) & Int32(31)
                if bad_count == 1 || (bad_count <= 8 &&
                        disjoint(m.batch, bad_count, lane, n, m.reach))
                    project_edge!(m, u, m.batch[group+Int32(1)], lane+Int32(1), packed)
                elseif Packed && group == 0 && bad_count <= 8
                    # Atomic slots arrive unordered. Repeated minimum among
                    # the first eight lanes restores calibration order.
                    candidate = lane < bad_count ? m.batch[lane+Int32(1)] : typemax(Int32)
                    for _ in Int32(1):bad_count
                        smallest = candidate
                        for step in (4, 2, 1)
                            smallest = min(smallest, CUDA.shfl_xor_sync(CUDA.FULL_MASK, smallest, step))
                        end
                        edge = CUDA.shfl_sync(CUDA.FULL_MASK, smallest, 1)
                        project_edge!(m, u, edge, lane+Int32(1), packed)
                        candidate == edge && (candidate = typemax(Int32))
                    end
                elseif group == 0
                    # Enumerate only set bits, still in ascending calibration
                    # order. A scalar scan over every edge stalls the grid.
                    for page in eachindex(m.pages)
                        words = m.pages[page]
                        while words != 0
                            word = (page-1)*32 + trailing_zeros(words)
                            bits = m.words[word+1]
                            while bits != 0
                                edge = word*32 + trailing_zeros(bits) + 1
                                project_warp!(m, u, edge, Int32(id))
                                bits &= bits - UInt32(1)
                            end
                            words &= words - UInt32(1)
                        end
                    end
                end
            end
            sweep += Int32(1)
            cached = Recheck && tile >= 0
            if cached && id <= 256
                recheck_tile!(m, u, tile, n, width, Int32(id), sweep, packed)
            end
            width = m.narrow
            CUDA.CG.sync(grid)
            if cached
                sweep = m.info[3]
                if m.info[2] != 0
                    id == 1 && (m.info[1] = 0)
                    break
                end
            end
        end
    end
    return
end

function enqueue!(model, command, previous, blocks; packed=true, recheck=true)
    length(command) == length(previous) == length(model.lo) || throw(DimensionMismatch())
    Base.mightalias(command, previous) && throw(ArgumentError("aliased previous command"))
    local_pass = recheck && model.reach <= 7 && model.narrow <= 2 && model.narrow < model.width
    @cuda cooperative=true threads=256 blocks=blocks solve!(model, command, previous,
        Val(model.n), Val(packed), Val(local_pass), Val(model.fused_scan))
    return nothing
end
end
