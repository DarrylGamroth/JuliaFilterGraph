# Separable coupled-surface projection shared by host and device plans.
module CoupledSurface
import ..FilterGraphAlgorithms: pdm_slew_bounds

"""
    prepare(index, basis, edges, stroke, slew, differential; screen=2, ...)

Prepare a symmetric separable influence operator for a square, column-major
grid. Zero indices denote holes. Supported sites are numbered in grid order.
Edges are ordered pairs of adjacent linear indices. All commands, bounds
and the inset use the same OPD unit. Use a distinct plan per concurrent solve.
Set `screen=nothing` to always evaluate the complete influence.
With `fused_scan=true`, the two-pitch screen can test outgoing edges
during the vertical pass on a warp-aligned grid with unique, sorted
pairs. All other layouts retain the separate ordered scan.
"""
function prepare(index, basis, edges, stroke, slew, differential;
        radius=3, inset=0.01, max_sweeps=32, screen=2, fused_scan=false)
    n = size(index, 1)
    @assert size(index) == size(basis) == (n, n)
    Base.require_one_based_indexing(index, basis, edges)
    @assert 2 <= n <= 4096 && (isnothing(screen) || (screen isa Integer && screen >= 0))
    basis = Matrix{Float64}(basis)
    @assert basis == transpose(basis) && all(isfinite, basis)
    stroke, slew = Float32(stroke), Float32(slew)
    @assert 0 < inset < differential && 0 < slew && 0 < stroke
    @assert all(isfinite, (inset, differential, slew, stroke))
    @assert 0 < max_sweeps <= typemax(Int32) && radius >= 0 && !isempty(edges)
    sites = findall(>(0), vec(index))
    @assert index[sites] == 1:length(sites) && minimum(index) >= 0
    # Store the same local gradient and ordered scan as the CPU reference.
    offsets = Int32[0]
    ids = Int32[]
    weights = Float64[]
    norm2 = Float64[]
    cart = CartesianIndices(index)
    for (a, b) in edges
        i, j = Tuple(cart[a])
        k, l = Tuple(cart[b])
        @assert k >= i && l >= j && k-i+l-j == 1 && min(index[a], index[b]) > 0
        power = 0.0
        for y in max(1,j-radius):min(n,l+radius), x in max(1,i-radius):min(n,k+radius)
            h = index[x,y]
            iszero(h) && continue
            g = basis[x,i]*basis[y,j] - basis[x,k]*basis[y,l]
            push!(ids, h)
            push!(weights, g)
            power += g*g
        end
        @assert isfinite(power) && power > 0
        push!(norm2, power)
        push!(offsets, length(ids))
    end
    # Warp-local indexing adds up to 32 to a gradient offset.
    @assert length(ids) <= typemax(Int32)-32
    # A separable product loses at most 2B*S*T at one centre. An edge
    # uses two centres. Cover row sums, both FMA passes and comparison
    # roundoff too. Inconclusive edges force a complete second evaluation.
    width = maximum(abs(i-j) for i in 1:n, j in 1:n if !iszero(basis[i,j]))
    narrow = isnothing(screen) ? width : min(screen,width)
    norm = tail = 0.0
    for i in 1:n
        row = discarded = 0.0
        for j in 1:n
            row += abs(basis[i,j])
            abs(i-j) > narrow && (discarded += abs(basis[i,j]))
        end
        norm, tail = max(norm,row), max(tail,discarded)
    end
    margin = 4*Float64(stroke)*norm*tail +
        64*n*eps(Float64)*max(1.0,Float64(stroke)*norm^2,Float64(differential))
    @assert isfinite(margin) && isfinite(Float64(differential))
    margin >= inset && (narrow = width)
    # Strict order gives one link per direction and a forward CPU cursor.
    fused_scan = fused_scan && n % 32 == 0 && narrow == 2 && narrow < width &&
        all(i -> isless(edges[i-1], edges[i]), 2:length(edges))
    return (; n=Int32(n), width=Int32(width), narrow=Int32(narrow), margin, fused_scan,
        stroke, slew, bound=Float64(differential), inset=Float64(inset),
        cap=Int32(max_sweeps), index=Matrix{Int32}(index), basis,
        left=Int32.(first.(edges)), right=Int32.(last.(edges)), offsets, weights, ids,
        reach=Int32(2*min(n,radius)+1), batch=zeros(Int32,16),
        norm2, lo=zeros(Float32,length(sites)), hi=zeros(Float32,length(sites)),
        temp=zeros(Float64,n,n), surface=zeros(Float64,n,n))
end

@inline function correct!(m, u, edge)
    @inbounds begin
        rows = (m.offsets[edge]+Int32(1)):m.offsets[edge+Int32(1)]
        d = 0.0
        # Gather independent products ahead of the sequential FP64 sum.
        r = first(rows)
        while r + Int32(3) <= last(rows)
            terms = ntuple(Val(4)) do j
                k = r + Int32(j-1)
                m.weights[k] * u[m.ids[k]]
            end
            for term in terms
                d += term
            end
            r += Int32(4)
        end
        for k in r:last(rows)
            d += m.weights[k]*u[m.ids[k]]
        end
        if abs(d) > m.bound
            step = (d - copysign(m.bound-m.inset, d))/m.norm2[edge]
            for r in rows
                k = m.ids[r]
                u[k] = clamp(u[k] - step*m.weights[r], m.lo[k], m.hi[k])
            end
        end
    end
    return
end

function evaluate!(m, u, width, tile=0, fuse=false)
    n = Int(m.n)
    x0, y0 = mod1(tile, n), cld(tile, n)
    xs = iszero(tile) ? (1:n) : (max(1,x0-7):min(n,x0+8))
    ys = iszero(tile) ? (1:n) : (max(1,y0-7):min(n,y0+8))
    @inbounds for y in ys, x in xs
        v = 0.0
        for i in max(1,x-width):min(n,x+width)
            k = m.index[i,y]
            k > 0 && (v = fma(m.basis[i,x], Float64(u[k]), v))
        end
        m.temp[x,y] = v
    end
    edge = 1
    count = 0
    @inbounds for y in ys
        for x in xs
            v = 0.0
            for j in max(1,y-width):min(n,y+width)
                v = fma(m.basis[j,y], m.temp[x,j], v)
            end
            m.surface[x,y] = v
        end
        if fuse
            # Both endpoints in the preceding row are available now.
            # The final row has only horizontal outgoing edges.
            last = y == n ? n*n : (y-1)*n
            while edge <= length(m.left) && m.left[edge] <= last
                count = classify_edge!(m, edge, count, true)
                count < 0 && return count
                edge += 1
            end
        end
    end
    return fuse ? count : nothing
end

@inline function difference(m, edge)
    return abs(m.surface[m.left[edge]] - m.surface[m.right[edge]])
end

# Collect small opening sets in calibration order while testing the screen.
# A negative result requires a complete evaluation before any command update.
@inline function classify_edge!(m, e, count, screen)
    d = difference(m, e)
    screen && abs(d-m.bound) <= m.margin && return -1
    if !(d <= m.bound)
        count += 1
        count <= 8 && (m.batch[count] = e)
    end
    return count
end

function classify!(m, screen)
    count = 0
    @inbounds for e in eachindex(m.left)
        count = classify_edge!(m, e, count, screen)
        count < 0 && return count
    end
    return count
end

# A correction touches [-3,4]² at most. Both separable passes together
# expand that box by the screen half-width on each axis. Re-evaluate
# [-7,8]² for a batch within two pitches of a common first endpoint.
function tile_anchor(m, count)
    (count > 8 || m.reach > 7 || m.narrow > 2) && return 0
    n = Int(m.n)
    a = Int(m.left[m.batch[1]]) - 1
    for i in 2:count
        b = Int(m.left[m.batch[i]]) - 1
        if abs(rem(a,n)-rem(b,n)) > 2 || abs(div(a,n)-div(b,n)) > 2
            return 0
        end
    end
    return a+1
end

"""
    solve!(model, command, previous)

Project a finite FP32 request in place. Supply a separate, previously
accepted feasible command. Each sweep uses the violation set from its
opening surface, applying gradients in edge order. Hold the previous
command on exhaustion. The internal surface is scratch, not telemetry.
"""
function solve!(m, u::AbstractVector{Float32}, prior::AbstractVector{Float32})
    Base.require_one_based_indexing(u, prior)
    length(u) == length(prior) == length(m.lo) || throw(DimensionMismatch())
    Base.mightalias(u,prior) && throw(ArgumentError("aliased previous command"))
    all(isfinite,u) && all(v -> abs(v) <= m.stroke, prior) ||
        throw(ArgumentError("invalid command"))
    get_zero_subnormals() && throw(ArgumentError("gradual underflow required"))
    for k in eachindex(u)
        m.lo[k], m.hi[k] = pdm_slew_bounds(prior[k], -m.stroke, m.stroke, m.slew)
        u[k] = clamp(u[k],m.lo[k],m.hi[k])
    end
    checks = 0
    tile = 0
    for sweeps in 0:Int(m.cap)
        count = if m.fused_scan && iszero(tile)
            evaluate!(m, u, m.narrow, tile, true)
        else
            evaluate!(m, u, m.narrow, tile)
            classify!(m, m.narrow < m.width)
        end
        screened = m.narrow < m.width && count >= 0
        if count < 0
            evaluate!(m,u,m.width)
            checks += 1
            count = classify!(m, false)
        end
        count == 0 && return (; sweeps, held=false, checks)
        sweeps == m.cap && break
        tile = screened ? tile_anchor(m, count) : 0
        if count <= 8
            for i in 1:count
                correct!(m, u, m.batch[i])
            end
        else
            for e in eachindex(m.left)
                difference(m,e) <= m.bound || correct!(m,u,e)
            end
        end
    end
    copyto!(u,prior)
    return (; sweeps=Int(m.cap), held=true, checks)
end
end
