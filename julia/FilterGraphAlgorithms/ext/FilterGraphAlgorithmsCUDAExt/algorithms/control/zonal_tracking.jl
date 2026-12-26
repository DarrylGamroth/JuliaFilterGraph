# Numerical primitives for an opt-in aligned zonal controller. Device buffers
# are private until commit. Array order is [x,y] for camera pixels and
# [coordinate,mode] for all tall modal matrices. All command units agree.
module ZonalTracking
using CUDA
import FilterGraphAlgorithms as FGA
import ..CoupledSurface

# This is a fixed-registration specialization. Only a closed integrator
# without calibrated hidden modes is supported. Keep the plan as the
# authority for the gains, pole, anti-windup and command dimensions.
function prepare(plan::FGA.ClosedLoopCorrectionPlan{Float32}, initial, row,
        weak, extra, neighbours, samples, transition, estimator, readout, lift, modes;
        high, sector, stroke, slew, enter, exit, period, tolerance)
    n, m = size(lift)
    signals = size(estimator, 2)
    @assert plan.closed && plan.hidden_mode_count == 0 && plan.state_length == n
    @assert plan.gain > 0 && plan.pole == plan.anti_windup_gain == 1
    @assert all(isfinite, (high, sector, stroke, slew, enter, exit, period, tolerance))
    @assert stroke >= slew > 0 && enter > exit >= 0 && period >= 1 && tolerance > 0
    @assert size(readout) == (m,n) && size(estimator,1) == size(modes,2) == m
    @assert all(a -> all(isfinite,a), (initial, estimator, readout, lift, modes, transition))
    @assert all(sample -> all(isfinite,sample), samples)
    @assert length(row) == n && !isempty(samples) && length(transition) == 6
    @assert 0 < max(n, signals) <= 256^2 && m > 0
    @assert row == extra.strong && length(initial) == length(row) + length(extra.weak)
    @assert length(weak.strong) + length(weak.weak) == n
    @assert length(neighbours) == n && all(s -> all(i -> 1 <= i <= n,s), neighbours)
    active = zeros(Int32,length(initial))
    active[row] .= 1:n
    sites = [ntuple(j -> Int32(site[j]),4) for site in neighbours]
    mode() = CUDA.zeros(Float32,m)
    return (; q=CuArray(Float64.(initial)), v=CUDA.zeros(Float64,length(initial)),
        nextq=CUDA.zeros(Float64,length(initial)), nextv=CUDA.zeros(Float64,length(initial)),
        previous=CuArray(initial), current=CuArray(initial), demand=CuArray(initial),
        active=CuArray(active), row=CuArray(Int32.(row)), samples, transition,
        neighbours=CuArray(sites), weak=bank(weak.plan,weak.strong,weak.weak),
        extra=bank(extra.plan,extra.strong,extra.weak),
        flags=CUDA.zeros(Int32,3), memory=CUDA.zeros(Int32,2),
        next_recovery=CUDA.zeros(Int32,1), estimate=mode(), measured=mode(),
        modal=mode(), observed=mode(), anchor=mode(), next_anchor=mode(),
        estimator=CuArray(permutedims(estimator)), lift=CuArray(lift),
        readout=CuArray(permutedims(readout)), modes=CuArray(modes),
        scratch=CUDA.zeros(Float32,cld(signals,256) + 2*cld(n,256),m),
        rest=CUDA.zeros(Float32,n), feedback=CUDA.zeros(Float32,n),
        request=CuArray(initial[row]), next_request=CUDA.zeros(Float32,n),
        plan.gain, plan.pole, plan.anti_windup_gain, high, sector, stroke, slew,
        enter, exit, period, tolerance)
end

function reset!(r, initial)
    copyto!(r.previous, initial)
    copyto!(r.current, initial)
    copyto!(r.q, Float64.(initial))
    copyto!(r.request, initial[Array(r.row)])
    for a in (r.feedback, r.v, r.anchor, r.memory)
        fill!(a,zero(eltype(a)))
    end
    CUDA.synchronize()
end

@inline tid() = (blockIdx().x - Int32(1))*blockDim().x + threadIdx().x

function sense!(raw, pixels, flat, scale, input, status, flags)
    return sense_rows!(raw, pixels, flat, scale, input, status, flags, 0, size(pixels,1), true)
end

# The detector map already names all four pupils. A release authorizes
# only [start, start + count) in each signal plane. Initialize once.
function sense_rows!(raw, pixels, flat, scale, input, status, flags, start, count, initialize)
    index = tid()
    @inbounds if index <= count && start + index <= size(pixels,1)
        i = start + index
        a = Float32(raw[pixels[i,1]])
        b = Float32(raw[pixels[i,2]])
        c = Float32(raw[pixels[i,3]])
        d = Float32(raw[pixels[i,4]])
        j = i + size(pixels,1)
        input[i] = ((a-b)+(c-d))/scale - flat[i]
        input[j] = ((a-c)+(b-d))/scale - flat[j]
        if initialize && index == 1
            status[1] = 0
            flags[1] = flags[2] = flags[3] = 0
        end
    end
    return
end

# Propagate the queued position, with a separate six-sample average for
# the exposure. State adoption is deferred until all checks have run.
function observe!(r, adopted)
    i = tid()
    @inbounds if i <= length(r.current)
        q, v, u = r.q[i], r.v[i], Float64(r.current[i])
        a,b,c,d,g,h = r.transition
        r.nextq[i] = a*q + b*v + g*u
        r.nextv[i] = c*q + d*v + h*u
        j = r.active[i]
        if j > 0
            x = 0.0
            for (p,s,t,w) in r.samples
                x += w*(p*q + s*v + t*u)
            end
            adopted[j] = x
        end
    end
    return
end

# Independent work. Each helper guards its own extent. Neither consumes
# a result of the other, and all readers wait for this kernel to finish.
function sense_observe!(raw, pixels, flat, scale, input, status, r, adopted)
    sense!(raw, pixels, flat, scale, input, status, r.flags)
    observe!(r, adopted)
    return
end

# Rank-one rows of the prepared local filter bank retain gather order and
# the FP32 rounding of each FMA. Identity rows are supplied by the caller.
function bank(plan, strong, weak)
    @assert plan.input_count == length(strong) && plan.output_count == length(weak)
    @assert all(==(1), plan.ranks) && eltype(plan.coefficients) == Float32
    @assert sort(vcat(strong, weak)) == 1:(length(strong) + length(weak))
    return (; offsets=CuArray(Int32.(cumsum(vcat(0,plan.widths)))),
        ids=CuArray(Int32.(strong[plan.indices .+ 1])),
        out=CuArray(Int32.(weak)), weights=CuArray(plan.coefficients))
end

function soften!(raw, adopted, bank, stroke, slew, flags)
    i = tid()
    @inbounds if i <= length(bank.out)
        j = bank.out[i]
        prediction = 0f0
        for k in (bank.offsets[i]+1):bank.offsets[i+1]
            a = bank.ids[k]
            value = clamp(adopted[a]+raw[a], -stroke, stroke)
            prediction = fma(bank.weights[k], value, prediction)
        end
        x = adopted[j] + raw[j]
        u = clamp(x, -stroke, stroke)
        knee = max(stroke-slew, sign(u)*prediction)
        v = abs(u) <= knee ? u : u - sign(u)*(abs(u)-knee)^2/(2f0*(stroke-knee))
        if v != u || abs(x) > stroke
            raw[j] = v - adopted[j]
            CUDA.atomic_or!(pointer(flags,1), Int32(1))
        end
    end
    return
end

# Deterministic pairwise reductions. The CPU reference uses OpenBLAS.
@inline function block_sum(v)
    work = CuStaticSharedArray(Float32,8)
    lane = threadIdx().x - Int32(1)
    for offset in (16,8,4,2,1)
        v += shfl_down_sync(typemax(UInt32), v, offset)
    end
    if lane % 32 == 0
        @inbounds work[div(lane,32)+1] = v
    end
    sync_threads()
    lane >= 32 && return 0f0
    v = lane < 8 ? (@inbounds work[lane+1]) : 0f0
    for offset in (16,8,4,2,1)
        v += shfl_down_sync(typemax(UInt32), v, offset)
    end
    return v
end

function partial!(scratch, matrix, input, changed)
    !isnothing(changed) && iszero(@inbounds changed[1]) && return
    i, m = tid(), blockIdx().y
    v = i <= length(input) ? (@inbounds matrix[i,m]*input[i]) : 0f0
    total = block_sum(v)
    if threadIdx().x == 1
        @inbounds scratch[blockIdx().x,m] = total
    end
    return
end

function reduce_modes!(dest, scratch, count, changed)
    !isnothing(changed) && iszero(@inbounds changed[1]) && return
    i, m = threadIdx().x, blockIdx().x
    v = i <= count ? (@inbounds scratch[i,m]) : 0f0
    total = block_sum(v)
    if i == 1
        @inbounds dest[m] = total
    end
    return
end

function project!(dest, matrix, input, scratch, changed=nothing)
    blocks = cld(length(input),256)
    @cuda threads=256 blocks=(blocks,length(dest)) partial!(scratch, matrix, input, changed)
    @cuda threads=256 blocks=length(dest) reduce_modes!(dest, scratch, Int32(blocks), changed)
    return nothing
end

# Batch E*x, L*y and L*u without changing the pairwise FP32 tree.
# The modal estimate, measured increment and adopted command have no
# data dependency. Keep separate slices until the final reduction.
function readout_parts!(scratch, E, L, x, y, u, nx, ny)
    block, m = blockIdx().x, blockIdx().y
    signal = block <= nx
    local_block = signal ? block : block <= nx+ny ? block-nx : block-nx-ny
    i = (local_block - Int32(1))*Int32(256) + threadIdx().x
    v = 0f0
    @inbounds if signal
        i <= length(x) && (v = E[i,m]*x[i])
    elseif i <= length(y)
        v = L[i,m]*(block <= nx+ny ? y[i] : u[i])
    end
    total = block_sum(v)
    if threadIdx().x == 1
        @inbounds scratch[block,m] = total
    end
    return
end

function readout_finish!(estimate, measured, observed, scratch, nx, ny)
    i, m, group = threadIdx().x, blockIdx().x, blockIdx().y
    offset = group == 1 ? Int32(0) : group == 2 ? nx : nx+ny
    count = group == 1 ? nx : ny
    total = block_sum(i <= count ? (@inbounds scratch[offset+i,m]) : 0f0)
    if i == 1
        dest = group == 1 ? estimate : group == 2 ? measured : observed
        @inbounds dest[m] = total
    end
    return
end

function readouts!(r, x, y, u)
    length(x) == size(r.estimator,1) && length(y) == length(u) == size(r.readout,1) ||
        throw(DimensionMismatch("tracking input extent"))
    nx, ny = Int32(cld(length(x),256)), Int32(cld(length(y),256))
    m = length(r.estimate)
    @cuda threads=256 blocks=(nx+2ny,m) readout_parts!(
        r.scratch, r.estimator, r.readout, x, y, u, nx, ny)
    @cuda threads=256 blocks=(m,3) readout_finish!(
        r.estimate, r.measured, r.observed, r.scratch, nx, ny)
    return nothing
end

# Projection of the signal and the predicted command are independent
# of the inverse. Reuse the exact two-stage pairwise reductions. Only
# the first two groups of readout_parts! and readout_finish! are needed.
function predict_modes!(r, x, u)
    length(x) == size(r.estimator,1) && length(u) == size(r.readout,1) ||
        throw(DimensionMismatch("tracking input extent"))
    nx, ny = Int32(cld(length(x),256)), Int32(cld(length(u),256))
    m = length(r.estimate)
    @cuda threads=256 blocks=(Int(nx+ny),m) readout_parts!(
        r.scratch, r.estimator, r.readout, x, u, u, nx, ny)
    @cuda threads=256 blocks=(m,2) readout_finish!(
        r.estimate, r.observed, r.observed, r.scratch, nx, ny)
    @cuda threads=1 blocks=1 continuity!(r)
    return nothing
end

@inline function lift(matrix, i, a, b, scale)
    v = 0f0
    @inbounds for k in 1:length(a)
        v = fma(matrix[i,k], scale*a[k] - b[k], v)
    end
    return v
end

function replace!(y, matrix, estimate, measured, flags, conditional)
    i = tid()
    @inbounds if i <= length(y) && (!conditional || flags[1] != 0)
        y[i] += lift(matrix, i, estimate, measured, 1f0)
    end
    return
end

continuity!(r) = continuity!(r, axes(r.modes,1), eachindex(r.estimate))

# Use the prepared small geometry to expose the six independent row
# products while preserving each row's FP64 FMA order and FP32 inputs.
function continuity!(r, ::Val{Rows}, ::Val{Modes}) where {Rows,Modes}
    return continuity!(r, 1:Rows, 1:Modes)
end

@inline function continuity!(r, rows, modes)
    @inbounds begin
        lo, hi = Inf, -Inf
        for i in rows
            d = 0.0
            for j in modes
                x = (r.observed[j] + r.estimate[j]) - r.anchor[j]
                d = fma(r.modes[i,j], Float64(x), d)
            end
            lo, hi = min(lo,d), max(hi,d)
        end
        initialized = r.memory[1] != 0
        recovering = r.memory[2] != 0
        trigger = initialized && !recovering && hi-lo > r.enter
        recovering = trigger || (recovering && hi-lo >= r.exit)
        r.flags[3] = trigger
        r.next_recovery[1] = recovering
        for j in modes
            x = r.observed[j] + r.estimate[j]
            last = initialized ? r.anchor[j] : x
            if recovering
                r.estimate[j] = last - r.observed[j]
            end
            r.next_anchor[j] = recovering ? last : last + (x-last)/r.period
        end
    end
    return
end

function complement!(r, y, status)
    i = tid()
    @inbounds if i <= length(y)
        v = 0f0
        for k in eachindex(r.modal)
            v = fma(r.lift[i,k], r.modal[k], v)
        end
        r.rest[i] = y[i] - v
        if i == 1
            error2 = 0f0
            for k in eachindex(r.modal)
                error2 += (r.modal[k] - r.estimate[k])^2
            end
            if !(error2 < r.tolerance^2)
                CUDA.atomic_or!(pointer(status), Int32(16))
            end
        end
    end
    return
end

function shape!(y, r)
    i = tid()
    @inbounds if i <= length(y)
        a,b,c,d = r.neighbours[i]
        x = r.rest
        fine = (4f0*x[i] - x[a] - x[b] - x[c] - x[d])/8f0
        y[i] += (r.high/r.gain - 1f0)*fine
    end
    return
end

function integrate!(r, y, override_site, impulse, status)
    i = tid()
    @inbounds if i <= length(y)
        dy = y[i] + lift(r.lift, i, r.modal, r.measured, r.sector/r.gain)
        if i == override_site
            dy += impulse/r.gain
        end
        # Unit pole, unit anti-windup, no hidden modes.
        state = FGA._back_calculate(r.request[i], r.feedback[i], r.anti_windup_gain)
        x = FGA._closed_loop_step(state, dy, r.gain, r.pole)
        r.next_request[i] = x
        r.demand[r.row[i]] = isfinite(x) ? x : 0f0
        if !isfinite(x)
            CUDA.atomic_or!(pointer(status), Int32(32))
        end
        if abs(x) > r.stroke
            CUDA.atomic_add!(pointer(r.flags,2), Int32(1))
        end
    end
    return
end

# For a uniform gain, no spatial filter reads the complement before
# integration. Retain the diagnostic and its rejection flag.
function complement_integrate!(r, y, override_site, impulse, status)
    complement!(r, y, status)
    integrate!(r, y, override_site, impulse, status)
    return
end

function complete!(demand, bank)
    i = tid()
    @inbounds if i <= length(bank.out)
        v = 0f0
        for k in (bank.offsets[i]+1):bank.offsets[i+1]
            v = fma(bank.weights[k], demand[bank.ids[k]], v)
        end
        demand[bank.out[i]] = v
    end
    return
end

function check!(u, previous, model, status)
    i = tid()
    @inbounds if i <= length(u)
        lo, hi = FGA.pdm_slew_bounds(previous[i], -model.stroke, model.stroke, model.slew)
        if !(lo <= u[i] <= hi)
            CUDA.atomic_or!(pointer(status), Int32(64))
        end
    end
    return
end

function commit!(r, info, status, out)
    i = tid()
    n = length(r.previous)
    @inbounds begin
        if i == 1
            out[n+1] = info[3]
            out[n+2] = info[4]
            out[n+3] = r.flags[2]
            out[n+4] = r.flags[3]
            out[n+5] = info[3] > 0
            out[n+6] = status[1]
        end
        if iszero(status[1])
            if i <= n
                r.q[i], r.v[i] = r.nextq[i], r.nextv[i]
                r.current[i] = r.previous[i]
                r.previous[i] = out[i] = r.demand[i]
            end
            if i <= length(r.row)
                r.request[i] = r.next_request[i]
                r.feedback[i] = r.next_request[i] - r.demand[r.row[i]]
            end
            if i <= length(r.anchor)
                r.anchor[i] = r.next_anchor[i]
            end
            if i == 1
                r.memory[1], r.memory[2] = 1, r.next_recovery[1]
            end
        end
    end
    return
end

# Common inverse, neighbour correction and differential piston nodes belong
# to the caller's prepared graph. Capture this continuation on that stream.
function enqueue!(r, u, y, input, status, surface, result, blocks;
        override_site=0, impulse=0f0, weak=true, refresh=weak, predicted=false, packed=true,
        fused=false, recheck=true)
    # Select existing launches at capture time. The final replacement and
    # residual check always run, even if the intermediate restore is omitted.
    refresh && !weak && throw(ArgumentError("refresh requires weak-site conditioning"))
    count = cld(length(y),256)
    full = cld(length(r.previous),256)
    if weak
        @cuda threads=256 blocks=cld(length(r.weak.out),256) soften!(
            y, u, r.weak, r.stroke, r.slew, r.flags)
    end
    if predicted
        refresh && throw(ArgumentError("early continuity requires no conditional restore"))
        project!(r.measured, r.readout, y, r.scratch)
    else
        readouts!(r, input, y, u)
    end
    if refresh
        @cuda threads=256 blocks=count replace!(y, r.lift, r.estimate, r.measured, r.flags, true)
    end
    if !predicted
        if fused
            @cuda threads=1 blocks=1 continuity!(r, Val(size(r.modes,1)), Val(length(r.estimate)))
        else
            @cuda threads=1 blocks=1 continuity!(r)
        end
    end
    # Only the conditional replacement could have changed y. Reuse this
    # frame's L*y otherwise. Continuity changes the estimate alone.
    refresh && project!(r.measured, r.readout, y, r.scratch, r.flags)
    @cuda threads=256 blocks=count replace!(y, r.lift, r.estimate, r.measured, r.flags, false)
    project!(r.modal, r.readout, y, r.scratch)
    joint = fused && r.high == r.gain
    if !joint
        @cuda threads=256 blocks=count complement!(r, y, status)
    end
    if r.high != r.gain
        @cuda threads=256 blocks=count shape!(y, r)
        project!(r.measured, r.readout, y, r.scratch)
    else
        # Identity spatial gain leaves y unchanged. Use the checked L*y for
        # the sector gain in integrate!, without another reduction or copy.
        r = merge(r, (; measured=r.modal))
    end
    if joint
        @cuda threads=256 blocks=count complement_integrate!(r, y, Int32(override_site), impulse, status)
    else
        @cuda threads=256 blocks=count integrate!(r, y, Int32(override_site), impulse, status)
    end
    @cuda threads=256 blocks=cld(length(r.extra.out),256) complete!(r.demand, r.extra)
    CoupledSurface.enqueue!(surface, r.demand, r.previous, blocks; packed, recheck)
    @cuda threads=256 blocks=full check!(r.demand, r.previous, surface, status)
    @cuda threads=256 blocks=full commit!(r, surface.info, status, result)
    return nothing
end
end
