# One complete block screens the physical edges of a single command.
const STROKE_LANES = 256

struct BlockStrokeLimits{I,L}
    first_indices::I
    second_indices::I
    max_differences::L
    lane::Int
end

_stroke_width(::CUDA.CuDevice, count) = count >= 32 ? STROKE_LANES : 1

@inline function _stroke_limits(topology, lane, ::Val{STROKE_LANES})
    return BlockStrokeLimits(topology.first_indices, topology.second_indices,
        topology.max_differences, Int(lane))
end

@inline function _stroke_minimum(value::Float64, lane)
    for step in (16, 8, 4, 2, 1)
        value = min(value, CUDA.shfl_xor_sync(CUDA.FULL_MASK, value, step))
    end
    minima = CUDA.CuStaticSharedArray(Float64, STROKE_LANES ÷ 32)
    if (lane - 1) % 32 == 0
        @inbounds minima[(lane - 1) ÷ 32 + 1] = value
    end
    CUDA.sync_threads()
    @inbounds for i in eachindex(minima)
        value = min(value, minima[i])
    end
    CUDA.sync_threads()
    return value
end

@inline function _stroke_edge(plan, requested, edge, mode)
    @inbounds begin
        first = _dm_widen(requested[plan.first_indices[edge]], mode)
        second = _dm_widen(requested[plan.second_indices[edge]], mode)
        limit = _dm_widen(plan.max_differences[edge], mode)
    end
    return first, second, limit
end

function FilterGraphAlgorithms._initial_stroke_gain(
    plan::BlockStrokeLimits, requested, mode,
)
    # Keep the smallest two distinct ratios and an edge attaining the first.
    ratio = higher = 1.0
    limiting_difference = limiting_bound = 0.0
    needs_correction = false
    for edge in plan.lane:STROKE_LANES:length(plan.max_differences)
        first, second, limit = _stroke_edge(plan, requested, edge, mode)
        difference = abs(first - second)
        if difference > limit
            candidate = iszero(limit) ? 0.0 : limit / difference
            if candidate < ratio
                higher, ratio = ratio, candidate
                limiting_difference, limiting_bound = difference, limit
            elseif candidate > ratio
                higher = min(higher, candidate)
            end
        elseif difference == limit
            needs_correction |= FilterGraphAlgorithms._inter_actuator_difference_exceeds(
                first, second, limit)
        end
    end
    gain = _stroke_minimum(ratio, plan.lane)
    iszero(gain) && return (0.0, false)
    gain == 1.0 && return (gain, CUDA.sync_threads_or(needs_correction))

    # An ordered update cannot increase gain. If the smallest attainable
    # higher gain binds here, every larger gain also selects the minimum.
    # A rounded product at equality can instead preserve the higher gain.
    incoming = _stroke_minimum(ratio == gain ? higher : ratio, plan.lane)
    binds = ratio == gain && limiting_difference * incoming > limiting_bound
    CUDA.sync_threads_or(binds) && return (gain, false)
    return FilterGraphAlgorithms._ordered_stroke_gain(plan, requested, mode)
end

@inline function FilterGraphAlgorithms._stroke_refinement_range(
    plan::BlockStrokeLimits, requested, start, gain, mode,
)
    count = length(plan.max_differences)
    edge = start + plan.lane - 1
    exceeds = false
    if edge <= count
        first, second, limit = _stroke_edge(plan, requested, edge, mode)
        a = _dm_widen(_inter_actuator_product(first, gain, mode), mode)
        b = _dm_widen(_inter_actuator_product(second, gain, mode), mode)
        exceeds = FilterGraphAlgorithms._inter_actuator_difference_exceeds(a, b, limit)
    end
    if !CUDA.sync_threads_or(exceeds)
        stop = min(count, start + STROKE_LANES - 1)
        return (stop + 1):stop
    end
    # Only the first violation is valid once a correction changes the gain.
    lane = Int(_stroke_minimum(exceeds ? Float64(plan.lane) : Inf, plan.lane))
    first_edge = start + lane - 1
    return first_edge:first_edge
end
