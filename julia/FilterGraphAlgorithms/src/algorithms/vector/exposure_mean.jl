struct ExposureMeanPlan <: AbstractAlgorithmPlan
    fast_period_ns::UInt64
    slow_period_ns::UInt64
    exposure_ns::UInt64
    exposure_offset_ns::UInt64

    function ExposureMeanPlan(fast_period_ns, slow_period_ns, exposure_ns, exposure_offset_ns)
        0 < fast_period_ns <= slow_period_ns || throw(
            ArgumentError("periods must satisfy 0 < fast_period_ns <= slow_period_ns"))
        0 < exposure_ns <= slow_period_ns || throw(
            ArgumentError("exposure_ns must be positive and fit within the slow period"))
        exposure_offset_ns <= slow_period_ns - exposure_ns || throw(
            ArgumentError("exposure_offset_ns must leave room for the exposure in the slow period"))
        return new(fast_period_ns, slow_period_ns, exposure_ns, exposure_offset_ns)
    end
end

mutable struct ExposureMeanWorkspace{S<:AbstractVector{Float64},M<:AbstractVector{Float32},B}
    integral::S
    staged_mean::M
    backend::B
    tick::Union{Nothing,UInt64}
    covered_ns::UInt64
    published::Union{Nothing,UInt64}
    discontinuity::Bool
end

ExposureMeanWorkspace(integral, staged_mean, backend) =
    ExposureMeanWorkspace(integral, staged_mean, backend, nothing, UInt64(0), nothing, false)

function reset!(workspace::ExposureMeanWorkspace)
    workspace.tick = nothing
    workspace.covered_ns = 0
    workspace.published = nothing
    workspace.discontinuity = false
    return workspace
end

# A successfully consumed tick commits locally even if its exposure is unfinished.
commit!(workspace::ExposureMeanWorkspace) = workspace
discard!(workspace::ExposureMeanWorkspace) = workspace

"""Input rejection from the exposure mean. The same tick can be retried after correction."""
@enum ExposureMeanFailure::UInt8 begin
    ExposureMeanMetadataMissing = 1
    ExposureMeanNonzeroOffset = 2
    ExposureMeanOutOfOrder = 3
    ExposureMeanNonFiniteInput = 4
end

@doc "The tick lacks the SampleMetadata needed to locate it on the shared epoch." ExposureMeanMetadataMissing
@doc "The tick must contain a whole vector with semantic offset zero." ExposureMeanNonzeroOffset
@doc "The tick duplicates or precedes the last successfully consumed tick." ExposureMeanOutOfOrder
@doc "The uncorrupted tick overlaps an exposure and contains a non-finite value." ExposureMeanNonFiniteInput

# Both endpoints are relative to the beginning of the same slow period.
@inline function _exposure_overlap(plan, start_ns, end_ns)
    left = max(start_ns, plan.exposure_offset_ns)
    right = min(end_ns, plan.exposure_offset_ns + plan.exposure_ns)
    return right > left ? right - left : UInt64(0)
end

_check_exposure_device(::Nothing, mean, input) = nothing
_finite_exposure_input(::Nothing, input) = all(isfinite, input)

@inline function _update_exposure_lane!(integral, mean, index, x, retain_weight,
        publish_weight, duration, retain_integral, publish_integral)
    if !iszero(publish_weight)
        prior = publish_integral ? @inbounds(integral[index]) : 0.0
        average = (prior + publish_weight * x) / duration
        # An average of finite Float32 samples is within these bounds. Avoid an
        # infinite result if rounding accumulated over a long exposure crosses them.
        limit = Float64(floatmax(Float32))
        @inbounds mean[index] = Float32(clamp(average, -limit, limit))
    end
    if !iszero(retain_weight)
        prior = retain_integral ? @inbounds(integral[index]) : 0.0
        @inbounds integral[index] = prior + retain_weight * x
    end
    return nothing
end

function _update_exposure_vectors!(::Nothing, integral, mean, input, retain_weight,
        publish_weight, duration, retain_integral, publish_integral)
    @simd for index in eachindex(integral, mean, input)
        x = @inbounds Float64(input[index])
        _update_exposure_lane!(integral, mean, index, x, retain_weight, publish_weight,
            duration, retain_integral, publish_integral)
    end
    return nothing
end

function _process_exposure_mean!(mean, workspace, plan, input, sample)
    sample === nothing && return ExposureMeanMetadataMissing
    iszero(sample.offset) || return ExposureMeanNonzeroOffset
    tick = sample.sequence
    previous = workspace.tick
    previous === nothing || tick > previous || return ExposureMeanOutOfOrder
    _check_exposure_device(workspace.backend, mean, input)

    continued = previous !== nothing && tick - previous == 1 && !sample.discontinuity
    window, phase = divrem(widemul(tick, plan.fast_period_ns), UInt128(plan.slow_period_ns))
    phase_ns = UInt64(phase)
    first_span = min(plan.fast_period_ns, plan.slow_period_ns - phase_ns)
    second_span = plan.fast_period_ns - first_span

    # A tick can reach at most two periods. Only start an exposure at its left
    # edge, or extend the saved contiguous prefix. Corruption supplies no coverage.
    elapsed_ns = max(phase_ns, plan.exposure_offset_ns) - plan.exposure_offset_ns
    first_ns = second_ns = UInt64(0)
    if !sample.corrupted
        first_overlap = _exposure_overlap(plan, phase_ns, phase_ns + first_span)
        second_ns = _exposure_overlap(plan, UInt64(0), second_span)
        if !iszero(first_overlap) || !iszero(second_ns)
            _finite_exposure_input(workspace.backend, input) || return ExposureMeanNonFiniteInput
        end
        if iszero(elapsed_ns) || (continued && workspace.covered_ns == elapsed_ns)
            first_ns = first_overlap
        end
    end

    first_covered = iszero(first_ns) ? UInt64(0) : elapsed_ns + first_ns
    publish_first = first_covered == plan.exposure_ns
    publish_second = second_ns == plan.exposure_ns
    publish_ns = publish_first ? first_ns : publish_second ? second_ns : UInt64(0)
    retain_ns = !iszero(second_ns) ? (publish_second ? UInt64(0) : second_ns) :
        (publish_first ? UInt64(0) : first_ns)
    retain_integral = !iszero(retain_ns) && iszero(second_ns) && !iszero(elapsed_ns)
    publish_integral = publish_first && !iszero(elapsed_ns)

    if !iszero(first_ns) || !iszero(second_ns)
        _update_exposure_vectors!(workspace.backend, workspace.integral, workspace.staged_mean,
            input, Float64(retain_ns), Float64(publish_ns), Float64(plan.exposure_ns),
            retain_integral, publish_integral)
    end

    workspace.tick = tick
    workspace.covered_ns = iszero(retain_ns) ? UInt64(0) :
        (iszero(second_ns) ? first_covered : second_ns)
    workspace.discontinuity |= sample.discontinuity
    iszero(publish_ns) && return AlgorithmProcessDeferred()

    copyto!(mean, workspace.staged_mean)
    # If the tick spills into a second period then fast < slow, so its window
    # index is strictly below UInt64_MAX and adding one is safe.
    sequence = UInt64(window) + UInt64(publish_second)
    last = workspace.published
    discontinuity = workspace.discontinuity || (last !== nothing && sequence - last != 1)
    workspace.published = sequence
    workspace.discontinuity = false
    return AlgorithmProcessComplete(SampleMetadata(sequence; terminal=true, discontinuity))
end

"""
    exposure_mean_metadata(mean_metadata, exposure_window, camera_identity)

Attach the camera's physical acquisition identity to a completed exposure mean.
The host supplies `exposure_window`, the planned shutter-window ordinal of the
camera acquisition on the same schedule as [`ExposureMeanF32`](@ref). The
camera's domain, generation and acquisition sequence come from its shutter
record. The mean retains its publication sequence and all other metadata.

Return `nothing` unless the mean is terminal, uncorrupted, starts at offset zero,
and has publication sequence `exposure_window`. A conflicting identity already
on the mean also returns `nothing`.
"""
@inline function exposure_mean_metadata(mean_metadata::SampleMetadata,
        exposure_window::Integer, camera_identity::SampleAcquisitionIdentity)
    mean_metadata.terminal && !mean_metadata.corrupted && iszero(mean_metadata.offset) &&
        mean_metadata.sequence == exposure_window || return nothing
    identity = sample_acquisition_identity(mean_metadata)
    if identity !== nothing
        return identity == camera_identity ? mean_metadata : nothing
    end
    return SampleMetadata(mean_metadata; acquisition_identity=camera_identity)
end

"""
    ExposureMeanF32

Compute the mean of a held Float32 vector over each fully covered exposure
window. Input sequence `n` denotes a held value on `[nF, (n+1)F)` on a shared
epoch, where `F = fast_period_ns`. Slow output `k` averages the window
`[kS+O, kS+O+E)`, where `S`, `O` and `E` are the slow period, exposure offset
and exposure duration. Integer overlap lengths weight a Float64 integral,
which is divided by `E` and rounded to Float32 on publication.

Missing or corrupted ticks leave intersecting exposures incomplete. An accepted
input discontinuity discards any pending prefix and marks the next publication.
Missing metadata, nonzero offsets, duplicate or regressing ticks, and nonfinite
vectors on uncorrupted overlapping ticks reject the call before changing state
or output. `reset!` clears sequence and exposure history. Output metadata carries
the planned slow window as its publication sequence, the terminal flag, and a
discontinuity flag for gaps between publications or accepted input discontinuities.
The host can attach a shutter record's identity using [`exposure_mean_metadata`](@ref).

Eager CUDA and AMDGPU preparation keeps the vectors on the selected device.
The host reads a scalar finite-validation status before adopting the tick.
"""
@algorithm ExposureMeanF32 begin
    label = "exposure-mean-f32"
    failure = ExposureMeanFailure

    """Configure the extent, shared schema, periods and shutter window in integer nanoseconds."""
    @configuration ExposureMeanF32Configuration begin
        extent::Int => graph_rebuild
        fast_period_ns::UInt64 => graph_rebuild
        slow_period_ns::UInt64 => graph_rebuild
        exposure_ns::UInt64 => construction
        (exposure_offset_ns::UInt64 = 0) => construction
        schema::String => graph_rebuild
    end

    ports(configuration) = (
        input(:input, Float32, (configuration.extent,), configuration.schema;
            sample=:tick_metadata, rate=(configuration.slow_period_ns, configuration.fast_period_ns)),
        output(:mean, Float32, (configuration.extent,), configuration.schema; publication=:conditional),
    )

    prepare(configuration) = begin
        extent = configuration.extent
        0 < extent <= div(typemax(UInt32), sizeof(Float32)) || throw(
            ArgumentError("extent must be positive and the vector byte extent must fit UInt32"))
        plan = ExposureMeanPlan(configuration.fast_period_ns, configuration.slow_period_ns,
            configuration.exposure_ns, configuration.exposure_offset_ns)
        workspace = ExposureMeanWorkspace(Vector{Float64}(undef, extent),
            Vector{Float32}(undef, extent), nothing)
        (; plan, workspace)
    end

    process!(plan, workspace) = begin
        _process_exposure_mean!(mean, workspace, plan, input, tick_metadata)
    end
end
