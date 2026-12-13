const _WELCH_PSD_HEADER_WORDS = 8
const _WELCH_PSD_MAX_FFT_LENGTH = 65_536
const _WELCH_PSD_MAX_AVERAGES = 256
const _WELCH_PSD_MAX_STATE_BYTES = 256 * 1024^2
const _WELCH_PSD_MAX_DISCONTINUITIES = UInt64(1) << 53

struct WelchPsdPlan <: AbstractAlgorithmPlan
    extent::Int
    sample_rate_hz::Float64
    hop::Int
    averages::Int
    window::Vector{Float64}
    density_scale::Float64
end

function _welch_psd_plan(configuration)
    extent = configuration.extent
    extent > 0 || throw(ArgumentError("extent must be positive"))
    n = configuration.fft_length
    4 <= n <= _WELCH_PSD_MAX_FFT_LENGTH && iseven(n) ||
        throw(ArgumentError("fft_length must be even and in 4:$_WELCH_PSD_MAX_FFT_LENGTH"))
    averages = configuration.averages
    1 <= averages <= _WELCH_PSD_MAX_AVERAGES ||
        throw(ArgumentError("averages must be in 1:$_WELCH_PSD_MAX_AVERAGES"))
    fs = configuration.sample_rate_hz
    isfinite(fs) && fs > 0 || throw(ArgumentError("sample_rate_hz must be finite and positive"))

    hop = n ÷ 2
    bins = hop + 1
    # Bound history, staged sample, periodograms, spectra and transform arrays
    # before constructing any workspace or multiplying dimensions as Int.
    frame_bytes = UInt128(extent) * sizeof(Float32)
    state_bytes = frame_bytes * (n + 1) +
        UInt128(extent) * bins * (averages + 3) * sizeof(Float64) +
        2 * n * sizeof(Float64) + bins * sizeof(ComplexF64)
    state_bytes <= _WELCH_PSD_MAX_STATE_BYTES ||
        throw(ArgumentError("Welch PSD owned numeric arrays must fit 256 MiB"))

    window = [sinpi(index / n)^2 for index in 0:(n - 1)]
    density_scale = inv(sum(abs2, window)) / fs
    # Any mean-removed Float32 sample has magnitude at most 2*floatmax(Float32).
    # Bound doubled one-sided bin power and the sum of all retained estimates.
    max_power = 2 * (2.0 * n * Float64(floatmax(Float32)))^2
    density_scale > 0 && isfinite(density_scale * max_power * averages) ||
        throw(ArgumentError("sample_rate_hz is outside the representable density range"))
    return WelchPsdPlan(extent, fs, hop, averages, window, density_scale)
end

struct WelchPsdProgress
    samples::Int
    sample_head::Int
    averages_used::Int
    average_head::Int
    discontinuities::UInt64
    last_metadata::Union{Nothing,SampleMetadata}
end

WelchPsdProgress() = WelchPsdProgress(0, 1, 0, 1, 0, nothing)

mutable struct WelchPsdWorkspace{F}
    history::Matrix{Float32}
    periodograms::Matrix{Float64}
    spectrum::Vector{Float64}
    fft::F
    fft_input::Vector{Float64}
    fft_output::Vector{ComplexF64}
    candidate_sample::Vector{Float32}
    candidate_periodogram::Vector{Float64}
    candidate_spectrum::Vector{Float64}
    committed::WelchPsdProgress
    candidate::WelchPsdProgress
    candidate_sample_index::Int
    candidate_average_index::Int
    pending::Bool
end

function WelchPsdWorkspace(plan::WelchPsdPlan)
    n = length(plan.window)
    bins = plan.hop + 1
    words = plan.extent * bins
    fft_input = zeros(Float64, n)
    fft = FFTW.plan_rfft(fft_input; flags=FFTW.ESTIMATE, num_threads=1)
    return WelchPsdWorkspace(
        zeros(Float32, n, plan.extent), zeros(Float64, words, plan.averages),
        zeros(Float64, words), fft, fft_input, zeros(ComplexF64, bins),
        zeros(Float32, plan.extent), zeros(Float64, words), zeros(Float64, words),
        WelchPsdProgress(), WelchPsdProgress(), 0, 0, false,
    )
end

@inline _welch_next(index, limit) = index == limit ? 1 : index + 1

function commit!(workspace::WelchPsdWorkspace)
    workspace.pending || return workspace
    sample_index = workspace.candidate_sample_index
    if sample_index != 0
        @inbounds for channel in eachindex(workspace.candidate_sample)
            workspace.history[sample_index, channel] = workspace.candidate_sample[channel]
        end
    end
    average_index = workspace.candidate_average_index
    if average_index != 0
        periodogram = workspace.candidate_periodogram
        copyto!(workspace.periodograms, (average_index - 1) * length(periodogram) + 1,
            periodogram, 1, length(periodogram))
        workspace.spectrum, workspace.candidate_spectrum =
            workspace.candidate_spectrum, workspace.spectrum
    end
    workspace.committed = workspace.candidate
    workspace.pending = false
    return workspace
end

function discard!(workspace::WelchPsdWorkspace)
    workspace.pending = false
    return workspace
end

function reset!(workspace::WelchPsdWorkspace)
    # A fresh window and average ring overwrite every slot before reading it.
    workspace.committed = WelchPsdProgress()
    workspace.pending = false
    return workspace
end

function _welch_sample_order(previous, current)
    current === nothing && return :missing
    previous === nothing && return current.discontinuity ? :restart : :next

    before = sample_acquisition_identity(previous)
    after = sample_acquisition_identity(current)
    if before === nothing && after === nothing
        current.sequence == previous.sequence && return :stale
        current.discontinuity && return :restart
        # A header counter lacks an epoch. An unmarked decrease could be
        # either a stale arrival or the start of a newly reset counter.
        current.sequence < previous.sequence && return :regressed
        return current.sequence - previous.sequence == 1 ? :next : :restart
    elseif before === nothing || after === nothing || before.domain != after.domain
        return :restart
    end

    after.generation < before.generation && return :stale
    after.generation > before.generation && return :restart
    after.sequence <= before.sequence && return :stale
    return !current.discontinuity && after.sequence - before.sequence == 1 ? :next : :restart
end

function _welch_periodogram!(workspace, plan, sample_index)
    n = length(plan.window)
    fft_input = workspace.fft_input
    fft_output = workspace.fft_output
    bins = length(fft_output)
    @inbounds for channel in 1:plan.extent
        # The staged sample is the newest sample. When the ring wraps, the
        # slot after the staged sample contains the oldest retained sample.
        total = Float64(workspace.candidate_sample[channel])
        index = _welch_next(sample_index, n)
        for position in 1:(n - 1)
            x = Float64(workspace.history[index, channel])
            fft_input[position] = x
            total += x
            index = _welch_next(index, n)
        end
        fft_input[n] = workspace.candidate_sample[channel]
        mean = total / n
        for position in 1:n
            fft_input[position] = (fft_input[position] - mean) * plan.window[position]
        end
        mul!(fft_output, workspace.fft, fft_input)

        start = (channel - 1) * bins
        workspace.candidate_periodogram[start + 1] = abs2(fft_output[1]) * plan.density_scale
        for bin in 2:(bins - 1)
            workspace.candidate_periodogram[start + bin] =
                2 * abs2(fft_output[bin]) * plan.density_scale
        end
        workspace.candidate_periodogram[start + bins] =
            abs2(fft_output[bins]) * plan.density_scale
    end
    return nothing
end

function _welch_average!(workspace, used, replace_index, target)
    spectrum = workspace.candidate_spectrum
    copyto!(spectrum, workspace.candidate_periodogram)
    # Re-sum positive periodograms when one ages out. A subtract/add recurrence
    # can lose the remaining signal after a transient with much larger power.
    @inbounds for index in 1:used
        used == target && index == replace_index && continue
        @simd for bin in eachindex(spectrum)
            spectrum[bin] += workspace.periodograms[bin, index]
        end
    end
    @inbounds @simd for bin in eachindex(spectrum)
        spectrum[bin] /= min(used + 1, target)
    end
    return spectrum
end

function _process_welch_psd!(
    spectrum::AbstractVector{Float64}, workspace::WelchPsdWorkspace, plan::WelchPsdPlan,
    sample::AbstractVector{Float32}, metadata,
)
    n = length(plan.window)
    axes(sample) == (Base.OneTo(plan.extent),) ||
        throw(DimensionMismatch("Welch PSD sample axes must match extent"))
    axes(spectrum) == (Base.OneTo(_WELCH_PSD_HEADER_WORDS + length(workspace.spectrum)),) ||
        throw(DimensionMismatch("Welch PSD packet axes must match configured spectrum size"))

    previous = workspace.committed
    order = _welch_sample_order(previous.last_metadata, metadata)
    valid = (order === :next || order === :restart) && !metadata.corrupted && all(isfinite, sample)
    broken = !valid || order === :restart
    # A regression clears the old window and anchors the fallback counter
    # without putting that ambiguous sample in the new window.
    last_metadata = order === :missing || order === :stale ? previous.last_metadata : metadata
    discontinuities = min(previous.discontinuities + broken, _WELCH_PSD_MAX_DISCONTINUITIES)
    samples = broken ? 0 : previous.samples
    sample_head = broken ? 1 : previous.sample_head
    used = broken ? 0 : previous.averages_used
    average_head = broken ? 1 : previous.average_head
    sample_index = 0
    average_index = 0
    density = workspace.spectrum

    if valid
        samples += 1
        sample_index = sample_head
        sample_head = _welch_next(sample_head, n)
        copyto!(workspace.candidate_sample, sample)
        if samples == n
            _welch_periodogram!(workspace, plan, sample_index)
            average_index = average_head
            density = _welch_average!(workspace, used, average_index, plan.averages)
            used = min(used + 1, plan.averages)
            average_head = _welch_next(average_head, plan.averages)
        end
    end

    spectrum[1] = plan.sample_rate_hz
    spectrum[2] = n
    spectrum[3] = plan.hop
    spectrum[4] = plan.averages
    spectrum[5] = used
    spectrum[6] = samples
    spectrum[7] = discontinuities
    spectrum[8] = plan.extent
    if used == 0
        @inbounds for index in (_WELCH_PSD_HEADER_WORDS + 1):length(spectrum)
            spectrum[index] = 0.0
        end
    else
        copyto!(spectrum, _WELCH_PSD_HEADER_WORDS + 1, density, 1, length(density))
    end

    workspace.candidate = WelchPsdProgress(samples == n ? plan.hop : samples, sample_head,
        used, average_head, discontinuities, last_metadata)
    workspace.candidate_sample_index = sample_index
    workspace.candidate_average_index = average_index
    workspace.pending = true
    metadata === nothing && return nothing
    return AlgorithmProcessComplete(SampleMetadata(metadata.sequence;
        timestamp_nanoseconds=metadata.has_timestamp ? metadata.timestamp_nanoseconds : nothing,
        terminal=metadata.terminal, discontinuity=broken))
end

"""
One-sided Welch power spectral density for each channel of a complete Float32 vector.

Each window has its sample mean removed before multiplication by a periodic Hann
window. With length N and nominal sample rate fs, an unnormalized FFT power is
divided by fs times the sum of squared window weights. Only interior bins are
doubled. The hop is N÷2. Each spectrum averages up to the configured number of
consecutive periodograms. See [`WELCH_PSD_F64_V1`](@ref) for the packet layout.

Uses acquisition domain, generation and sequence when present, with consecutive
publication sequence as the fallback. Missing metadata, stale or duplicate
sequences, corrupted or nonfinite samples, forward gaps, domain or generation
changes, and marked discontinuities clear the window and retained averages.
An unmarked publication counter decrease discards that arrival and tracks its
sequence so a new contiguous run can warm up. Acquisition sequence remains
strict within a domain and generation. Reset clears the discontinuity count. Output is zero until the first complete window and holds
the latest spectrum between hops. Output metadata carries only publication
sequence, time, terminal and discontinuity for the aggregate.

The CPU workspace allocates buffers and a single-threaded FFTW plan at
preparation. Owned numerical arrays are bounded to 256 MiB.
"""
@algorithm WelchPsdF32 begin
    label = "welch-psd-f32"

    """
    Set a positive channel `extent`, `input_schema`, and the nominal acquisition
    `sample_rate_hz`. Set an even `fft_length` in 4:65536 (default 2048) and
    `averages` in 1:256 (default 8).
    """
    @configuration WelchPsdF32Configuration begin
        extent::Int => graph_rebuild
        input_schema::String => graph_rebuild
        sample_rate_hz::Float64 => construction
        (fft_length::Int = 2048) => graph_rebuild
        (averages::Int = 8) => construction
    end

    ports(configuration) = (
        input(:sample, Float32, (configuration.extent,), configuration.input_schema;
            sample=:sample_metadata),
        output(:spectrum, Float64,
            (_WELCH_PSD_HEADER_WORDS + configuration.extent * (configuration.fft_length ÷ 2 + 1),),
            WELCH_PSD_F64_V1),
    )

    prepare(configuration) = begin
        plan = _welch_psd_plan(configuration)
        (plan=plan, workspace=WelchPsdWorkspace(plan))
    end

    process!(plan, workspace) = begin
        _process_welch_psd!(spectrum, workspace, plan, sample, sample_metadata)
    end
end
