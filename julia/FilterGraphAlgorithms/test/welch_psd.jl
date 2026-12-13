module WelchPsdTests

using FilterGraphAlgorithms
using Test

import FilterGraphAlgorithms: discard!, process!, reset!

const RATE = 1024.0
const INPUT_SCHEMA = "test.signed-f32/1"

function prepare_welch(; extent=2, fft_length=32, averages=2, sample_rate_hz=RATE)
    return prepare_algorithm(WelchPsdF32, WelchPsdF32Configuration(;
        extent, fft_length, averages, sample_rate_hz, input_schema=INPUT_SCHEMA))
end

function reference_periodogram(samples)
    n = length(samples)
    weights = [0.5 - 0.5 * cospi(2k / n) for k in 0:(n - 1)]
    mean = sum(Float64, samples) / n
    windowed = weights .* (samples .- mean)
    return map(0:(n ÷ 2)) do bin
        power = abs2(sum(windowed[k + 1] * cispi(-2bin * k / n) for k in 0:(n - 1)))
        return (bin in (0, n ÷ 2) ? power : 2power) / (RATE * sum(abs2, weights))
    end
end

@testset "Welch schema, defaults and bounded configuration" begin
    @test WelchPsdF32 in algorithms()
    @test algorithm_label(WelchPsdF32) == "welch-psd-f32"
    @test WELCH_PSD_F64_V1 == "pipewireao/welch-psd-f64/1"
    @test FilterGraphAlgorithms.schema_element_type(WELCH_PSD_F64_V1) === Float64
    defaults = WelchPsdF32Configuration(;
        extent=2, input_schema=INPUT_SCHEMA, sample_rate_hz=RATE)
    @test defaults.fft_length == 2048
    @test defaults.averages == 8
    for overrides in (
        (; extent=0), (; extent=typemax(Int)),
        (; fft_length=2), (; fft_length=9), (; fft_length=65_538),
        (; averages=0), (; averages=257),
        (; sample_rate_hz=Inf), (; sample_rate_hz=NaN), (; sample_rate_hz=0.0),
        (; sample_rate_hz=-1.0), (; sample_rate_hz=nextfloat(0.0)),
        (; extent=65_536, fft_length=2048, averages=8),
    )
        @test_throws ArgumentError prepare_welch(; overrides...)
    end
end

@testset "Welch density, frequency bins, signed inputs and endpoint scaling" begin
    n = 64
    bins = n ÷ 2 + 1
    prepared = prepare_welch(; extent=3, fft_length=n, averages=1)
    output = zeros(8 + 3bins)
    samples = zeros(Float32, n, 3)
    for k in 0:(n - 1)
        samples[k + 1, 1] = 13 + 3cospi(2 * 7 * k / n)
        samples[k + 1, 2] = -21 + 4cospi(k)
        samples[k + 1, 3] = 2cospi(2k / n)
        input = @view samples[k + 1, :]
        process!(output, prepared, input, (sample=SampleMetadata(k),))
        @test output[1:8] == [RATE, n, n ÷ 2, 1, Int(k == n - 1), k + 1, 0, 3]
        k == n - 1 || @test all(iszero, @view(output[9:end]))
    end
    spectra = reshape(output[9:end], bins, 3)
    for channel in 1:3
        @test spectra[:, channel] ≈ reference_periodogram(samples[:, channel]) atol=1e-15
    end
    @test argmax(spectra[:, 1]) - 1 == 7
    @test sum(spectra[:, 1]) * RATE / n ≈ 3^2 / 2 rtol=1e-6
    @test argmax(spectra[:, 2]) == bins
    @test sum(spectra[:, 2]) * RATE / n ≈ 4^2
    @test spectra[1, 3] ≈ 2n / (3RATE) rtol=1e-6
end

@testset "Welch overlap, running average and periodogram eviction" begin
    n = 30
    hop = n ÷ 2
    bins = hop + 1
    prepared = prepare_welch(; extent=1, fft_length=n, averages=2)
    output = zeros(8 + bins)
    input = zeros(Float32, 1)
    samples = [Float32((1 + k ÷ hop) * cospi(2 * 3 * k / n)) for k in 0:(3n - 1)]
    estimates = Vector{Float64}[]
    for (sequence, value) in enumerate(samples)
        input[1] = value
        process!(output, prepared, input, (sample=SampleMetadata(sequence),))
        if sequence >= n && (sequence - n) % hop == 0
            push!(estimates, reference_periodogram(samples[(sequence - n + 1):sequence]))
        end
        if !isempty(estimates)
            used = min(length(estimates), 2)
            expected = sum(estimates[(end - used + 1):end]) / used
            phase = mod(sequence - n, hop)
            collected = phase == 0 ? n : hop + phase
            @test output[5:6] == [used, collected]
            @test output[9:end] ≈ expected atol=1e-15
        end
    end
end

@testset "Welch continuity, identity precedence, invalid samples and reset" begin
    n = 8
    prepared = prepare_welch(; extent=1, fft_length=n)
    output = zeros(8 + n ÷ 2 + 1)
    domain = ntuple(_ -> 0x01, 16)
    physical(sequence; generation=1, publication=100sequence) = SampleMetadata(publication;
        acquisition_identity=SampleAcquisitionIdentity(domain, generation, sequence))
    tick!(sample, metadata) = process!(output, prepared, Float32[sample], (; sample=metadata))

    for k in 1:n
        result = tick!((-1)^k, physical(k))
        @test result.metadata == SampleMetadata(100k)
    end
    @test output[5:7] == [1, n, 0]
    @test any(>(0), @view(output[9:end]))

    # A repeated acquisition is invalid even if it has a fresh Header sequence.
    @test tick!(1, physical(n; publication=100n + 1)).metadata.discontinuity
    @test output[5:7] == [0, 0, 1]
    @test all(iszero, @view(output[9:end]))
    tick!(1, physical(n + 1))
    @test output[5:7] == [0, 1, 1]
    tick!(-1, physical(n + 3))
    @test output[5:7] == [0, 1, 2]
    tick!(1, physical(1; generation=2))
    @test output[5:7] == [0, 1, 3]
    tick!(1, physical(n + 4))
    @test output[5:7] == [0, 0, 4]
    tick!(-1, physical(2; generation=2))
    @test output[5:7] == [0, 1, 4]

    for (sample, metadata, expected) in (
        (1, SampleMetadata(700), [0, 1, 5]),
        (1, SampleMetadata(701), [0, 2, 5]),
        (1, nothing, [0, 0, 6]),
        (1, SampleMetadata(702), [0, 1, 6]),
        (1, SampleMetadata(703; corrupted=true), [0, 0, 7]),
        (1, SampleMetadata(703), [0, 0, 8]),
        (1, SampleMetadata(704), [0, 1, 8]),
        (NaN, SampleMetadata(705), [0, 0, 9]),
        (1, SampleMetadata(706), [0, 1, 9]),
        (Inf, SampleMetadata(707), [0, 0, 10]),
        (1, SampleMetadata(9; discontinuity=true), [0, 1, 11]),
        (1, SampleMetadata(10), [0, 2, 11]),
    )
        tick!(sample, metadata)
        @test output[5:7] == expected
        @test all(iszero, @view(output[9:end]))
    end
    @test reset!(prepared) === prepared
    tick!(1, SampleMetadata(1))
    @test output[5:7] == [0, 1, 0]
end

@testset "Welch discontinuity count remains an exact Float64 integer" begin
    prepared = prepare_welch(; extent=1, fft_length=8)
    limit = UInt64(1) << 53
    prepared.workspace.committed = FilterGraphAlgorithms.WelchPsdProgress(
        0, 1, 0, 1, limit - 1, nothing)
    output = zeros(13)
    input = zeros(Float32, 1)
    for _ in 1:2
        process!(output, prepared, input)
        @test UInt64(output[7]) == prepared.workspace.committed.discontinuities == limit
    end
    reset!(prepared)
    process!(output, prepared, input, (sample=SampleMetadata(1),))
    @test iszero(output[7])
end

function allocation_bytes(output, prepared, input, metadata)
    return @allocated process!(output, prepared, input, metadata)
end

@testset "Welch staged adoption and warmed processing" begin
    n = 8
    prepared = prepare_welch(; extent=1, fft_length=n)
    output = zeros(8 + n ÷ 2 + 1)
    input = Float32[1]
    for sequence in 1:(n - 1)
        process!(output, prepared, input, (sample=SampleMetadata(sequence),))
    end
    admitted = FilterGraphAlgorithms._admitted_sample_metadata(SampleMetadata(n))
    FilterGraphAlgorithms._process_admitted!(output, prepared, Float32[-9], admitted)
    @test output[5:6] == [1, n]
    @test any(>(0), @view(output[9:end]))
    discard!(prepared.workspace)
    process!(output, prepared, input, (sample=SampleMetadata(n),))
    @test output[5:6] == [1, n]
    @test all(iszero, @view(output[9:end]))

    for sequence in (n + 1):(n + 2 * (n ÷ 2))
        metadata = (sample=SampleMetadata(sequence),)
        @test allocation_bytes(output, prepared, input, metadata) == 0
    end
    @test output[5:7] == [2, n, 0]
end

end
