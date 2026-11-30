module ExposureMeanTests

using FilterGraphAlgorithms
using Test

import FilterGraphAlgorithms: process!, reset!

function prepare_exposure_mean(fast, slow, exposure; offset=0, extent=2, schema="test/exposure/1")
    return prepare_algorithm(ExposureMeanF32, ExposureMeanF32Configuration(; extent,
        fast_period_ns=fast, slow_period_ns=slow, exposure_ns=exposure,
        exposure_offset_ns=offset, schema))
end

exposure_tick!(output, prepared, input, n; kwargs...) =
    process!(output, prepared, input, (input=SampleMetadata(n; kwargs...),))

struct UnreadableExposureTick <: AbstractVector{Float32} end
Base.size(::UnreadableExposureTick) = (2,)
Base.getindex(::UnreadableExposureTick, ::Int) = error("tick payload was read")

@testset "Exposure mean declaration" begin
    config = ExposureMeanF32Configuration(extent=2, fast_period_ns=6, slow_period_ns=10,
        exposure_ns=5, schema="test/exposure/1")
    @test config.exposure_offset_ns == 0
    prepared = prepare_algorithm(ExposureMeanF32, config)
    @test algorithm_label(ExposureMeanF32) == "exposure-mean-f32"
    @test map(port -> (port.name, port.conditional, port.metadata_source),
        algorithm_ports(ExposureMeanF32)) == ((:input, false, nothing), (:mean, true, nothing))
    @test algorithm_format(prepared, :input).rate == (5, 3)
    @test algorithm_format(prepared, :mean).rate == (1, 1)
    for format in algorithm_formats(prepared)
        @test (format.element_type, format.shape, format.schema) ==
            (Float32, (2,), "test/exposure/1")
    end
    for periods in ((0, 5, 3), (6, 5, 3), (2, 5, 0), (2, 5, 6),
                    (1, UInt64(typemax(UInt32)) + 1, 1))
        @test_throws ArgumentError prepare_exposure_mean(periods...)
    end
    @test_throws ArgumentError prepare_exposure_mean(2, 5, 4; offset=2)
    @test_throws ArgumentError prepare_exposure_mean(2, 5, 4; extent=0)
    @test_throws ArgumentError prepare_exposure_mean(2, 5, 4; schema="bad")
    output = zeros(Float32, 2)
    @test_throws DimensionMismatch process!(output, prepared, zeros(Float32, 1))
    @test_throws ArgumentError process!(output, prepared, zeros(Float64, 2))
end

@testset "Exposure mean camera metadata" begin
    domain = ntuple(_ -> UInt8(1), 16)
    first = SampleAcquisitionIdentity(domain, 7, 0)
    restarted = SampleAcquisitionIdentity(domain, 8, 0)
    mean = SampleMetadata(42; terminal=true, discontinuity=true, timestamp_nanoseconds=30)
    tagged = exposure_mean_metadata(mean, 42, first)
    @test tagged == SampleMetadata(mean; acquisition_identity=first)
    @test exposure_mean_metadata(tagged, 42, first) === tagged
    @test exposure_mean_metadata(tagged, 42, restarted) === nothing
    @test exposure_mean_metadata(mean, 43, first) === nothing
    @test exposure_mean_metadata(SampleMetadata(mean; terminal=false), 42, first) === nothing
    @test exposure_mean_metadata(SampleMetadata(mean; corrupted=true), 42, first) === nothing
    @test exposure_mean_metadata(SampleMetadata(mean; offset=1), 42, first) === nothing
end

@testset "Exposure mean split ticks and transactional rejection" begin
    prepared = prepare_exposure_mean(3, 5, 5)
    output = fill(-10f0, 2)
    @test process!(output, prepared, ones(Float32, 2)) === ExposureMeanMetadataMissing
    @test process!(output, prepared, ones(Float32, 2),
        (input=SampleMetadata(0, 1),)) === ExposureMeanNonzeroOffset
    @test !exposure_tick!(output, prepared, Float32[1, -1], 0).complete
    @test exposure_tick!(output, prepared, Float32[3, NaN], 1;
        discontinuity=true) === ExposureMeanNonFiniteInput
    @test exposure_tick!(output, prepared, Float32[3, NaN], 1) === ExposureMeanNonFiniteInput
    @test output == fill(-10f0, 2)

    result = exposure_tick!(output, prepared, Float32[3, -3], 1;
        timestamp_nanoseconds=10, exposure_duration_nanoseconds=3,
        trigger_high=true, exposure_start=SampleExposureStart(3))
    @test result.complete && result.has_metadata
    @test result.metadata == SampleMetadata(0; terminal=true)
    @test output == Float32[1.8, -1.8]
    @test exposure_tick!(output, prepared, Float32[999, 999], 1) === ExposureMeanOutOfOrder
    @test exposure_tick!(output, prepared, Float32[999, 999], 0;
        discontinuity=true) === ExposureMeanOutOfOrder
    @test !exposure_tick!(output, prepared, Float32[5, -5], 2).complete
    @test exposure_tick!(output, prepared, Float32[7, -7], 3).metadata ==
        SampleMetadata(1; terminal=true)
    @test output == Float32[5, -5]

    reset!(prepared)
    @test exposure_tick!(output, prepared, Float32[3, NaN], 1) === ExposureMeanNonFiniteInput
    @test !exposure_tick!(output, prepared, Float32[3, -3], 1).complete
    @test !exposure_tick!(output, prepared, Float32[5, -5], 2).complete
    @test exposure_tick!(output, prepared, Float32[7, -7], 3).metadata ==
        SampleMetadata(1; terminal=true)
    @test output == Float32[5, -5]

    reset!(prepared)
    @test !exposure_tick!(output, prepared, Float32[5, -5], 2).complete
    @test !exposure_tick!(output, prepared, Float32[7, -7], 3).complete
    @test exposure_tick!(output, prepared, Float32[11, -11], 4).metadata ==
        SampleMetadata(2; terminal=true)
    @test output == Float32[9.4, -9.4]
end

@testset "Exposure mean gaps, corruption and discontinuity" begin
    prepared = prepare_exposure_mean(2, 6, 2; offset=2)
    output = zeros(Float32, 2)
    input = Float32[2, -2]
    @test !exposure_tick!(output, prepared, UnreadableExposureTick(), 0).complete
    @test exposure_tick!(output, prepared, input, 1).metadata == SampleMetadata(0; terminal=true)
    @test exposure_tick!(output, prepared, input, 4).metadata == SampleMetadata(1; terminal=true)
    @test !exposure_tick!(output, prepared, UnreadableExposureTick(), 7; corrupted=true).complete
    @test exposure_tick!(output, prepared, input, 7) === ExposureMeanOutOfOrder
    @test exposure_tick!(output, prepared, input, 10).metadata ==
        SampleMetadata(3; terminal=true, discontinuity=true)
    @test !exposure_tick!(output, prepared, UnreadableExposureTick(), 11;
        discontinuity=true).complete
    @test exposure_tick!(output, prepared, input, 13).metadata ==
        SampleMetadata(4; terminal=true, discontinuity=true)
    @test exposure_tick!(output, prepared, input, 16).metadata == SampleMetadata(5; terminal=true)

    partial = prepare_exposure_mean(2, 5, 4)
    @test !exposure_tick!(output, partial, input, 0).complete
    @test !exposure_tick!(output, partial, input, 1; discontinuity=true).complete
    @test !exposure_tick!(output, partial, input, 2).complete
    @test !exposure_tick!(output, partial, input, 3).complete
    @test exposure_tick!(output, partial, input, 4).metadata ==
        SampleMetadata(1; terminal=true, discontinuity=true)
end

@testset "Exposure mean widened clock arithmetic" begin
    highest = typemax(UInt64)
    prepared = prepare_exposure_mean(highest, highest, 1; offset=highest - 1)
    output = zeros(Float32, 2)
    input = Float32[floatmax(Float32), -floatmax(Float32)]
    @test exposure_tick!(output, prepared, input, highest).metadata ==
        SampleMetadata(highest; terminal=true)
    @test output == input
    @test exposure_tick!(output, prepared, input, 0) === ExposureMeanOutOfOrder

    unit = highest ÷ 3
    prepared = prepare_exposure_mean(2 * unit, 3 * unit, unit; offset=unit)
    for n in (highest - 1, highest)
        @test exposure_tick!(output, prepared, input, n).metadata ==
            SampleMetadata(div(big(n) * 2, 3); terminal=true)
        @test output == input
    end
end

# Independent oracle sums absolute-time intersections for each window using
# integer arithmetic, including gaps that fall in shutter-closed intervals.
@testset "Exposure mean across shutter duty cycles and phases" begin
    for slow in 1:6, fast in 1:slow, exposure in 1:slow, offset in 0:(slow-exposure)
        prepared = prepare_exposure_mean(fast, slow, exposure; offset, extent=1)
        output = Float32[-1]
        input = Float32[0]
        last = nothing
        for n in 2:24
            n % 7 == 0 && continue
            input[1] = n
            corrupted = n % 11 == 0
            result = exposure_tick!(output, prepared, input, n; corrupted)
            # At most one window ends during this tick. Check full coverage
            # by summing the overlap of all valid ticks admitted since startup.
            completions = [k for k in 0:((n + 1) * fast ÷ slow) if
                n * fast < k * slow + offset + exposure <= (n + 1) * fast]
            @test length(completions) <= 1
            expected = nothing
            for k in completions
                left = k * slow + offset
                right = left + exposure
                covered = weighted = 0
                for j in 2:n
                    (j % 7 == 0 || j % 11 == 0) && continue
                    overlap = max(0, min(right, (j + 1) * fast) - max(left, j * fast))
                    covered += overlap
                    weighted += overlap * j
                end
                if covered == exposure
                    expected = SampleMetadata(k; terminal=true,
                        discontinuity=last !== nothing && k != last + 1)
                    @test output[1] == Float32(weighted / exposure)
                    last = k
                end
            end
            @test result.complete == (expected !== nothing)
            expected === nothing || @test result.metadata == expected
        end
    end
end

function check_exposure_mean_allocations(prepared, output, input)
    reset!(prepared)
    partial = @allocated exposure_tick!(output, prepared, input, 0)
    split = @allocated exposure_tick!(output, prepared, input, 1)
    return partial, split
end

@testset "Exposure mean warmed allocation contract" begin
    prepared = prepare_exposure_mean(3, 5, 5; extent=256)
    input = ones(Float32, 256)
    output = similar(input)
    check_exposure_mean_allocations(prepared, output, input)
    @test check_exposure_mean_allocations(prepared, output, input) == (0, 0)
end

end
