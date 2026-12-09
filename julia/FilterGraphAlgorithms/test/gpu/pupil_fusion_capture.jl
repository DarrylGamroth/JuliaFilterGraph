module PupilFusionCaptureTests

using CUDA, FilterGraphAlgorithms, Test

const FGA = FilterGraphAlgorithms
const CUDAX = Base.get_extension(FGA, :FilterGraphAlgorithmsCUDAExt)

function fixture(columns, packed)
    mask = columns == 64 ? fill(true, columns) : [i % 5 != 0 for i in 1:columns]
    prepared = prepare_algorithm(PyramidPupilImageF32, PyramidPupilImageF32Configuration(
        image_size=(4, columns), pupil_size=(1, columns),
        pupil_origins=[[row, 0] for row in 0:3], pupil_mask=mask,
    ))
    selected = count(mask)
    pixels = packed ? PermutedDimsArray(CUDA.zeros(Float32, selected, 4), (2, 1)) :
             CUDA.zeros(Float32, 4, selected)
    return FGA.prepare_capture(CompleteTransition(), CUDA.device(), prepared,
        (pixels, CUDA.zeros(Float32, 1)), (CUDA.zeros(Float32, 4, columns),),
        CUDA.zeros(Int32, 1), Int32(1))
end

function record!(adapter, ::Val{Fused}) where {Fused}
    original = adapter.mean!
    mean = CUDAX._PupilMean{Fused}(original.kernel!, original.mapping)
    return record!(adapter, () -> CUDAX._enqueue_pupil_image!(mean, adapter))
end

function record!(adapter, run)
    run()
    CUDA.synchronize()
    FGA.reset!(adapter)
    CUDA.synchronize()
    graph = CUDA.capture(run)
    return (; graph, executable=CUDA.instantiate(graph))
end

function check_unmapped_pupil!()
    columns = 1025
    adapter = fixture(columns, false)
    @test length(adapter.pupil_indices) == 4100
    @test !(adapter.mean! isa CUDAX._PupilMean)
    record = record!(adapter, () -> FGA.enqueue!(adapter))
    image = fill(4.0f0, 4, columns)
    initial = replay!(adapter, record, image, Int32(0))
    mean = Float32(length(image)) * 4.0f0 * adapter.mean_scale
    gain = inv(mean)
    @test initial.status == 0
    @test all(iszero, initial.pixels)
    @test initial.mean == reinterpret(UInt32, mean)
    @test initial.gain == initial.candidate == reinterpret(UInt32, gain)

    fill!(image, 64.0f0)
    image[1, 5] = NaN32 # Masked from reconstruction, included in the mean.
    rejected = replay!(adapter, record, image, Int32(0))
    @test rejected == merge(initial, (status=adapter.input_failure,))

    fill!(image, 2.0f0)
    recovered = replay!(adapter, record, image, Int32(0))
    mean = Float32(length(image)) * 2.0f0 * adapter.mean_scale
    @test recovered.status == 0
    @test all(==(reinterpret(UInt32, gain * 2.0f0)), recovered.pixels)
    @test recovered.mean == reinterpret(UInt32, mean)
    @test recovered.gain == recovered.candidate == reinterpret(UInt32, inv(mean))
    return nothing
end

function snapshot(adapter)
    pixels = Array(CUDAX._pupil_pixel_storage(adapter.output))
    return (
        pixels=reinterpret(UInt32, vec(pixels)),
        mean=reinterpret(UInt32, only(Array(adapter.mean_output))),
        candidate=reinterpret(UInt32, only(Array(adapter.candidate_gain))),
        gain=reinterpret(UInt32, only(Array(adapter.previous_gain))),
        status=only(Array(adapter.frame_status)),
    )
end

function replay!(adapter, record, image, status)
    copyto!(adapter.image, image)
    fill!(adapter.frame_status, status)
    CUDA.launch(record.executable)
    CUDA.synchronize()
    return snapshot(adapter)
end

function run_tests()
    @testset "fused pupil normalization preserves CUDA arithmetic and state" begin
        for columns in (7, 64, 65, 900), packed in (false, true)
            @testset "pupil width $columns, packed=$packed" begin
                fused, staged = fixture(columns, packed), fixture(columns, packed)
                @test (fused.mean! isa CUDAX._PupilMean{true}) == (columns <= 64)
                fused_capture = record!(fused, Val(true))
                staged_capture = record!(staged, Val(false))
                image = Matrix{Float32}(undef, 4, columns)

                function check_frame!(expected=Int32(0); upstream=Int32(0))
                    before = snapshot(fused)
                    actual = replay!(fused, fused_capture, image, upstream)
                    reference = replay!(staged, staged_capture, image, upstream)
                    @test actual == reference
                    @test actual.status == expected
                    if iszero(expected)
                        @test actual.gain == actual.candidate
                    else
                        @test actual.gain == before.gain
                        if expected != fused.output_failure
                            @test actual.pixels == before.pixels
                            @test actual.mean == before.mean
                            @test actual.candidate == before.candidate
                        end
                    end
                    return actual
                end

                for frame in 1:3
                    for i in eachindex(image)
                        image[i] = 1.1f0 + mod(17i + frame, 97) * 0.03125f0
                    end
                    actual = check_frame!()
                    if frame == 1
                        @test all(iszero, actual.pixels)
                    end
                end

                fill!(image, 0.0f0)
                image[1, 1:3] .= (16_777_216.0f0, 1.0f0, -16_777_216.0f0)
                @test iszero(check_frame!().mean)
                fill!(image, floatmin(Float32))
                check_frame!()
                fill!(image, 2.0f0)
                image[last(Array(fused.selected_indices))] = 64.0f0
                @test any(i -> isinf(reinterpret(Float32, i)), check_frame!(fused.output_failure).pixels)
                fill!(image, 2.0f0)
                check_frame!()

                # Logical pupil order decides which error precedes pixel normalization.
                fill!(image, 0.0f0)
                image[1, 1:3] .= (floatmax(Float32), floatmax(Float32), NaN32)
                check_frame!(fused.mean_failure)
                image[1, 1:3] .= (NaN32, floatmax(Float32), floatmax(Float32))
                check_frame!(fused.input_failure)
                check_frame!(Int32(0x301); upstream=Int32(0x301))
                fill!(image, nextfloat(0.0f0))
                check_frame!(fused.gain_failure)

                FGA.reset!(fused)
                FGA.reset!(staged)
                CUDA.synchronize()
                fill!(image, 4.0f0)
                after_reset = check_frame!()
                @test all(iszero, after_reset.pixels)
                @test reinterpret(Float32, after_reset.gain) ≈ 0.25f0 rtol=eps(Float32)
            end
        end
    end
    @testset "large pupil without a sorted load map retains gain across rejection" begin
        check_unmapped_pupil!()
    end
    return nothing
end

end
