module CompactPupilTests

using CUDA, FilterGraphAlgorithms, FilterGraphs, Test

const FG = FilterGraphs
const SHAPE = (8, 11)

function pupil_graph(mode; expose=false, strategy=FG.Auto)
    outputs = ["measure:reconstruction-pixels", "measure:mean-pupil-intensity"]
    expose && push!(outputs, "calibrate:calibrated")
    # The first two pupils overlap. The mask selects only half of each region.
    description = (
        nodes=[
            (name="calibrate", label="pixel-calibration-u16-f32",
                config=(image_size=SHAPE,
                    initial_flat=Float32[1 + i / 128 for i in 1:prod(SHAPE)],
                    initial_background=fill(1f0, prod(SHAPE)))),
            (name="measure", label="pyramid-pupil-image-f32",
                config=(image_size=SHAPE, pupil_size=(2, 3),
                    pupil_origins=[[0, 0], [0, 2], [4, 0], [4, 6]],
                    pupil_mask=Bool[true, false, true, false, true, false],
                    ordered_sum=mode === :ordered, parallel_sum=mode === :parallel,
                    minimum_mean_pupil_intensity=1f0)),
        ],
        links=["calibrate:calibrated" => "measure:image"],
        inputs=["calibrate:raw"],
        outputs,
    )
    return prepare_graph(description; strategy, algorithms=(PixelCalibrationU16F32, PyramidPupilImageF32))
end

buffers(graph) = map(format -> zeros(Float32, format.shape), graph.output_formats)

function check_pupil_capture(mode)
    full = prepare_captured_graph(pupil_graph(mode; strategy=FG.Materialized),
        CUDA.device(); host_pixel_selection=true)
    @test isnothing(full.executable.host_selection)
    compact = prepare_captured_graph(pupil_graph(mode), CUDA.device();
        host_pixel_selection=true, batched_readback=true)
    selection = compact.executable.host_selection
    @test length(selection.device_pixels) == 24
    @test isnothing(compact.executable.host_inputs.raw)
    ext = Base.get_extension(FG, :FilterGraphsCUDAExt)
    @test !isnothing(compact.executable.readback) == ext._supports_batched_readback()
    expected, actual = buffers(full), buffers(compact)
    data = reshape(UInt16.(1:176), 16, 11)
    image = view(data, 1:2:16, :)
    dark = fill(UInt16(1), SHAPE)
    # A callback gathers directly from its loan. Its retained input must stay
    # intact after the caller modifies the original storage.
    scratch = (; raw=similar(dark))
    staged = FG._stage_callback_inputs!((a, b) -> copyto!.(a, b),
        compact.executable, scratch, (; raw=image))
    @test staged.raw === selection.host_pixels
    saved = copy(staged.raw)
    data .+= UInt16(1)
    @test saved == staged.raw
    for raw in (image, CUDA.CuArray(copy(image)), dark, copy(image), CUDA.CuArray(dark), image)
        before = deepcopy(actual)
        reference = FG.process!(expected, full, (; raw))
        status = FG.process!(actual, compact, (; raw))
        @test status === reference
        @test isequal(actual, expected)
        if raw === dark || (raw isa CUDA.CuArray && Array(raw) == dark)
            @test status === FilterGraphAlgorithms.PyramidPixelImageInsufficientFlux
            @test isequal(actual, before)
        else
            @test all(values(status))
        end
    end
    FG.reset!(full)
    FG.reset!(compact)
    @test FG.process!(actual, compact, (; raw=image)) === FG.process!(expected, full, (; raw=image))
    @test isequal(actual, expected)
    @test all(iszero, actual.var"reconstruction-pixels")
end

@testset "Compact calibrated pupil input and single-frame readback" begin
    for mode in (:default, :ordered, :parallel)
        check_pupil_capture(mode)
    end
    public_image = prepare_captured_graph(pupil_graph(:parallel; expose=true),
        CUDA.device(); host_pixel_selection=true)
    @test isnothing(public_image.executable.host_selection)
    resident = prepare_captured_graph(pupil_graph(:parallel), CUDA.device();
        readback=(), batched_readback=true)
    @test isnothing(resident.executable.readback)
end

end
