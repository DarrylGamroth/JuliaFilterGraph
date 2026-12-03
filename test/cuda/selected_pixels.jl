using CUDA, FilterGraphAlgorithms, FilterGraphs, KernelAbstractions, Test
import FilterGraphAlgorithms: process!, reset!

function scc_pixel_graph(; full=false)
    mask = full ? trues(10) : Bool[true, false, true, true, false, true, true, false, true, true]
    selected = count(mask)
    text = """
    filter.graph = {
        nodes = [
            {
                type = ndarray
                name = select
                label = pixel-selection-f32
                config = {
                    image_size = [2 5]
                    mask = [$(join(mask, ' '))]
                    input_schema = pipewireao/calibrated-pixels-f32/1
                    output_schema = pipewireao/calibrated-pixels-f32/1
                }
            }
            {
                type = ndarray
                name = finite
                label = pixel-validity-f32
                config = {
                    extent = $selected
                    input_schema = pipewireao/calibrated-pixels-f32/1
                }
            }
            {
                type = ndarray
                name = chop
                label = chopped-image-difference-f32
                config = {
                    pixel_count = $selected
                    trigger_high_is_fringed = true
                    require_acquisition_identity = true
                }
            }
        ]
        links = [
            { output = "select:selected-pixels" input = "finite:input" }
            { output = "select:selected-pixels" input = "chop:image" }
            { output = "finite:validity" input = "chop:input-validity" }
        ]
        inputs = ["select:image"]
        outputs = [
            "select:selected-pixels"
            "finite:validity"
            "chop:difference"
            "chop:output-validity"
            "chop:pair-status"
        ]
    }
    """
    return mktemp() do path, io
        write(io, text)
        flush(io)
        prepare_graph(path; algorithms=(PixelSelectionF32, PixelValidityF32, ChoppedImageDifferenceF32))
    end
end

function scc_pixel_sample(sequence, kind)
    return SampleMetadata(sequence; terminal=true, chopped_image_kind=kind,
        acquisition_identity=SampleAcquisitionIdentity(ntuple(UInt8, 16), 1, sequence),
        exposure_duration_nanoseconds=10)
end

scc_pixel_buffers(graph) = map(
    format -> zeros(format.element_type, format.shape), graph.output_formats,
)
scc_pixel_bits(buffer::Vector{Float32}) = reinterpret(UInt32, buffer)
scc_pixel_bits(buffer) = buffer

function test_host_pixel_selection(device, upload)
    @testset "Host pixel selection shares captured rolling chop history" begin
        full = prepare_captured_graph(scc_pixel_graph(; full=true), device; host_pixel_selection=true)
        @test isnothing(full.executable.host_selection)
        reference = scc_pixel_graph()
        captured = prepare_captured_graph(reference, device; host_pixel_selection=true)
        @test captured.executable.host_selection !== nothing
        @test captured.input_formats == reference.input_formats
        @test captured.output_formats == reference.output_formats

        # Include a strided host view and switch placement on consecutive
        # exposures. Compare all diagnostic outputs, including NaN payloads.
        frames = reshape(Float32.(1:40), 4, 5, 2)
        frames[1, 1, 1] = reinterpret(Float32, 0x7fc0beef)
        fringed, unfringed = view(frames, 1:2:4, :, 1), view(frames, 1:2:4, :, 2)
        expected, actual = scc_pixel_buffers(reference), scc_pixel_buffers(captured)
        for (sequence, image, input, kind) in (
            (10, fringed, fringed, ChoppedImageFringed),
            (11, unfringed, upload(copy(unfringed)), ChoppedImageUnfringed),
            (11, fringed, fringed, ChoppedImageFringed), # rejected duplicate
            (12, fringed, copy(fringed), ChoppedImageFringed),
            (14, unfringed, upload(copy(unfringed)), ChoppedImageUnfringed),
            (15, fringed, fringed, ChoppedImageFringed),
        )
            metadata = (image=scc_pixel_sample(sequence, kind),)
            @test process!(actual, captured, (image=input,), metadata) ==
                process!(expected, reference, (image=image,), metadata)
            @test map(scc_pixel_bits, actual) == map(scc_pixel_bits, expected)
            @test FilterGraphs.output_metadata(captured) == FilterGraphs.output_metadata(reference)
        end

        reset!(captured)
        metadata = (image=scc_pixel_sample(16, ChoppedImageUnfringed),)
        process!(actual, captured, (image=unfringed,), metadata)
        @test only(actual.var"pair-status") == UInt8(ChoppedImagePriming)
    end
end

CUDA.functional() || error("These tests require a CUDA device")
CUDA.allowscalar(false)
test_host_pixel_selection(CUDA.device(), CUDA.CuArray)

const ALGORITHM_TESTS = joinpath(@__DIR__, "..", "..", "julia", "FilterGraphAlgorithms", "test", "gpu")
include(joinpath(ALGORITHM_TESTS, "device_catalog_regression.jl"))
include(joinpath(ALGORITHM_TESTS, "device_detector_measurements.jl"))
include(joinpath(ALGORITHM_TESTS, "resident_statistics_llowfs_chop.jl"))

function record_cuda(f)
    executable = CUDA.instantiate(CUDA.capture(f))
    return () -> CUDA.launch(executable)
end

@testset "Ordered CUDA centroid" begin
    DeviceCatalogRegression.check_ordered_centroid(CUDA.device(), CUDA.CuArray, CUDA.synchronize, record_cuda)
end

@testset "CUDA centroid uses the ordered kernel above the parallel sample limit" begin
    extension = Base.get_extension(FilterGraphAlgorithms, :FilterGraphAlgorithmsCUDAExt)
    for (count, kernel_count) in ((65_536, 3), (65_537, 1))
        prepared = prepare_algorithm(CenterOfGravityF32,
            CenterOfGravityF32Configuration(pixel_count=count, initial_coordinates=nothing))
        replace_parameter!(prepared, :coordinates, hcat(fill(2f0, count), fill(-1f0, count)))
        pixels = ones(Float32, count)
        expected = (zeros(Float32, 2), zeros(Float32, 1), Bool[false])
        @test process!(expected..., prepared, pixels) === nothing

        outputs = map(values -> CUDA.CuArray(zero(values)), expected)
        status = CUDA.zeros(Int32, 1)
        adapter = extension._prepare_center_of_gravity(
            CUDA.device(), prepared, outputs, (CUDA.CuArray(pixels),), status; ordered=false,
        )
        @test length(adapter.kernels) == kernel_count
        FilterGraphAlgorithms.enqueue!(adapter)
        CUDA.synchronize()
        @test only(Array(status)) == 0
        @test map(Array, outputs) == expected
    end
end

test_resident_llowfs_normalization(CUDA.device(), CUDA.CuArray, CUDA.synchronize, record_cuda)
