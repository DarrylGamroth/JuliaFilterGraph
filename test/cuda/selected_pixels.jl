using CUDA, FilterGraphAlgorithms, FilterGraphs, KernelAbstractions, Test
import FilterGraphAlgorithms: process!, reset!

include(pkgdir(FilterGraphs, "test", "support", "scc_pixels.jl"))

function scc_pixel_graph(; full=false, downstream=false)
    return mktemp() do path, io
        write(io, scc_pixel_graph_text(; full))
        flush(io)
        graph = FilterGraphs.read_graph_document(path)["filter.graph"]
        if downstream
            # The selected pixels feed a second consumer after the fused chop.
            check = copy(graph["nodes"][2])
            check["name"] = "check"
            push!(graph["nodes"], check)
            push!(graph["links"], Dict("output" => "select:selected-pixels", "input" => "check:input"))
            graph["outputs"][2] = "check:validity"
        end
        prepare_graph(graph; algorithms=(PixelSelectionF32, PixelValidityF32, ChoppedImageDifferenceF32))
    end
end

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

@testset "Full raster and private SCC intermediates" begin
    ext = Base.get_extension(FilterGraphAlgorithms, :FilterGraphAlgorithmsCUDAExt)
    device = CUDA.device()
    image = Float32[-0.0 1 2 3 4; 5 6 7 8 9]
    image[1, 3] = reinterpret(Float32, 0x7fc0beef)
    plan = PixelSelectionPlan(size(image), trues(size(image)), "image", "pixels")
    indices = ext._capture_pixel_indices(device, plan)
    @test isbits(indices) && sizeof(indices) == 8
    @test [indices[i] for i in 1:10] == [1, 3, 5, 7, 9, 2, 4, 6, 8, 10]
    plan.selected_columns[1] = 3
    @test first(Array(ext._capture_pixel_indices(device, plan))) == 5

    selected = Symbol("selected-pixels")
    for (diagnostics, downstream) in (((), false), ((selected,), false),
            ((:validity,), false), ((:validity,), true))
        reference = scc_pixel_graph(; full=true, downstream)
        ports = (diagnostics..., :difference, Symbol("output-validity"), Symbol("pair-status"))
        graph = prepare_captured_graph(reference, device; outputs=ports)
        args = graph.nodes[3].adapter.kernel.arguments
        @test (args[6] !== nothing) == (downstream || selected in ports)
        @test (args[7] !== nothing) == (!downstream && :validity in ports)
        @test args[9] isa ext.FullRaster
        expected, actual = scc_pixel_buffers(reference), scc_pixel_buffers(graph)
        for (sequence, kind) in ((1, ChoppedImageFringed), (2, ChoppedImageUnfringed),
                (2, ChoppedImageFringed), (3, ChoppedImageFringed))
            metadata = (image=scc_pixel_sample(sequence, kind),)
            input = (image=sequence == 1 ? image : fill(Float32(sequence), size(image)),)
            cpu = process!(expected, reference, input, metadata)
            gpu = process!(actual, graph, input, metadata)
            @test gpu == (cpu isa NamedTuple ? NamedTuple{ports}(cpu) : cpu)
            @test map(scc_pixel_bits, actual) == map(scc_pixel_bits, NamedTuple{ports}(expected))
        end
    end
end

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

test_resident_llowfs(CUDA.device(), CUDA.CuArray, CUDA.synchronize, record_cuda)
test_resident_llowfs_normalization(CUDA.device(), CUDA.CuArray, CUDA.synchronize, record_cuda)
test_resident_llowfs_dense(CUDA.device(), CUDA.CuArray, CUDA.synchronize, record_cuda;
    fused_readout=true)
