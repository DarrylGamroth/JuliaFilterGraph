module PupilLayoutCaptureTests

using CUDA, FilterGraphAlgorithms, FilterGraphs, Test
import FilterGraphAlgorithms: process!, reset!, prepare_capture, enqueue!, complete!

const FGA = FilterGraphAlgorithms
const CUDAX = Base.get_extension(FGA, :FilterGraphAlgorithmsCUDAExt)
const Fixtures = parentmodule(@__MODULE__)

"""Prepare the same masked pupil/reconstruction chain in either physical layout."""
function layout_case(matrix; pupil_major=false)
    image = CUDA.fill(1.0f0, 6, 8)
    pixels = pupil_major ? PermutedDimsArray(CUDA.zeros(Float32, 3, 4), (2, 1)) : CUDA.zeros(Float32, 4, 3)
    mean, status, reconstructed = CUDA.zeros(Float32, 1), CUDA.zeros(Int32, 1), CUDA.zeros(Float32, size(matrix, 1))
    pupil = prepare_capture(CompleteTransition(), CUDA.device(), Fixtures._prepared_captured_pupil_image(),
        (pixels, mean), (image,), status, Int32(1))
    reconstructor = prepare_capture(CompleteTransition(), CUDA.device(), Fixtures._prepared_captured_pupil_reconstructor(matrix),
        (reconstructed,), (pixels,), status, Int32(2))
    return (; image, pixels, mean, status, reconstructed, pupil, reconstructor)
end

function step!(case)
    fill!(case.status, Int32(0))
    enqueue!(case.pupil)
    enqueue!(case.reconstructor)
    return nothing
end

"""Warm, reset, and record the exact direct-adapter sequence before replay."""
function record!(case)
    step!(case)
    CUDA.synchronize()
    reset!(case.pupil)
    reset!(case.reconstructor)
    CUDA.synchronize()
    graph = CUDA.capture(() -> step!(case))
    return (; graph, executable=CUDA.instantiate(graph))
end

function replay!(case, recorded, image)
    copyto!(case.image, image)
    CUDA.launch(recorded.executable)
    CUDA.synchronize()
    return only(Array(case.status))
end

logical_pixels(case) = case.pixels isa CUDA.CuArray ? Array(case.pixels) : permutedims(Array(parent(case.pixels)))
bits(array) = collect(reinterpret(UInt32, vec(array)))
frame_bytes(output, owner, inputs) = @allocated process!(output, owner, inputs)

@testset "CUDA pupil-major layout preserves captured arithmetic and gain history" begin
    matrix = reshape(Float32.(1:36) ./ 32.0f0, 3, 12)
    dense = layout_case(matrix)
    major = layout_case(matrix; pupil_major=true)
    @test size(major.pixels) == (4, 3)
    @test size(parent(major.pixels)) == (3, 4)
    @test CUDAX._pupil_mightalias(major.pixels, parent(major.pixels))
    @test CUDAX._pupil_mightalias(major.reconstructor.ordered_input, major.pixels)
    @test FilterGraphs._captured_mightalias(major.pixels, parent(major.pixels))
    @test FilterGraphs._captured_mightalias(major.reconstructor.ordered_input, major.pixels)
    @test !FilterGraphs._captured_safe_overlap(
        major.reconstructor, (major.reconstructor.ordered_input,), (major.pixels,))
    overlapping = Fixtures._prepared_captured_pupil_reconstructor(ones(Float32, 12, 12))
    @test_throws ArgumentError prepare_capture(CompleteTransition(), CUDA.device(), overlapping,
        (reshape(parent(major.pixels), 12),), (major.pixels,), major.status, Int32(2))
    @test_throws MethodError CUDAX._require_capture_array(
        "unqualified wrapper", major.pixels, CUDA.device())
    @test major.pupil.output === major.reconstructor.input === major.pixels
    @test pointer(major.reconstructor.ordered_input) == pointer(parent(major.pixels))
    @test major.reconstructor.order! isa CUDAX._PupilMajorOrder
    @test !(dense.reconstructor.order! isa CUDAX._PupilMajorOrder)
    @test bits(Array(dense.reconstructor.projection.matrix)) == bits(Array(major.reconstructor.projection.matrix))
    records = (record!(dense), record!(major))
    addresses = (pointer(parent(major.pixels)), pointer(major.pupil.previous_gain))
    image = reshape(Float32.(1:48), 6, 8)
    for sequence in 1:4
        image .= reshape(Float32.(1:48), 6, 8) .* Float32(sequence) .+ Float32(sequence - 1)
        @test replay!(dense, records[1], image) == replay!(major, records[2], image) == 0
        @test bits(logical_pixels(dense)) == bits(logical_pixels(major))
        @test bits(Array(parent(major.pixels))) == bits(permutedims(Array(dense.pixels)))
        @test bits(Array(dense.reconstructed)) == bits(Array(major.reconstructed))
        @test Array(dense.mean) == Array(major.mean)
        @test Array(dense.pupil.previous_gain) == Array(major.pupil.previous_gain)
        if sequence == 1
            @test all(iszero, logical_pixels(major))
        end
    end
    image[3, 4] = NaN32 # Detector border outside all four pupils is ignored.
    @test replay!(dense, records[1], image) == replay!(major, records[2], image) == 0
    @test bits(Array(dense.reconstructed)) == bits(Array(major.reconstructed))
    retained_gain = only(Array(major.pupil.previous_gain))
    image[1, 2] = NaN32 # Mask-excluded samples still participate in the full mean.
    for (case, record) in zip((dense, major), records)
        status = replay!(case, record, image)
        @test complete!(case.pupil, status) === PyramidPixelImageNonFiniteInput
        @test only(Array(case.pupil.previous_gain)) == retained_gain
    end
    for input_first in (false, true)
        fill!(image, 0.0f0)
        image[1, 1] = input_first ? NaN32 : floatmax(Float32)
        image[1, 2] = floatmax(Float32)
        image[1, 3] = input_first ? floatmax(Float32) : NaN32
        expected = input_first ? PyramidPixelImageNonFiniteInput : PyramidPixelImageNonFiniteMean
        for (case, record) in zip((dense, major), records)
            @test complete!(case.pupil, replay!(case, record, image)) === expected
            @test only(Array(case.pupil.previous_gain)) == retained_gain
        end
    end
    fill!(image, 4.0f0)
    @test replay!(dense, records[1], image) == replay!(major, records[2], image) == 0
    @test bits(Array(dense.reconstructed)) == bits(Array(major.reconstructed))
    for (case, record) in zip((dense, major), records)
        reset!(case.pupil)
        reset!(case.reconstructor)
        CUDA.synchronize()
        @test replay!(case, record, image) == 0
        @test all(iszero, logical_pixels(case))
        @test only(Array(case.pupil.previous_gain)) == 0.25f0
    end
    @test addresses == (pointer(parent(major.pixels)), pointer(major.pupil.previous_gain))
end

"""Prepare the complete pupil graph with optional pixel export and feedback input."""
function pupil_graph(; public_pixels=false, feedback_input=false, fanout=false, coefficient=0.25f0)
    text = replace(Fixtures.CAPTURED_PYRAMID_PUPIL_GRAPH_TEXT, "3.0e38" => string(coefficient))
    if public_pixels
        text = replace(text, "{ name = reconstructed endpoint = \"reconstruct:output\" } ]" =>
            "{ name = reconstructed endpoint = \"reconstruct:output\" } \"measure:reconstruction-pixels\" \"measure:mean-pupil-intensity\" ]")
    end
    if feedback_input
        text = replace(text, "    ]\n    links = [" => """
                {
                    type = ndarray
                    name = delay
                    label = dense-vector-reconstructor-f32
                    config = {
                        output_count = 1
                        input_count = 8
                        input_schema = pipewireao/pyramid-reconstruction-pixels-f32/1
                        reconstructor_schema = pipewireao/pwfs-reconstructor-f32/1
                        initial_reconstructor = null
                        output_schema = org.example.ao.pupil-reconstruction/1
                    }
                }
            ]
            links = [
            """,
            "inputs = [ \"measure:image\" ]" => """
                inputs = [ "measure:image"
                    { name = previous_pixels endpoint = "delay:ordered-input" } ]
                """)
    end
    if fanout
        graph = FilterGraphs._parse_spa_json(text)["filter.graph"]
        secondary = deepcopy(graph["nodes"][2])
        secondary["name"] = "secondary"
        push!(graph["nodes"], secondary)
        push!(graph["links"], Dict("output" => "measure:reconstruction-pixels",
            "input" => "secondary:ordered-input"))
        push!(graph["outputs"], Dict("name" => "secondary-result",
            "endpoint" => "secondary:output"))
        return FilterGraphs._prepare_graph(FilterGraphs._graph_spec(graph);
            algorithms=(PyramidPupilImageF32, DenseVectorReconstructorF32))
    end
    return mktemp() do path, io
        write(io, text)
        flush(io)
        prepare_graph(path; algorithms=(PyramidPupilImageF32, DenseVectorReconstructorF32))
    end
end

@testset "CUDA internal pupil layout preserves exported pixels, metadata and allocation" begin
    source = pupil_graph()
    internal = prepare_captured_graph(source, CUDA.device())
    public_source = pupil_graph(; public_pixels=true)
    exported = prepare_captured_graph(public_source, CUDA.device())
    cpu = pupil_graph(; public_pixels=true)
    pupil, reconstructor = internal.nodes[1].adapter, internal.nodes[2].adapter
    image_alias = CUDA.zeros(Float32, 2, 4)
    @test_throws ArgumentError prepare_capture(CompleteTransition(), CUDA.device(), source.nodes[1].prepared,
        (PermutedDimsArray(image_alias, (2, 1)), CUDA.zeros(Float32, 1)),
        (image_alias,), CUDA.zeros(Int32, 1), Int32(1))
    @test pupil.output isa CUDAX._PupilMajorPixels
    @test reconstructor.input === pupil.output
    @test pointer(reconstructor.ordered_input) == pointer(parent(pupil.output))
    @test reconstructor.order! isa CUDAX._PupilMajorOrder
    public_pupil, public_reconstructor = exported.nodes[1].adapter, exported.nodes[2].adapter
    @test public_pupil.output isa CUDA.CuArray{Float32,2}
    @test exported.device_outputs.var"reconstruction-pixels" === public_pupil.output
    @test public_reconstructor.input === public_pupil.output
    @test public_reconstructor.order! isa CUDAX._PupilMajorOrder
    @test public_pupil.mean!.ordered_pixels === public_reconstructor.ordered_input
    @test !Base.mightalias(public_pupil.output, public_reconstructor.ordered_input)
    expected = map(format -> zeros(format.element_type, format.shape), cpu.output_formats)
    actual = map(copy, expected)
    output = (reconstructed=zeros(Float32, 1),)
    image = reshape(Float32.(1:8), 2, 4)
    inputs = (image=image,)
    for sequence in 1:3
        image .= reshape(Float32.(1:8), 2, 4) .* Float32(sequence)
        metadata = SampleMetadata(sequence)
        @test process!(actual, exported, inputs, (image=metadata,)) == process!(expected, cpu, inputs, (image=metadata,))
        @test process!(output, internal, inputs, (image=metadata,)) == (reconstructed=true,)
        @test bits(output.reconstructed) == bits(actual.reconstructed)
        @test actual.var"reconstruction-pixels" ≈ expected.var"reconstruction-pixels" rtol=8eps(Float32)
        @test bits(Array(public_reconstructor.ordered_input)) ==
              bits(permutedims(actual.var"reconstruction-pixels"))
        @test actual.var"mean-pupil-intensity" ≈ expected.var"mean-pupil-intensity" rtol=8eps(Float32)
        @test all(value -> value === metadata, values(FilterGraphs.output_metadata(exported)))
        @test FilterGraphs.output_metadata(internal) == (reconstructed=metadata,)
    end
    process!(output, internal, inputs)
    @test frame_bytes(output, internal, inputs) == 0
    retained = parent(pupil.output)
    @test reset!(internal) === internal
    @test parent(pupil.output) === retained
    @test process!(output, internal, inputs) == (reconstructed=true,)
    @test all(iszero, output.reconstructed)

    pixels = Symbol("reconstruction-pixels")
    destination = similar(actual[pixels])
    snapshot = FilterGraphs.prepare_output_snapshot(exported, pixels, destination)
    try
        prior = copy(actual[pixels])
        @test FilterGraphs.try_snapshot!(snapshot)
        image .*= 2.0f0
        @test all(values(process!(actual, exported, inputs)))
        @test actual[pixels] != prior
        @test timedwait(() -> FilterGraphs.snapshot_ready(snapshot), 5.0) === :ok
        @test bits(destination) == bits(prior)
        saved = copy(actual[pixels])
        image[1, 1] = NaN32
        @test process!(actual, exported, inputs) === PyramidPixelImageNonFiniteInput
        @test !FilterGraphs.try_snapshot!(snapshot)
        @test bits(actual[pixels]) == bits(saved)
        @test bits(Array(public_reconstructor.ordered_input)) == bits(permutedims(saved))
    finally
        close(snapshot)
    end

    # A second real reconstructor consumer prevents the private-layout rewrite.
    nodes = (exported.nodes..., exported.nodes[2])
    routes = (public_source.input_routes..., public_source.input_routes[2])
    originals = ((exported.nodes[1].adapter.output, exported.nodes[1].adapter.mean_output),
        (exported.nodes[2].adapter.output,), (CUDA.zeros(Float32, 1),))
    planned = FilterGraphs._prepare_captured_layouts(CUDA.device(), nodes,
        routes, (), originals)
    @test planned[1][1] === originals[1][1]
    @test planned[1][1] isa CUDA.CuArray

    fanout = prepare_captured_graph(pupil_graph(; public_pixels=true, fanout=true), CUDA.device())
    @test fanout.nodes[1].adapter.mean!.ordered_pixels === nothing
    @test all(node -> !(node.adapter.order! isa CUDAX._PupilMajorOrder), fanout.nodes[2:3])
    fanout_output = map(format -> zeros(format.element_type, format.shape), fanout.output_formats)
    fanout_inputs = (image=reshape(Float32.(1:8), 2, 4),)
    for _ in 1:2
        @test all(values(process!(fanout_output, fanout, fanout_inputs)))
        @test bits(fanout_output.reconstructed) == bits(fanout_output.var"secondary-result")
    end
end

@testset "CUDA public dual-output overflow and recovery" begin
    for (rejection, coefficient, seed, overflow, recovery, retained_gain) in (
        (PyramidPixelImageNonFiniteOutput, 0.25f0,
            floatmin(Float32), 8.0f0, 2.0f0, inv(floatmin(Float32))),
        (DenseReconstructionNonFiniteOutput, 3.0f38, 1.0f0, 2.0f0, 0.5f0, 0.5f0),
    )
        @testset "$rejection" begin
            cpu = pupil_graph(; public_pixels=true, coefficient)
            gpu = prepare_captured_graph(pupil_graph(; public_pixels=true, coefficient), CUDA.device())
            pupil, reconstructor = gpu.nodes[1].adapter, gpu.nodes[2].adapter
            @test pupil.mean!.ordered_pixels === reconstructor.ordered_input
            expected = map(format -> zeros(format.element_type, format.shape), cpu.output_formats)
            actual = map(copy, expected)
            published = map(_ -> true, actual)
            calls = Ref(0)
            function consume(device_outputs)
                calls[] += 1
                foreach((host, device) -> copyto!(host, Array(device)), actual, device_outputs)
                return nothing
            end
            for (i, device) in enumerate((false, true))
                reset!(cpu)
                reset!(gpu)
                calls[] = 0
                seed_input = (image=fill(seed, 2, 4),)
                seed_metadata = (image=SampleMetadata(3i - 2),)
                @test process!(expected, cpu, seed_input, seed_metadata) === published
                @test process!(actual, gpu, seed_input, seed_metadata) === published
                @test actual == expected
                prior = map(copy, actual)
                prior_metadata = FilterGraphs.output_metadata(gpu)
                @test all(==(seed_metadata.image), prior_metadata)

                reject_input = (image=fill(overflow, 2, 4),)
                reject_metadata = (image=SampleMetadata(3i - 1),)
                @test process!(expected, cpu, reject_input, reject_metadata) === rejection
                result = device ? process_device!(consume, gpu, reject_input, reject_metadata) :
                         process!(actual, gpu, reject_input, reject_metadata)
                @test result === rejection
                @test calls[] == 0
                @test actual == prior
                @test FilterGraphs.output_metadata(gpu) == prior_metadata
                @test only(Array(pupil.previous_gain)) == retained_gain
                @test pyramid_normalization_gain(cpu.nodes[1].prepared.workspace) == retained_gain
                staged_pixels = Array(pupil.output)
                @test bits(Array(reconstructor.ordered_input)) == bits(permutedims(staged_pixels))
                if rejection === PyramidPixelImageNonFiniteOutput
                    @test all(isinf, staged_pixels)
                else
                    @test all(==(2.0f0), staged_pixels)
                end

                recover_input = (image=fill(recovery, 2, 4),)
                recover_metadata = (image=SampleMetadata(3i),)
                @test process!(expected, cpu, recover_input, recover_metadata) === published
                result = device ? process_device!(consume, gpu, recover_input, recover_metadata) :
                         process!(actual, gpu, recover_input, recover_metadata)
                @test result === published
                @test calls[] == Int(device)
                @test actual == expected
                normalized = recovery * retained_gain
                @test all(==(normalized), actual.var"reconstruction-pixels")
                @test only(actual.reconstructed) == coefficient * normalized
                @test all(==(recover_metadata.image), FilterGraphs.output_metadata(gpu))
            end
        end
    end
end

@testset "CUDA pupil layout protects selected device outputs and hidden feedback sources" begin
    source = pupil_graph(; public_pixels=true)
    pixels = Symbol("reconstruction-pixels")
    internal = prepare_captured_graph(source, CUDA.device(); outputs=(:reconstructed,))
    @test internal.nodes[1].adapter.output isa CUDAX._PupilMajorPixels
    @test internal.nodes[2].adapter.order! isa CUDAX._PupilMajorOrder

    device_only = prepare_captured_graph(source, CUDA.device();
        outputs=(:reconstructed, pixels), readback=(:reconstructed,))
    @test keys(device_only.device_outputs) == (:reconstructed, pixels)
    @test keys(device_only.host_outputs) == (:reconstructed,)
    @test device_only.nodes[1].adapter.output isa CUDA.CuArray
    @test device_only.device_outputs[pixels] === device_only.nodes[1].adapter.output
    @test device_only.nodes[1].adapter.mean!.ordered_pixels === device_only.nodes[2].adapter.ordered_input

    feedback_source = pupil_graph(; public_pixels=true, feedback_input=true)
    feedback = prepare_captured_graph(feedback_source, CUDA.device();
        outputs=(:reconstructed,), feedback=(previous_pixels=pixels,))
    @test keys(feedback.device_outputs) == (:reconstructed,)
    @test keys(feedback.device_inputs) == (:image,)
    @test feedback.nodes[1].adapter.output isa CUDA.CuArray
    @test feedback.nodes[1].adapter.mean!.ordered_pixels === nothing
    @test !(feedback.nodes[2].adapter.order! isa CUDAX._PupilMajorOrder)
    binding = only(feedback.executable.feedback)
    @test binding.source === feedback.nodes[1].adapter.output

    image = reshape(Float32.(1:8), 2, 4)
    output = (reconstructed=zeros(Float32, 1),)
    reference = (reconstructed=zeros(Float32, 1),)
    for _ in 1:2
        @test process!(output, feedback, (image=image,)) == (reconstructed=true,)
        @test process!(reference, internal, (image=image,)) == (reconstructed=true,)
        @test bits(output.reconstructed) == bits(reference.reconstructed)
        @test bits(Array(binding.destination)) == bits(Array(binding.source))
    end
end

end # module
