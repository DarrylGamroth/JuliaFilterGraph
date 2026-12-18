module EngineIOTests

using CUDA, FilterGraphAlgorithms, FilterGraphs, Test
import FilterGraphs as FG

CUDA.functional() || error("CUDA hardware is required for engine I/O tests")
CUDA.allowscalar(false)

function projection()
    schema = "test/actuators/1"
    node = (; name=:project, label="dense-vector-reconstructor-f32",
        config=(; input_count=2, output_count=2, input_schema=schema, output_schema=schema,
            initial_reconstructor=Float32[2 1; -1 3], reconstructor_schema="test/matrix/1"))
    return prepare_graph((; nodes=(node,), links=(), inputs=(x="project:ordered-input",),
        outputs=(y="project:output",)); algorithms=(DenseVectorReconstructorF32,))
end

function retire!(sink, pipeline)
    start = time_ns()
    while time_ns() - start < 60_000_000_000
        advance_captured_pipeline!(pipeline)
        receipt = take_captured_result!(sink, pipeline; diagnostics=true)
        isnothing(receipt) || return receipt
        yield()
    end
    error("CUDA pipeline did not retire its oldest frame")
end

@testset "In-flight snapshots, backpressure and ordered publication" begin
    pipeline = prepare_captured_pipeline(projection(), CUDA.device(); capacity=2)
    source = (x=Float32[2, 3],)
    sink = (y=fill(77f0, 2),)
    submit(seq) = submit_captured_frame!(pipeline, source, (x=SampleMetadata(seq),), seq)
    try
        @test submit(1)
        source.x[1] = NaN32
        @test submit(2)
        @test !submit(3)
        @test_throws InvalidStateException FG.reset!(pipeline)
        first = retire!(sink, pipeline)
        @test first.sequence == 1
        @test first.metadata.y == SampleMetadata(1)
        @test sink.y == Float32[7, 7]
        source.x .= (4, 1)
        @test submit(4)
        rejected = retire!(sink, pipeline)
        @test rejected.sequence == 2
        @test rejected.rejection.node == :project
        @test rejected.rejection.reason === DenseReconstructionNonFiniteInput
        @test isnothing(rejected.metadata)
        @test sink.y == Float32[7, 7]
        recovered = retire!(sink, pipeline)
        @test recovered.sequence == 4
        @test isnothing(recovered.rejection)
        @test sink.y == Float32[9, -1]
        @test captured_pipeline_counters(pipeline).drops == 1
        FG.reset!(pipeline)
        @test submit(1)
        @test retire!(sink, pipeline).metadata.y == SampleMetadata(1)
    finally
        close(pipeline)
    end
end

# A non-owning transport stream and real device allocations stand in for a DMA pool.
handle(stream) = UInt64(Base.unsafe_convert(CUDA.CUDACore.CUstream, stream))
address(array) = UInt64(pointer(array))

@testset "Borrowed stream returns only completed commands" begin
    graph = prepare_captured_graph(projection(), CUDA.device(); readback=())
    stream = CUDA.CuStream()
    x = CUDA.zeros(Float32, 2)
    y = CUDA.fill(77f0, 2)
    function replay!(seq, value)
        copyto!(x, Float32[value, 1])
        CUDA.synchronize()
        sample = FilterGraphAlgorithms._admitted_sample_metadata(SampleMetadata(seq))
        GC.@preserve x y stream FG._with_device_loan(graph.context) do
            frame = FG._DeviceFrame(handle(stream), (y=address(y),))
            FG._process_captured_admitted!(frame, graph, (x=address(x),),
                (x=sample,), graph.result_types)
        end
    end
    @test replay!(1, 4) == (y=true,)
    @test Array(y) == Float32[9, -1]
    @test replay!(2, NaN32) === DenseReconstructionNonFiniteInput
    @test FG.output_metadata(graph).y == SampleMetadata(1)
    @test Array(y) == Float32[9, -1]
    @test replay!(3, -1) == (y=true,)
    @test Array(y) == Float32[-1, 4]
end

@testset "Borrowed raw rows agree with calibrated CPU and eager CUDA reconstruction" begin
    # Map a contiguous raw camera onto the two-line readout used by the CPU oracle.
    path = pkgdir(FG, "test", "data", "examples", "pyramid", "readout.conf")
    document = FG.read_graph_document(path)["filter.graph"]
    config = first(document["nodes"])["config"]
    merge!(config, Dict("region_lines" => 8, "block_lines" => 2,
        "detector_origins" => [[0, 0]], "detector_line_steps" => [[1, 0]],
        "detector_sample_steps" => [[0, 1]]))
    declarations = (PyramidReadoutMeasurementBlockF32, DenseVectorReconstructorF32)
    prepare(strategy) = prepare_graph(document; algorithms=declarations, strategy)
    cpu = prepare(FG.Auto)
    split = prepare(FG.Materialized)
    device = CUDA.device()
    eager = FG._prepare_device_reconstructor(only(cpu.nodes).prepared, device)
    raw = reshape(UInt16.(11:42), 8, 4)
    flat = reshape(Float32.(1:32), 8, 4) ./ 32
    background = fill(10f0, 8, 4)
    calibration = FilterGraphAlgorithms.PixelCalibrationPlan(flat, background)
    gpu = prepare_gpu_readout_graph(split, device; calibration)
    stream = CUDA.CuStream()
    expected = (reconstructed=zeros(Float32, 3),)
    command = CUDA.fill(71f0, 3)
    direct = map(a -> CUDA.fill(71f0, size(a)), eager.outputs)
    pack(x) = (var"readout-block"=x,)
    function block!(seq, ordinal)
        rows = 2ordinal+1:2ordinal+2
        pixels = reshape(flat[rows, :] .* (raw[rows, :] .- background[rows, :]), 1, 2, 4)
        last = ordinal == 3
        sample = SampleMetadata(seq, ordinal; terminal=last)
        ready = FG.process!(expected, cpu, pack(pixels), pack(sample))
        tile = CUDA.CuArray(raw[rows, :])
        calibrated = CUDA.CuArray(pixels)
        CUDA.synchronize()
        GC.@preserve tile calibrated stream command direct begin
            loan(x) = FG._DeviceInput(handle(stream), address(x))
            frame(y) = FG._DeviceFrame(handle(stream), (reconstructed=address(y),))
            result = FG._with_device_loan(gpu.backend) do
                metadata = pack(SampleMetadata(seq, 2ordinal; terminal=last))
                FG._process_gpu_readout!(last ? frame(command) : nothing, gpu,
                    pack(loan(tile)), metadata, gpu.result_types)
            end
            @test result == ready == (reconstructed=last,)
            published = FG._reconstruct_device_block!(eager, loan(calibrated),
                FilterGraphAlgorithms._admitted_sample_metadata(sample),
                last ? FG._DeviceFrame(handle(stream), map(address, direct)) : nothing)
            @test isnothing(published) == !last
        end
        if last
            @test Array(command) ≈ expected.reconstructed
            @test Array(direct.reconstructed) ≈ expected.reconstructed
            @test FG.output_metadata(gpu) == FG.output_metadata(cpu)
        end
    end
    try
        block!(1, 0)
        @test Array(command) == Array(direct.reconstructed) == fill(71f0, 3)
        FG.reset!(gpu)
        FG.reset!(cpu)
        FG.reset!(eager)
        for seq in 2:3, ordinal in 0:3
            block!(seq, ordinal)
        end
        @test !iszero(expected.reconstructed)
        counts = FG.gpu_progressive_counters(gpu)[:reconstruct]
        @test counts.block_submissions == 9
        @test counts.terminal_waits == 2
    finally
        close(gpu)
    end
end

include(pkgdir(FG, "test", "composition_fixture.jl"))
include(pkgdir(FG, "test", "support", "scc_pixels.jl"))

@testset "Chopped camera primes independently of shared command publication" begin
    mktempdir() do directory
        descriptor = CompositionFixture.composition_fixture(directory; captured=true)
        # One selected pixel, identity reconstruction and unit controller gain.
        write(joinpath(directory, "a.conf"), """
        filter.graph = {
          nodes = [
            {name=pixels type=ndarray label=pixel-selection-f32 config={
              image_size=[1 2] mask=[false true]
              input_schema=pipewireao/calibrated-pixels-f32/1
              output_schema=pipewireao/calibrated-pixels-f32/1}}
            {name=valid type=ndarray label=pixel-validity-f32 config={
              extent=1 input_schema=pipewireao/calibrated-pixels-f32/1}}
            {name=pair type=ndarray label=chopped-image-difference-f32 config={
              pixel_count=1 trigger_high_is_fringed=true require_acquisition_identity=true}}
            {name=residual type=ndarray label=scc-pixel-residual-f32 config={
              pixel_count=1 mask=[true] initial_reference_image=null minimum_valid_fraction=1}}
            {name=project type=ndarray label=dense-vector-reconstructor-f32 config={
              input_count=1 output_count=1 initial_reconstructor=[1]
              input_schema=pipewireao/scc-selected-pixel-residuals-f32/1
              output_schema=pipewireao/controller-residual-error-f32/1
              reconstructor_schema=test.pixel-to-controller/1}}
            {name=loop type=ndarray label=closed-loop-integrator-f32 config={state_length=1}
              props={gain=1.0 pole=1.0 anti-windup-gain=1.0}}]
          links = [
            {output=pixels:selected-pixels input=valid:input}
            {output=pixels:selected-pixels input=pair:image}
            {output=valid:validity input=pair:input-validity}
            {output=pair:difference input=residual:difference}
            {output=pair:output-validity input=residual:difference-validity}
            {output=pair:pair-status input=residual:pair-status}
            {output=residual:selected-residuals input=project:ordered-input}
            {output=project:output input=loop:residual-error}]
          inputs = [{name=a-image endpoint=pixels:image} {name=a-feedback endpoint=loop:constraint-feedback}]
          outputs = [{name=a-correction endpoint=loop:correction}]
        }
        """)
        cpu = FG.prepare_composition(descriptor; algorithms=FilterGraphAlgorithms.algorithms(),
            outputs=(:command,))
        gpu = prepare_captured_graph(cpu, CUDA.device(); device_io=true)
        stream = CUDA.CuStream()
        command = CUDA.fill(71f0, 1)
        expected = (command=Float32[71],)
        camera(x) = (var"a-image"=x,)
        function step!(seq, kind, value)
            sample = scc_pixel_sample(seq, kind)
            pixels = Float32[99 value]
            ready = FG.process!(expected, cpu, camera(pixels), camera(sample))
            image = CUDA.CuArray(pixels)
            CUDA.synchronize()
            admitted = camera(FilterGraphAlgorithms._admitted_sample_metadata(sample))
            result = GC.@preserve image command stream FG._with_device_loan(first(gpu.branches).stage.execution) do
                frame = FG._DeviceFrame(handle(stream), (command=address(command),))
                inputs = camera(FG._DeviceInput(handle(stream), address(image)))
                FG._process_composition_admitted!(frame, gpu, inputs, admitted)
            end
            @test result == ready
            @test Array(command) == expected.command
            return result.command, only(expected.command)
        end
        @test step!(1, ChoppedImageFringed, 1) == (false, 71)
        @test step!(2, ChoppedImageUnfringed, 0.25) == (true, 0.5)
        @test step!(2, ChoppedImageUnfringed, 8) == (false, 0.5)
        # Retain the unfringed pixel and apply half the prior clipping residual.
        @test step!(3, ChoppedImageFringed, -0.125) == (true, 0.25)
        @test FG.composition_observation(gpu).sequence == 2
    end
end

end
