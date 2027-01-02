length(ARGS) == 1 && only(ARGS) in ("cuda", "amdgpu") ||
    error("Usage: julia --project=<gpu-environment> test/native_gpu_release.jl cuda|amdgpu")
const CAPTURE_BACKEND = Symbol(only(ARGS))

if CAPTURE_BACKEND === :cuda
    import CUDA
    CUDA.functional() || error("A functional CUDA device is required")
    CUDA.allowscalar(false)
else
    import AMDGPU
    AMDGPU.functional() || error("A functional AMDGPU device is required")
    AMDGPU.allowscalar(false)
end

using FilterGraphAlgorithms, FilterGraphs, FilterGraphPipeWire, PipeWireAO, Test
import FilterGraphAlgorithms: process!, reset!
import FilterGraphPipeWire: close_execution, prepare_service_graph

include(pkgdir(FilterGraphs, "test", "support", "scc_pixels.jl"))
CAPTURE_BACKEND === :amdgpu && include(joinpath(@__DIR__, "support", "amd_parallel_pupil.jl"))
include(pkgdir(FilterGraphs, "test", "support", "lazy_pixels.jl"))
check_lazy_pixels(CAPTURE_BACKEND === :cuda ? CUDA.device() : AMDGPU.device())

const SERVICE_FEEDBACK_GRAPH = read(joinpath(@__DIR__, "..", "julia", "FilterGraphPipeWire",
    "test", "data", "captured-controller-feedback.conf"), String)

function with_release_graph(check, text)
    mktemp() do path, io
        write(io, text)
        flush(io)
        check(path)
    end
end

function service_feedback_frame!(node, input, output, sequence)
    native = PipeWireAO.LibPipeWire
    buffer_type = native.pw_ndarray_filter_buffer
    function callback_buffer(data, snapshot)
        extent = UInt32(sizeof(data))
        return buffer_type(UInt32(sizeof(buffer_type)), 0, Ptr{Cvoid}(pointer(data)),
            extent, extent, snapshot.count, 0, pointer(snapshot.descriptors))
    end
    header_requirement = (MetadataRequirement(SPA.META_HEADER),)
    input_metadata = MetadataSnapshot(header_requirement)
    output_metadata = MetadataSnapshot(header_requirement)
    set_buffer_header!(writable_metadata_records(input_metadata),
        BufferHeader(SPA.META_HEADER_FLAG_MARKER, 0, sequence, 0, sequence))
    GC.@preserve input output input_metadata output_metadata begin
        input_buffer = [callback_buffer(input, input_metadata)]
        output_buffer = [callback_buffer(output, output_metadata)]
        GC.@preserve input_buffer output_buffer begin
            inputs = NdArrayFilterBuffers{false}(Ptr{Cvoid}(pointer(input_buffer)), UInt32(1))
            outputs = NdArrayFilterBuffers{true}(Ptr{Cvoid}(pointer(output_buffer)), UInt32(1))
            filter = node.filter
            fault = try
                filter.callbacks.on_process(filter, inputs, outputs)
                nothing
            catch error
                error
            end
            available = iszero(only(output_buffer).flags & native.PW_NDARRAY_FILTER_BUFFER_FLAG_OUTPUT_UNAVAILABLE)
            return (; available, header=buffer_header(output_metadata), fault)
        end
    end
end

function test_direct_feedback_recovery(graph)
    outputs = (command=Float32[-5],)
    function frame(sequence, value)
        return process!(outputs, graph, (left=Float32[value],), (left=SampleMetadata(sequence),))
    end
    @test frame(1, 3f0) === (command=true,)
    @test outputs.command == Float32[6]
    retained = FilterGraphs.output_metadata(graph)
    # Publication overflows after the feedback producer stages a finite candidate.
    @test frame(2, floatmax(Float32)) === VectorLinearCombinationNonFiniteOutput
    @test outputs.command == Float32[6]
    @test FilterGraphs.output_metadata(graph) === retained
    @test frame(3, 4f0) === (command=true,)
    @test outputs.command == Float32[14]
end

function test_service_feedback(backend)
    with_release_graph(SERVICE_FEEDBACK_GRAPH) do path
        @test FilterGraphPipeWire.parse_arguments([
            "--graph", path, "--check", "--capture-backend", string(backend), "--feedback", "right", "next",
        ]).feedback == (:right => :next)
        graph = prepare_service_graph(path; capture_backend=backend, feedback=:right => :next)
        try
            @test keys(graph.input_formats) == (:left,)
            @test keys(graph.output_formats) == (:command,)
            ports = FilterGraphPipeWire._captured_graph_ports(graph, nothing)
            @test map(port -> port.name, ports) == ["left", "command"]
            test_direct_feedback_recovery(graph)
            node = PipeWireNode(graph; connect=false, require_reset_on_rejection=true)
            try
                @test length(node.filter.input_port_indices) == 1
                @test length(node.filter.output_port_indices) == 1
                filter = node.filter
                filter.callbacks.on_prepare(filter)
                command = Float32[-5]
                function published_frame(sequence, drive, expected)
                    frame = service_feedback_frame!(node, Float32[drive], command, sequence)
                    @test frame.fault === nothing
                    @test frame.available
                    @test frame.header.sequence == sequence
                    @test only(command) == expected
                end
                published_frame(1, 1f0, 2f0)
                published_frame(2, 2f0, 6f0)
                for (sequence, drive, name, reason, held_command) in (
                        (3, floatmax(Float32), :publish, VectorLinearCombinationNonFiniteOutput, 6f0),
                        (6, NaN32, :sum, VectorLinearCombinationNonFiniteInput, 8f0),
                    )
                    retained = FilterGraphs.output_metadata(graph)
                    rejected = service_feedback_frame!(node, Float32[drive], command, sequence)
                    @test rejected.fault isa FilterGraphs.CapturedGraphFault && rejected.fault.phase === :rejection
                    @test !rejected.available
                    @test only(command) == held_command
                    @test FilterGraphs.output_metadata(graph) === retained
                    rejection = FilterGraphs.rejection_context(graph)
                    @test rejection.node === name
                    @test rejection.reason === reason

                    blocked = service_feedback_frame!(node, Float32[4], command, sequence + 1)
                    @test blocked.fault === rejected.fault
                    @test !blocked.available
                    @test only(command) == held_command
                    @test FilterGraphs.output_metadata(graph) === retained

                    filter.callbacks.on_reset(filter)
                    @test FilterGraphs.rejection_context(graph) === nothing
                    published_frame(sequence + 2, 4f0, 8f0)
                end
                @test last_error(node) === nothing
            finally
                close(node)
            end
        finally
            close_execution(graph)
        end
        @test_throws ArgumentError prepare_service_graph(path;
            capture_backend=backend, feedback=:missing => :next)
    end

    wrong_schema = replace(SERVICE_FEEDBACK_GRAPH,
        CONTROLLER_CONSTRAINT_FEEDBACK_V1 => "test.feedback.f32/1")
    with_release_graph(wrong_schema) do path
        @test_throws ArgumentError prepare_service_graph(path;
            capture_backend=backend, feedback=:right => :next)
    end
end

function test_strict_chopped_acquisitions(backend)
    with_release_graph(scc_pixel_graph_text()) do path
        cpu = prepare_service_graph(path)
        graph = prepare_service_graph(path; capture_backend=backend)
        try
            outputs = scc_pixel_buffers(graph)
            cpu_outputs = scc_pixel_buffers(cpu)
            function frame(sample, value; failure=nothing, difference=nothing)
                held = map(copy, outputs)
                retained = FilterGraphs.output_metadata(graph)
                inputs, metadata = (image=fill(value, 2, 5),), (image=sample,)
                result = process!(outputs, graph, inputs, metadata)
                @test result === process!(cpu_outputs, cpu, inputs, metadata)
                @test outputs == cpu_outputs
                @test FilterGraphs.output_metadata(graph) === FilterGraphs.output_metadata(cpu)
                if failure === nothing
                    @test all(result)
                    @test only(outputs.var"pair-status") == UInt8(isnothing(difference) ?
                        ChoppedImagePriming : ChoppedImageComplete)
                    @test outputs.difference == fill(something(difference, 0f0), length(outputs.difference))
                    @test all(==(!isnothing(difference)), outputs.var"output-validity")
                    @test FilterGraphs.output_metadata(graph).difference === sample
                else
                    @test result === failure
                    @test outputs == held
                    @test FilterGraphs.output_metadata(graph) === retained
                end
            end

            frame(scc_pixel_sample(100, ChoppedImageFringed; acquisition_sequence=1), 8f0)
            frame(scc_pixel_sample(100, ChoppedImageUnfringed; acquisition_sequence=2), 2f0; difference=6f0)
            frame(scc_pixel_sample(102, ChoppedImageFringed; acquisition_sequence=2), 9f0;
                failure=ChoppedImageSequenceInvalid)
            frame(scc_pixel_sample(103, ChoppedImageFringed; acquisition_sequence=1), 9f0;
                failure=ChoppedImageSequenceInvalid)
            unidentified = SampleMetadata(104; terminal=true, chopped_image_kind=ChoppedImageFringed,
                exposure_duration_nanoseconds=10)
            frame(unidentified, 9f0; failure=ChoppedImageMetadataMissing)
            # A gap primes new history, and the next alternating acquisition pairs with it.
            frame(scc_pixel_sample(105, ChoppedImageFringed; acquisition_sequence=4), 10f0)
            frame(scc_pixel_sample(106, ChoppedImageUnfringed; acquisition_sequence=5), 3f0; difference=7f0)
            frame(scc_pixel_sample(107, ChoppedImageFringed; acquisition_sequence=1, generation=2), 11f0)
            frame(scc_pixel_sample(108, ChoppedImageUnfringed; acquisition_sequence=6), 4f0;
                failure=ChoppedImageSequenceInvalid)
            frame(scc_pixel_sample(109, ChoppedImageUnfringed; acquisition_sequence=2, generation=2), 4f0;
                difference=7f0)
            reset!(cpu)
            reset!(graph)
            frame(scc_pixel_sample(110, ChoppedImageFringed; acquisition_sequence=3, generation=2), 12f0)
        finally
            close_execution(graph)
            close_execution(cpu)
        end
    end
end

function test_service_open_close(backend)
    text = read(joinpath(@__DIR__, "..", "julia", "FilterGraphPipeWire",
        "test", "data", "leaky-graph.conf"), String)
    with_release_graph(replace(text, "gain = 2.0" => "closed = false\n gain = 2.0")) do path
        graph = prepare_service_graph(path; capture_backend=backend)
        try
            node = PipeWireNode(graph; connect=false)
            try
                filter = node.filter
                props() = Dict(name => PipeWireAO.pod_value(pod) for
                    (name, pod) in filter.callbacks.on_get_properties(filter).values)
                status() = let p = props()
                    (p["integrate:closed"], p["integrate:requested-generation"], p["integrate:active-generation"])
                end
                stage(value) = FilterGraphPipeWire.stage_properties!(node, SPA.Props("integrate:closed" => value))
                function frame(sequence, drive, expected)
                    out = fill(NaN32, 8)
                    result = service_feedback_frame!(node, fill(drive, 8), out, sequence)
                    @test isnothing(result.fault) && result.available
                    @test result.header.sequence == sequence
                    @test all(==(expected), out)
                end
                @test status() === (false, Int64(0), Int64(0))
                stage(false)
                @test status() == (false, 1, 0)
                filter.callbacks.on_prepare(filter)
                @test status() == (false, 1, 1)
                frame(1, 1f0, 0f0)
                @test_throws ArgumentError stage(Int32(1))
                @test_throws ArgumentError FilterGraphPipeWire.stage_properties!(node,
                    SPA.Props("integrate:closed" => true, "integrate:gain" => 3f0))
                @test status() == (false, 1, 1)
                stage(true)
                @test status() == (false, 2, 1)
                @test_throws FilterGraphAlgorithms.PropertyUpdateBusy stage(false)
                filter.callbacks.on_apply_properties(filter)
                @test status() == (true, 2, 2)
                frame(2, 3f0, 6f0)
                stage(false)
                frame(3, 5f0, 6f0)
                @test status() == (false, 3, 3)
                stage(true)
                frame(4, 2f0, 7f0)
                filter.callbacks.on_reset(filter)
                @test status() == (true, 4, 4)
                frame(5, 1f0, 2f0)
            finally
                close(node)
            end
        finally
            close_execution(graph)
        end
    end
end

include(joinpath(@__DIR__, "..", "julia", "FilterGraphs", "test", "composition_fixture.jl"))
using .CompositionFixture: composition_fixture

function check_composition_closed(device)
    @testset "command-only capture uses resident feedback" for
            strategy in (FilterGraphs.Auto, FilterGraphs.Materialized)
        mktempdir() do directory
            descriptor = composition_fixture(directory; captured=true)
            source = FilterGraphs.prepare_composition(descriptor;
                algorithms=FilterGraphAlgorithms.algorithms(), outputs=(:command,), strategy)
            composition = FilterGraphs.prepare_captured_graph(source, device)
            plan = FilterGraphs.execution_plan(composition)
            @test plan.strategy == strategy
            strategy == FilterGraphs.Materialized && @test isempty(plan.fused_nodes)
            @test all(b -> isempty(b.stage.execution.output_staging), composition.branches)
            @test keys(composition.shared_stage.execution.output_staging) == (:command,)
            output = (command=zeros(Float32, 1),)
            function publish(value, sequence)
                inputs = (; var"a-image"=Float32[value])
                metadata = (; var"a-image"=SampleMetadata(sequence; terminal=true,
                    acquisition_identity=SampleAcquisitionIdentity(ntuple(_ -> 0x11, 16), 1, sequence)))
                return FilterGraphs.process!(output, composition, inputs, metadata).command
            end
            @test publish(0.75f0, 1)
            @test only(output.command) == 0.5f0
            @test !publish(0.25f0, 1)
            @test publish(-0.375f0, 2)
            # Subtract half the preceding 0.25 clipping residual exactly once.
            @test only(output.command) == 0.25f0
            @test_throws InvalidStateException publish(NaN32, 3)
            @test only(output.command) == 0.25f0
            @test_throws InvalidStateException publish(0.125f0, 4)
            FilterGraphs.reset!(composition)
            @test publish(0.125f0, 1)
            @test only(output.command) == 0.125f0
        end
    end
    if CAPTURE_BACKEND === :cuda
        @testset "registered camera rotation, staging fallback and rejection" begin
            mktempdir() do directory
                path = composition_fixture(directory; captured=true)
                source = FilterGraphs.prepare_composition(path;
                    algorithms=FilterGraphAlgorithms.algorithms(), outputs=(:command,))
                graph = FilterGraphs.prepare_captured_graph(source, device; registered_inputs=true)
                scratch = first(graph.branches).camera_buffer
                output = (command=zeros(Float32, 1),)
                publish!(x) = FilterGraphs.process!(output, graph, (; var"a-image"=x)).command
                a, b = Float32[0.75], Float32[-0.375]
                CUDA.pin(a)
                CUDA.pin(b)
                fill!(scratch, 71f0)
                @test publish!(a)
                @test only(output.command) == 0.5f0
                fill!(a, NaN32)
                @test publish!(b)
                @test only(output.command) == 0.25f0
                @test only(scratch) == 71f0
                @test_throws InvalidStateException publish!(a)
                @test only(output.command) == 0.25f0
                FilterGraphs.reset!(graph)
                @test publish!(view(Float32[1, 0.125], 2:2))
                @test only(scratch) == only(output.command) == 0.125f0
            end
        end
    end
    @testset "captured composition updates its closed integrator" begin
        mktempdir() do directory
            descriptor = composition_fixture(directory; captured=true)
            composition = FilterGraphs.prepare_captured_graph(FilterGraphs.prepare_composition(descriptor; algorithms=FilterGraphAlgorithms.algorithms()), device)
            output = map(f -> zeros(f.element_type, f.shape), FilterGraphs.output_formats(composition))
            function step(value, sequence)
                input = (; var"a-image"=Float32[value])
                metadata = (; var"a-image"=SampleMetadata(sequence; terminal=true,
                    acquisition_identity=SampleAcquisitionIdentity(ntuple(_ -> 0x11, 16), 1, sequence),
                    reference_timestamp=SampleReferenceTimestamp(sequence)))
                @test FilterGraphs.process!(output, composition, input, metadata).command
                return only(output.var"a-correction")
            end
            @test step(0.25f0, 1) == 0.25f0
            replace_properties!(composition, Symbol("a-integrator:closed") => false)
            @test step(0.125f0, 2) == 0.25f0
            replace_properties!(composition, Symbol("a-integrator:closed") => true)
            @test step(0.125f0, 3) == 0.375f0
            replace_properties!(composition, Symbol("a-integrator:closed") => false)
            FilterGraphs.reset!(composition)
            @test step(0.125f0, 1) == 0f0
            # Reproduce a failed upload after host staging was written. The
            # next reset must restore the requested open state on the device.
            execution = first(composition.branches).stage.execution
            control = only(execution.controls)
            @test !only(control.closed)
            FilterGraphs._with_captured_context(execution.context) do
                fill!(FilterGraphAlgorithms.captured_closed_buffer(control.adapter), true)
                FilterGraphs._synchronize_captured_graph!(execution.context)
            end
            FilterGraphs.reset!(composition)
            @test step(0.125f0, 1) == 0f0
        end
    end
end

@testset "Native GPU release checks ($CAPTURE_BACKEND)" begin
    check_composition_closed(CAPTURE_BACKEND === :cuda ? CUDA.device() : AMDGPU.device())
    @testset "Live captured Open/Close" begin
        test_service_open_close(CAPTURE_BACKEND)
    end
    @testset "Captured service feedback" begin
        test_service_feedback(CAPTURE_BACKEND)
    end
    @testset "Strict chopped acquisition continuity" begin
        test_strict_chopped_acquisitions(CAPTURE_BACKEND)
    end
    if CAPTURE_BACKEND === :cuda
        include(joinpath(@__DIR__, "cuda", "progressive_dense_exposure.jl"))
        include(joinpath(@__DIR__, "cuda", "readout_status.jl"))
        include(joinpath(@__DIR__, "cuda", "terminal_branches.jl"))
        include(joinpath(@__DIR__, "cuda", "captured_replay.jl"))
        include(joinpath(@__DIR__, "cuda", "pipewire_readout.jl"))
        include(joinpath(@__DIR__, "cuda", "modern_wfs_validation.jl"))
        include(joinpath(@__DIR__, "cuda", "controller_projection_validation.jl"))
    end
end
