module ValidationReuseCaptureTests

using CUDA, FilterGraphAlgorithms, FilterGraphs, LinearAlgebra, Test
import FilterGraphAlgorithms: process!, reset!, prepare_capture,
                              enqueue!,
                              complete!

const CUDAX = Base.get_extension(FilterGraphAlgorithms, :FilterGraphAlgorithmsCUDAExt)

# Closed-loop correction stores its validation callable in a NamedTuple.
skipped_checks(value) = value isa CUDAX._FiniteInput ? 1 : 0
skipped_checks(values::Union{Tuple, NamedTuple}) = sum(skipped_checks, values; init = 0)
function skipped_adapter_checks(adapter)
    return sum(name -> skipped_checks(getfield(adapter, name)),
        fieldnames(typeof(adapter)); init = 0)
end

include("controller_projection_validation.jl")
using .ControllerProjectionValidationTests: projection_graph, outputs, sentinel!, check_sentinel

frame_bytes(output, graph, input) = @allocated process!(output, graph, input)

function check_reuse(graph)
    project, physical = graph.nodes[(end - 1):end]
    @test !(project.adapter.validate_input! isa CUDAX._FiniteInput)
    @test physical.adapter.validate_input! isa CUDAX._FiniteInput
    @test physical.adapter.input === project.adapter.output
    @test !(project.adapter.validate_output! isa CUDAX._FiniteInput)
    @test !(physical.adapter.validate_output! isa CUDAX._FiniteInput)
    @test sum(node -> skipped_adapter_checks(node.adapter), graph.nodes) == 1
    @test all(node -> isconcretetype(typeof(node.adapter)), graph.nodes)
end

@testset "CUDA linked validation reuse preserves values, attribution and recovery" begin
    identity = Matrix{Float32}(I, 4, 4)
    cpu = projection_graph(identity, identity)
    gpu = prepare_captured_graph(projection_graph(identity, identity), CUDA.device())
    check_reuse(gpu)
    expected, actual = outputs(4), outputs(4)
    bits = UInt32[0x80000000, 0x00000000, 0x00000001, 0x80000001]
    values = collect(reinterpret(Float32, bits))
    input = (var"controller-command" = values,)
    @test process!(actual, gpu, input) == process!(expected, cpu, input)
    @test reinterpret(UInt32, actual.var"requested-pdm-command") == bits
    @test actual.var"correction-role" == expected.var"correction-role"
    frame_bytes(actual, gpu, input)
    @test frame_bytes(actual, gpu, input) == 0
    for nonfinite in (NaN32, Inf32, -Inf32)
        bad = copy(values)
        bad[end] = nonfinite
        rejected = (var"controller-command" = bad,)
        sentinel!(actual)
        sentinel!(expected)
        @test process!(actual, gpu, rejected) === ControllerToVdmNonFiniteInput
        @test process!(expected, cpu, rejected) === ControllerToVdmNonFiniteInput
        check_sentinel(actual)
        @test process!(actual, gpu, input) == process!(expected, cpu, input)
        @test reinterpret(UInt32, actual.var"requested-pdm-command") == bits
    end
    reset!(cpu)
    reset!(gpu)
    @test process!(actual, gpu, input) == process!(expected, cpu, input)
    @test reinterpret(UInt32, actual.var"requested-pdm-command") == bits
    @test captured_graph_state(gpu) == CapturedGraphReady
end

@testset "CUDA selection of a proven finite input requires only a gather" begin
    columns = [3, 1, 3]
    selection = Float32[0 0 1 0; 1 0 0 0; 0 0 1 0]
    dense = prepare_algorithm(DenseVectorReconstructorF32,
        DenseVectorReconstructorF32Configuration(input_count=4, output_count=3,
            initial_reconstructor=collect(vec(transpose(selection))),
            input_schema="org.example.ao.input/1", output_schema="org.example.ao.output/1",
            reconstructor_schema="org.example.ao.matrix/1"))
    mirror = prepare_algorithm(ControllerToVdmF32,
        ControllerToVdmF32Configuration(controller_command_count=4, active_vdm_count=3))
    replace_parameter!(mirror, "controller-to-vdm", selection)
    for (prepared, projection_field, failure) in (
        (dense, :reconstruct, DenseReconstructionNonFiniteInput),
        (mirror, :project, ControllerToVdmNonFiniteInput),
    )
        input, output = CUDA.zeros(Float32, 4), CUDA.zeros(Float32, 3)
        status = CUDA.zeros(Int32, 1)
        original = prepare_capture(CompleteTransition(), CUDA.device(), prepared, (output,),
            (input,), status, Int32(2))
        if prepared === mirror
            @test original.project isa CUDAX.SelectionProjection
        end
        @test FilterGraphAlgorithms.prepare_validation(original, (false,)) === original
        refined = FilterGraphAlgorithms.prepare_validation(original, (true,))
        @test getproperty(refined, projection_field) isa CUDAX.CompactReconstructorProjection
        @test refined.validate_input! isa CUDAX._FiniteInput
        @test refined.validate_output! isa CUDAX._FiniteInput
        values = Float32[-0f0, 9f0, nextfloat(0f0), 8f0]
        copyto!(input, values)
        enqueue!(refined)
        @test reinterpret(UInt32, Array(output)) == reinterpret(UInt32, values[columns])
        # A rejected upstream release gates every write, even with an unchecked NaN
        # in a discarded column. The unrefined external input attributes that error.
        bad = copy(values)
        bad[2] = NaN32
        copyto!(input, bad)
        fill!(output, 71f0)
        fill!(status, Int32(0x103))
        enqueue!(refined)
        @test only(Array(status)) == 0x103
        @test Array(output) == fill(71f0, 3)
        fill!(status, 0)
        enqueue!(original)
        @test complete!(original, only(Array(status))) === failure
        @test Array(output) == fill(71f0, 3)
        fill!(status, 0)
        copyto!(input, values)
        enqueue!(refined)
        @test only(Array(status)) == 0
        @test reinterpret(UInt32, Array(output)) == reinterpret(UInt32, values[columns])
    end
end

@testset "CUDA direct adapter retains external input validation" begin
    prepared = prepare_algorithm(VdmToPdmF32,
        VdmToPdmF32Configuration(active_vdm_count = 3, full_vdm_count = 3,
            physical_actuator_count = 3))
    identity = Matrix{Float32}(I, 3, 3)
    replace_parameter!(prepared, "active-to-full", identity)
    replace_parameter!(prepared, "vdm-to-pdm", identity)
    input, output = CUDA.zeros(Float32, 3), CUDA.zeros(Float32, 3)
    roles, status = CUDA.zeros(UInt8, 3), CUDA.zeros(Int32, 1)
    for workgroups in ((), (nothing,))
        adapter = prepare_capture(CompleteTransition(), CUDA.device(), prepared, (output, roles),
            (input,), status, Int32(2), workgroups...)
        @test skipped_adapter_checks(adapter) == 0
        for nonfinite in (NaN32, Inf32, -Inf32)
            fill!(input, nonfinite)
            fill!(status, 0)
            fill!(output, 71)
            fill!(roles, UInt8(71))
            enqueue!(adapter)
            CUDA.synchronize()
            @test complete!(adapter, only(Array(status))) ===
                  VdmToPdmNonFiniteInput
            @test all(==(71), Array(output))
            @test all(==(UInt8(71)), Array(roles))
        end
    end
end

@testset "CUDA partial residual proof retains closed-loop feedback validation" begin
    prepared = prepare_algorithm(ClosedLoopCorrectionF32,
        ClosedLoopCorrectionF32Configuration(state_length = 3, hidden_mode_count = 1))
    residual, feedback = CUDA.fill(0.25f0, 3), CUDA.zeros(Float32, 3)
    correction, state = CUDA.zeros(Float32, 3), CUDA.zeros(Float32, 3)
    status = CUDA.zeros(Int32, 1)
    original = prepare_capture(CompleteTransition(), CUDA.device(), prepared, (correction, state),
        (residual, feedback), status, Int32(2))
    refined = FilterGraphAlgorithms.prepare_validation(original, (
        true, false))
    @test skipped_adapter_checks(original) == 0
    @test skipped_adapter_checks(refined) == 1
    @test refined.kernels.validate! isa CUDAX._FiniteInput
    for name in keys(original.kernels)
        name === :validate! && continue
        @test getproperty(refined.kernels, name) === getproperty(original.kernels, name)
    end
    for name in fieldnames(typeof(original))
        name === :kernels && continue
        @test getfield(refined, name) === getfield(original, name)
    end
    function step!()
        fill!(status, 0)
        enqueue!(refined)
    end
    # The first successful frame establishes the delayed feedback history.
    step!()
    CUDA.synchronize()
    executable = CUDA.instantiate(CUDA.capture(step!))
    for nonfinite in (NaN32, Inf32, -Inf32)
        fill!(feedback, nonfinite)
        fill!(correction, 71)
        fill!(state, 71)
        committed = Array(refined.vectors.committed_output)
        CUDA.launch(executable)
        CUDA.synchronize()
        @test complete!(refined, only(Array(status))) ===
              ClosedLoopCorrectionNonFiniteFeedback
        @test all(==(71), Array(correction))
        @test all(==(71), Array(state))
        @test Array(refined.vectors.committed_output) == committed
        fill!(feedback, 0)
        CUDA.launch(executable)
        CUDA.synchronize()
        @test only(Array(status)) == 0
        @test Array(correction) == fill(0.25f0, 3)
    end
end

@testset "CUDA validation reuse retains producer overflow failure" begin
    identity = Matrix{Float32}(I, 3, 3)
    overflowing = copy(identity)
    overflowing[1, 1] = floatmax(Float32)
    cpu = projection_graph(overflowing, identity)
    gpu = prepare_captured_graph(projection_graph(overflowing, identity), CUDA.device())
    check_reuse(gpu)
    @test gpu.nodes[1].adapter.project isa CUDAX.CUBLASProjection
    expected, actual = outputs(3), outputs(3)
    rejected = (var"controller-command" = Float32[2, 1, 1],)
    @test process!(actual, gpu, rejected) === ControllerToVdmNonFiniteOutput
    @test process!(expected, cpu, rejected) === ControllerToVdmNonFiniteOutput
    check_sentinel(actual)
    @test any(!isfinite, Array(gpu.nodes[1].adapter.output))
    valid = (var"controller-command" = Float32[0.125, 1, 1],)
    @test process!(actual, gpu, valid) == process!(expected, cpu, valid)
    @test actual.var"requested-pdm-command" ≈ expected.var"requested-pdm-command"
    reset!(gpu)
    reset!(cpu)
    @test process!(actual, gpu, valid) == process!(expected, cpu, valid)
end

@testset "CUDA downstream overflow preserves immediate earlier adoption" begin
    identity = Matrix{Float32}(I, 3, 3)
    overflowing = copy(identity)
    overflowing[1, 1] = floatmax(Float32)
    cpu = projection_graph(identity, overflowing; integrate = true)
    gpu = prepare_captured_graph(projection_graph(identity, overflowing; integrate = true),
        CUDA.device())
    check_reuse(gpu)
    @test !FilterGraphAlgorithms.preserves_inputs(gpu.nodes[1].adapter)
    @test gpu.nodes[3].adapter.project_pdm isa CUDAX.CUBLASProjection
    expected, actual = outputs(3), outputs(3)
    for state in (2.0f0, 3.0f0)
        sentinel!(actual)
        rejected = (input = Float32[8, 0, 0],)
        @test process!(actual, gpu, rejected) === VdmToPdmNonFiniteOutput
        @test process!(expected, cpu, rejected) === VdmToPdmNonFiniteOutput
        check_sentinel(actual)
        @test Array(gpu.nodes[1].adapter.committed_state) == Float32[state, 0, 0]
        @test Array(gpu.nodes[1].adapter.committed_state) ==
              cpu.nodes[1].prepared.workspace.committed_state
    end
    valid = (input = Float32[-6, 0, 0],)
    @test process!(actual, gpu, valid) == process!(expected, cpu, valid)
    @test actual.var"requested-pdm-command" == expected.var"requested-pdm-command"
    reset!(cpu)
    reset!(gpu)
    @test all(iszero, Array(gpu.nodes[1].adapter.committed_state))
    valid = (input = Float32[1, 0, 0],)
    @test process!(actual, gpu, valid) == process!(expected, cpu, valid)
    @test actual.var"requested-pdm-command" ≈ expected.var"requested-pdm-command"
    @test captured_graph_state(gpu) == CapturedGraphReady
end

end # module
