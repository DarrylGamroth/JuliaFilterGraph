module ControllerProjectionValidationTests

using FilterGraphAlgorithms, FilterGraphs, LinearAlgebra, Test
import FilterGraphAlgorithms: prepare_capture, enqueue!, complete!
import FilterGraphs: process!

function projection_graph(controller, physical; integrate = false,
        completion = Matrix{Float32}(I, size(controller, 1), size(controller, 1)))
    extent = size(controller, 2)
    active = size(controller, 1)
    prefix = integrate ? """
        { type = ndarray name = integrate label = leaky-integrator-f32
          config = { extent = $extent initial_state = 0.0
            input_schema = $(CONTROLLER_RESIDUAL_ERROR_V1)
            output_schema = $(CONTROLLER_COMMAND_V1) }
          props = { gain = 0.25 pole = 0.5 } }
        """ : ""
    prefix_link = integrate ?
                  "{ output = \"integrate:output\" input = \"project:controller-command\" }" :
                  ""
    input = integrate ? "integrate:input" : "project:controller-command"
    return mktemp() do path, io
        write(io, """
        filter.graph = {
          nodes = [ $prefix
            { type = ndarray name = project label = controller-to-vdm-f32
              config = { controller_command_count = $extent active_vdm_count = $active } }
            { type = ndarray name = physical label = vdm-to-pdm-f32
              config = { active_vdm_count = $active full_vdm_count = $(size(completion, 1))
                physical_actuator_count = $(size(physical, 1)) } } ]
          links = [ $prefix_link
            { output = "project:vdm-command" input = "physical:vdm-command" } ]
          inputs = [ "$input" "project:controller-to-vdm"
            "physical:active-to-full" "physical:vdm-to-pdm" ]
          outputs = [ "physical:requested-pdm-command" "physical:correction-role" ]
        }
        """)
        flush(io)
        graph = prepare_graph(path; algorithms = (ControllerToVdmF32, VdmToPdmF32,
            LeakyIntegratorF32))
        replace_parameters!(graph, Symbol("controller-to-vdm") => controller,
            Symbol("active-to-full") => completion,
            Symbol("vdm-to-pdm") => physical)
        return graph
    end
end

function outputs(count)
    return (var"requested-pdm-command" = fill(71.0f0, count),
        var"correction-role" = fill(UInt8(71), count))
end
function sentinel!(values)
    fill!(values.var"requested-pdm-command", 71.0f0)
    fill!(values.var"correction-role", UInt8(71))
end
function check_sentinel(values)
    @test all(==(71.0f0), values.var"requested-pdm-command")
    @test all(==(UInt8(71)), values.var"correction-role")
end
function run_tests(device, extension, device_array, synchronize)
    finite = extension._FiniteInput
    completion = Float32[1 0; 0 1; 0.5 0.5; 0 0]
    controller = Float32[1 0.25; 0 1]
    physical = Float32[0 0 0 1; 1 0 0 0; 0 0 1 0; 1 1 0 0]
    large_controller, large_physical = copy(controller), copy(physical)
    large_controller[1, 1] = floatmax(Float32)
    large_physical[4, 1] = floatmax(Float32)
    bad = (var"controller-command" = Float32[2, 1],)
    valid = (var"controller-command" = Float32[0.125, 0.25],)

    @testset "captured controller projection validation reuse and recovery" begin
        identity = Matrix{Float32}(I, 4, 4)
        large_completion = copy(completion)
        large_completion[3, 1] = floatmax(Float32)
        for (producer, expansion, consumer, failure) in (
            (large_controller, completion, physical, ControllerToVdmNonFiniteOutput),
            (controller, completion, large_physical, VdmToPdmNonFiniteOutput),
            (controller, large_completion, identity, VdmToPdmNonFiniteOutput),
        )
            cpu = projection_graph(producer, consumer; completion=expansion)
            gpu = prepare_captured_graph(
                projection_graph(producer, consumer; completion=expansion), device)
            project, pdm = map(node -> node.adapter, gpu.nodes)
            @test pdm.input === project.output
            @test !(project.validate_input! isa finite)
            @test pdm.validate_input! isa finite
            @test !(project.validate_output! isa finite)
            @test !(pdm.validate_output! isa finite)
            @test FilterGraphAlgorithms.finite_output(pdm, Val(1))
            @test !FilterGraphAlgorithms.finite_output(pdm, Val(2))

            expected, actual = outputs(4), outputs(4)
            external = (var"controller-command" = Float32[NaN, 1],)
            for (input, rejection) in ((external, ControllerToVdmNonFiniteInput), (bad, failure))
                sentinel!(actual)
                sentinel!(expected)
                @test process!(actual, gpu, input) === rejection
                @test process!(expected, cpu, input) === rejection
                check_sentinel(actual)
                result = process!(actual, gpu, valid)
                @test result === process!(expected, cpu, valid)
                @test all(values(result))
                @test actual.var"requested-pdm-command" ≈ expected.var"requested-pdm-command"
                roles = consumer === identity ? UInt8[1, 1, 2, 0] : UInt8[0, 1, 2, 3]
                @test actual.var"correction-role" == expected.var"correction-role" == roles
            end
            if consumer === identity && isdefined(extension, :CUBLASProjection)
                @test pdm.full_vdm === pdm.output
                @test pdm.project_pdm isa extension.IdentityProjection{Nothing}
                FilterGraphAlgorithms.reset!(pdm)
                synchronize()
                @test Array(pdm.output) == actual.var"requested-pdm-command"
            end
        end
    end

    @testset "direct VDM-to-PDM capture retains external input validation" begin
        prepared = prepare_algorithm(VdmToPdmF32,
            VdmToPdmF32Configuration(active_vdm_count=2, full_vdm_count=4, physical_actuator_count=4))
        replace_parameter!(prepared, "active-to-full", completion)
        replace_parameter!(prepared, "vdm-to-pdm", physical)
        input = device_array(Float32[NaN, 1])
        output = device_array(fill(71.0f0, 4))
        roles = device_array(fill(UInt8(71), 4))
        status = device_array(Int32[0])
        adapter = prepare_capture(CompleteTransition(), device, prepared, (output, roles),
            (input,), status, Int32(1))
        @test !(adapter.validate_input! isa finite)
        enqueue!(adapter)
        synchronize()
        @test complete!(adapter, only(Array(status))) === VdmToPdmNonFiniteInput
        @test Array(roles) == fill(UInt8(71), 4)
        copyto!(input, Float32[2, 4])
        fill!(status, 0)
        enqueue!(adapter)
        synchronize()
        @test complete!(adapter, only(Array(status))) === nothing
        @test Array(output) == Float32[0, 2, 3, 6]
        @test Array(roles) == UInt8[0, 1, 2, 3]
    end
end

end
