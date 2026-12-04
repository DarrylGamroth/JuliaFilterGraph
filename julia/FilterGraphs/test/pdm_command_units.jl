module PdmCommandUnitTests

using FilterGraphs, FilterGraphAlgorithms, Test
using LinearAlgebra: I, Diagonal
import FilterGraphs: process!

const declarations = (PdmEngineeringOffsetF32, PdmCommandF32, DenseVectorReconstructorF32)
const offset = (name=:offset, label="pdm-engineering-offset-f32", config=(actuator_count=2,))
const inputs = (requested="offset:requested", offset="offset:engineering-offset")

function limiter(demanded, limit)
    return (name=:limit, label="pdm-command-f32",
        config=(actuator_count=2, demanded_schema=demanded,
            command_limits=(-limit, limit), slew_limit=nothing, initial_current=nothing))
end

function projection(name, input_schema, output_schema, matrix)
    return (; name, label="dense-vector-reconstructor-f32",
        config=(; input_count=2, output_count=2, input_schema, output_schema,
            initial_reconstructor=matrix, coefficient_storage="structured-fp32",
            reconstructor_schema="test/calibrated-command-map/1"))
end

function test_command_units(device=nothing)
    @testset "Explicit mirror-command conversions" begin
        for mode in ("tick-aligned", "source-exposure"), input in
                (REQUESTED_PDM_COMMAND_V1, PDM_ENGINEERING_OFFSET_V1, FilterGraphAlgorithms.APPLIED_DM_COMMAND_OPD_UM_V1)
            delay = FrameDelayF32Configuration(; extent=2, delay_frames=1, initial_value=0f0,
                input_schema=input, output_schema=REQUESTED_PDM_COMMAND_OPD_M_V1,
                metadata_mode=mode)
            @test_throws ArgumentError prepare_algorithm(FrameDelayF32, delay)
        end
        for (demanded, requested, feedback, forward, reverse, limit, expected) in (
            (ACTUATOR_COMMAND_OPD_M_V1, REQUESTED_PDM_COMMAND_OPD_M_V1,
                PDM_CONSTRAINT_FEEDBACK_OPD_M_V1, 1f-6 * I, 1f6 * I, 1f-6, Float32[1f-6, -0.5f-6]),
            (NATIVE_PDM_COMMAND_V1, REQUESTED_NATIVE_PDM_COMMAND_V1,
                NATIVE_PDM_CONSTRAINT_FEEDBACK_V1, Diagonal(Float32[4, 2]), Diagonal(Float32[0.25, 0.5]),
                4f0, Float32[4, -1]),
        )
            command = limiter(demanded, limit)
            from_command = projection(:from_command, feedback, PDM_CONSTRAINT_FEEDBACK_V1, reverse)
            edges = ((output="offset:requested-with-offset", input="limit:requested"),
                (output="limit:constraint-feedback", input="from_command:ordered-input"))
            outputs = (command="limit:demanded", feedback="from_command:output")
            unconverted = (nodes=(offset, command, from_command), links=edges, inputs=inputs, outputs=outputs)
            @test_throws "output schema '$REQUESTED_PDM_COMMAND_V1', input schema '$requested'" prepare_graph(
                unconverted; algorithms=declarations)

            to_command = projection(:to_command, REQUESTED_PDM_COMMAND_V1, requested, forward)
            nodes = (offset, to_command, command, from_command)
            links = ((output="offset:requested-with-offset", input="to_command:ordered-input"),
                (output="to_command:output", input="limit:requested"), edges[2])
            spec = (; nodes, links, inputs, outputs)
            wrong_feedback = projection(:from_command, PDM_CONSTRAINT_FEEDBACK_V1, PDM_CONSTRAINT_FEEDBACK_V1, reverse)
            @test_throws "output schema '$feedback', input schema '$PDM_CONSTRAINT_FEEDBACK_V1'" prepare_graph(
                merge(spec, (nodes=(offset, to_command, command, wrong_feedback),)); algorithms=declarations)

            graph = prepare_graph(spec; algorithms=declarations)
            replace_parameters!(graph, :offset=>Float32[0.5, -0.5])
            owner = isnothing(device) ? graph : prepare_captured_graph(graph, device)
            result = (command=zeros(Float32, 2), feedback=zeros(Float32, 2))
            @test process!(result, owner, (requested=Float32[1, 0],)) == (command=true, feedback=true)
            @test result.command ≈ expected
            @test result.feedback ≈ Float32[0.5, 0]
            saved = map(copy, result)
            @test process!(result, owner, (requested=Float32[Inf, 0],)) === PdmEngineeringOffsetNonFiniteInput
            @test result == saved
        end
    end
end

end

PdmCommandUnitTests.test_command_units()
