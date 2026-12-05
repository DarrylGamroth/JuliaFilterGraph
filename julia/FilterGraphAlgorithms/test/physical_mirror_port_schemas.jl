module PhysicalMirrorPortSchemaTests

using Test, FilterGraphAlgorithms
import FilterGraphAlgorithms: process!

const FGA = FilterGraphAlgorithms

@testset "Requested physical mirror command schemas" begin
    for schema in (FGA.REQUESTED_PDM_COMMAND_OPD_M_V1, FGA.REQUESTED_NATIVE_PDM_COMMAND_V1)
        projection = prepare_algorithm(VdmToPdmF32, VdmToPdmF32Configuration(
            active_vdm_count=2, full_vdm_count=3, physical_actuator_count=3, requested_schema=schema,
        ))
        @test algorithm_formats(projection)[2].schema == schema
        offset = prepare_algorithm(VdmShapeOffsetF32, VdmShapeOffsetF32Configuration(2, 3, 3, schema))
        @test getproperty.(algorithm_formats(offset)[3:4], :schema) == (schema, schema)
        flat = prepare_algorithm(PdmSystemFlatF32, PdmSystemFlatF32Configuration(
            actuator_count=3, requested_schema=schema,
        ))
        @test getproperty.(algorithm_formats(flat)[1:2], :schema) == (schema, schema)
        requested = Float32[1, -2, 3]
        output = similar(requested)
        @test process!(output, flat, requested) === nothing
        @test output == requested
    end
    for (algorithm, config) in (
        (VdmToPdmF32, VdmToPdmF32Configuration(2, 3, 3, VDM_COMMAND_V1)),
        (VdmShapeOffsetF32, VdmShapeOffsetF32Configuration(2, 3, 3, VDM_COMMAND_V1)),
        (PdmSystemFlatF32, PdmSystemFlatF32Configuration(3, VDM_COMMAND_V1)),
    )
        @test_throws ArgumentError prepare_algorithm(algorithm, config)
    end
end

@testset "Physical mirror constraint feedback schemas" begin
    for schema in (FGA.PDM_CONSTRAINT_FEEDBACK_OPD_M_V1, FGA.NATIVE_PDM_CONSTRAINT_FEEDBACK_V1)
        config = PdmFeedbackToVdmF32Configuration(
            active_vdm_count=2, full_vdm_count=3, physical_actuator_count=3, feedback_schema=schema,
        )
        prepared = prepare_algorithm(PdmFeedbackToVdmF32, config)
        @test algorithm_formats(prepared)[1].schema == schema
    end
    config = PdmFeedbackToVdmF32Configuration(2, 3, 3, false, VDM_COMMAND_V1)
    @test_throws ArgumentError prepare_algorithm(PdmFeedbackToVdmF32, config)
end

@testset "Existing positional configurations retain their default schemas" begin
    projection = prepare_algorithm(VdmToPdmF32, VdmToPdmF32Configuration(2, 3, 3))
    @test algorithm_formats(projection)[2].schema == FGA.REQUESTED_PDM_COMMAND_V1
    offset = prepare_algorithm(VdmShapeOffsetF32, VdmShapeOffsetF32Configuration(2, 3, 3))
    @test getproperty.(algorithm_formats(offset)[3:4], :schema) ==
        (FGA.REQUESTED_PDM_COMMAND_V1, FGA.REQUESTED_PDM_COMMAND_V1)
    flat = prepare_algorithm(PdmSystemFlatF32, PdmSystemFlatF32Configuration(3))
    @test getproperty.(algorithm_formats(flat)[1:2], :schema) ==
        (FGA.REQUESTED_PDM_COMMAND_V1, FGA.REQUESTED_PDM_COMMAND_V1)
    feedback = prepare_algorithm(PdmFeedbackToVdmF32, PdmFeedbackToVdmF32Configuration(2, 3, 3, false))
    @test algorithm_formats(feedback)[1].schema == FGA.PDM_CONSTRAINT_FEEDBACK_V1
end

end
