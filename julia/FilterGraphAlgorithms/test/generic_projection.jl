module GenericProjectionTests

import FilterGraphAlgorithms as F
using LinearAlgebra: Diagonal, I
using SparseArrays: sparse
using Test

function check_projections(::Type{T}, δ::T) where {T<:AbstractFloat}
    # The first row cancels down to δ. The BigFloat case loses it even in Float64.
    gain = one(T) + δ
    matrix = T[gain -1; 0 1]
    input = view(T[1, 1, 0], 1:2)
    expected = T[δ, 1]
    output = zeros(T, 2)
    command = F.ControllerToVdmPlan(view(matrix, :, :))
    @test F._process_controller_to_vdm!(output, command, T[NaN, 1]) ===
          F.ControllerToVdmNonFiniteInput
    @test iszero(output)
    @test isnothing(F._process_controller_to_vdm!(output, command, input))
    @test output == expected

    subtract = F.VectorLinearCombinationPlan(2, gain, -one(T))
    scratch = F.VectorLinearCombinationWorkspace(subtract)
    @test eltype(scratch.candidate_output) === T
    @test F.process!(output, scratch, subtract, input, T[1, Inf]) ===
          F.VectorLinearCombinationNonFiniteInput
    @test output == expected
    @test isnothing(F.process!(output, scratch, subtract, input, input))
    @test output == T[δ, δ]
    F.reset!(scratch)
    @test iszero(scratch.candidate_output)

    add = F.VectorLinearCombinationPlan(2, one(T), one(T))
    readback = zeros(T, 2)
    offset = T[δ, 0]
    shifted = T[gain, 1]
    vector = F.VectorOffsetPlan(add, offset)
    @test isnothing(F._process_vector_offset!(output, readback, scratch, vector, input))
    @test output == shifted && readback == offset
    identity = Matrix{T}(I, 2, 2)
    reference = F._physical_offset_reference_plan(add, identity, identity, offset, -one(T))
    fill!(readback, zero(T))
    @test isnothing(F._process_physical_offset_reference!(output, readback, scratch, reference, input))
    @test output == T[1 - δ, 1] && readback == offset
    shape = F.VdmShapeOffsetPlan(identity, identity, offset)
    fill!(readback, zero(T))
    @test isnothing(F._process_vdm_shape_offset!(output, readback, scratch, shape, input))
    @test output == shifted && readback == offset

    completion = T[1 0; 0 1; gain -1]
    physical = F.VdmToPdmPlan(completion, T[0 0 1; 0 1 0])
    workspace = F.VdmToPdmWorkspace(physical)
    @test isnothing(F._process_vdm_to_pdm!(output, workspace, physical, input))
    @test output == expected
    feedback = F.PdmFeedbackToVdmPlan(T[1 0; 0 1], matrix; sparse_feedback=true)
    fb_workspace = F.PdmFeedbackToVdmWorkspace(feedback)
    @test F._process_pdm_feedback_to_vdm!(output, fb_workspace, feedback, T[Inf, 1]) ===
          F.PdmFeedbackToVdmNonFiniteInput
    @test output == expected
    fill!(output, zero(T))
    @test isnothing(F._process_pdm_feedback_to_vdm!(output, fb_workspace, feedback, input))
    @test output == expected
    embedding = F.VdmFeedbackToControllerPlan(T[0 1; 0 0; 1 0])
    controller = ones(T, 3)
    @test isnothing(F._process_vdm_feedback_to_controller!(controller, embedding, output))
    @test controller == T[1, 0, δ]

    dense = F.DenseReconstructorPlan(matrix)
    fill!(output, zero(T))
    @test isnothing(F._process_dense_vector_reconstruction!(
        output, F.DenseReconstructorWorkspace(dense), dense, input,
    ))
    @test output == expected
    pupil = F.DenseReconstructorPlan(T[gain -1 0 0; 0 1 0 0])
    fill!(output, zero(T))
    @test isnothing(F._process_pyramid_pupil_reconstruction!(
        output, F.DenseReconstructorWorkspace(pupil), pupil, ones(T, 4, 1),
    ))
    @test output == expected
    progressive = F.IncrementalDenseReconstructionWorkspace(dense)
    F._accumulate_incremental_dense_reconstruction_columns!(
        progressive.candidate_reconstructed, dense.matrix, input, UInt32[0, 1], 1:2,
    )
    @test progressive.candidate_reconstructed == expected
    for plan in (F.DenseReconstructorPlan(Diagonal(T[gain, gain])),
                 F.DenseReconstructorPlan(T, 2, 2, gain * I),
                 F.DenseReconstructorPlan(sparse(Diagonal(T[gain, gain]))))
        @test isnothing(F._process_dense_vector_reconstruction!(
            output, F.DenseReconstructorWorkspace(plan), plan, input,
        ))
        @test output == T[gain, gain]
    end

    solver = F.SccWeightedRegularizedReconstructionPlan(
        T[1;;], T[1;;]; regularization=zero(T), iterations=2,
        relative_tolerance=eps(T), minimum_diagonal=eps(T),
    )
    solution = zeros(T, 1)
    state = F.SccWeightedRegularizedReconstructionWorkspace(solver)
    @test isnothing(F.process!(solution, state, solver, T[gain], T[1]))
    @test only(solution) == gain
end

@testset "CPU projections preserve the chosen floating-point type" begin
    for T in (Float16, Float32, Float64)
        @testset "$T" begin
            check_projections(T, eps(T))
        end
    end
    setprecision(BigFloat, 256) do
        check_projections(BigFloat, ldexp(one(BigFloat), -100))
    end
end

@testset "Rounding the projection at a Float32 port can expose overflow" begin
    setprecision(BigFloat, 256) do
        weights = Float32[-0.1 -0.6]
        plan = F.ControllerToVdmPlan(BigFloat.(weights))
        projected = zeros(BigFloat, 1)
        for direction in (-1f0, 1f0)
            x = direction * floatmax(Float32)
            requested = direction * ldexp(0.3f0, 128)
            @test isnothing(F._process_controller_to_vdm!(projected, plan, BigFloat[x, x]))
            # Rounding each product separately would falsely accept this command.
            split = fma(weights[1], x, 0f0) + fma(weights[2], x, 0f0)
            @test requested - split == x
            @test requested - Float32(only(projected)) == direction * Inf32
            @test Float32(BigFloat(requested) - only(projected)) == direction * Inf32
        end
    end
end

end
