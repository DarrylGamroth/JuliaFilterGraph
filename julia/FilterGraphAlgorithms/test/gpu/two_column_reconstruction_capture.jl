module TwoColumnReconstructionCaptureTests

using CUDA, FilterGraphAlgorithms, FilterGraphs, Test
import FilterGraphAlgorithms: enqueue!, prepare_capture
import FilterGraphs: process!, reset!

const FGA = FilterGraphAlgorithms
const CUDAX = Base.get_extension(FGA, :FilterGraphAlgorithmsCUDAExt)

function reconstruction_graph(matrix; schema="org.example.test.reconstructor/1",
        input_schema="org.example.test.reconstruction-input/1",
        output_schema="org.example.test.reconstruction-output/1")
    rows, columns = size(matrix)
    graph = mktemp() do path, io
        write(io, """
        filter.graph = {
          nodes = [
            { type = ndarray name = upstream label = vector-offset-f32
              config = { extent = $columns schema = $input_schema } }
            { type = ndarray name = reconstruct label = dense-vector-reconstructor-f32
              config = { input_count = $columns output_count = $rows initial_reconstructor = null
                input_schema = $input_schema
                output_schema = $output_schema
                reconstructor_schema = $schema } }
          ]
          links = [ { output = "upstream:output" input = "reconstruct:ordered-input" } ]
          inputs = [ "upstream:requested" "reconstruct:reconstructor" ]
          outputs = [ "reconstruct:output" ]
        }
        """)
        flush(io)
        prepare_graph(path; algorithms=(VectorOffsetF32, DenseVectorReconstructorF32))
    end
    replace_parameters!(graph, :reconstructor => matrix)
    return graph
end

function native_node_count(adapter)
    enqueue!(adapter)
    CUDA.synchronize()
    graph = CUDA.capture(() -> enqueue!(adapter))
    count = Ref{Csize_t}(0)
    CUDA.CUDACore.cuGraphGetNodes(graph, C_NULL, count)
    return count[]
end

@testset "Captured native mirror feedback uses the fixed Float64 tree" begin
    for (rows, columns) in ((13, 69), (2, 519))
        matrix = zeros(Float32, rows, columns)
        matrix[:, 1] .= 2.0f0^60
        matrix[:, 2] .= 1
        matrix[:, 17] .= -2.0f0^60
        if columns >= 131
            # Lane 3 loses the unit at 2^60 in FP64, then cancels to zero
            # across the four-load boundary. Reassociating preserves the unit.
            matrix[1, 3:32:131] .= (2.0f0^60, 1f0, -2.0f0^60, 3f0, -3f0)
        end
        graph = reconstruction_graph(matrix;
            input_schema=NATIVE_PDM_CONSTRAINT_FEEDBACK_V1,
            output_schema=CONTROLLER_CONSTRAINT_FEEDBACK_V1)
        captured = prepare_captured_graph(graph, CUDA.device())
        adapter = last(captured.nodes).adapter
        @test native_node_count(adapter) == 1
        outputs = (output=zeros(Float32, rows),)
        x = ones(Float32, columns)
        @test process!(outputs, captured, (requested=x,)) == (output=true,)
        @test outputs.output == ones(Float32, rows)
        x[1] = floatmax(Float32)
        @test process!(outputs, captured, (requested=x,)) === DenseReconstructionNonFiniteOutput
        @test outputs.output == ones(Float32, rows)
        x[end] = NaN32
        @test process!(outputs, captured, (requested=x,)) === VectorLinearCombinationNonFiniteInput
        @test outputs.output == ones(Float32, rows)
        x[end] = 0
        x[17] = floatmax(Float32)
        @test process!(outputs, captured, (requested=x,)) == (output=true,)
        @test outputs.output == ones(Float32, rows)
    end
end

@testset "CUDA two-column GEMV bound and captured failure priority" begin
    old_mode, old_precision = CUDA.CUDACore.math_mode(), CUDA.CUDACore.math_precision()
    try
        CUDA.math_mode!(CUDA.PEDANTIC_MATH)
        mask = Float32[1 0 0; 0 0 0; 0 0 1]
        almost = copy(mask)
        almost[1, 2] = nextfloat(0f0)
        @test !CUDAX._binary_diagonal(almost)
        almost[1, 2] = 1
        for (coefficients, bounded) in ((mask, true), (almost, false))
            captured = prepare_captured_graph(reconstruction_graph(coefficients), CUDA.device())
            adapter = last(captured.nodes).adapter
            @test CUDAX._finite_dense_reconstruction_output(
                adapter.reconstruct, adapter.validate_input!) == bounded
            outputs = (output=fill(71f0, 3),)
            invalid = (requested=Float32[1, NaN, 2],)
            @test process!(outputs, captured, invalid) === VectorLinearCombinationNonFiniteInput
            huge = (requested=fill(floatmax(Float32), 3),)
            if bounded
                @test process!(outputs, captured, huge) == (output=true,)
                @test outputs.output == Float32[floatmax(Float32), 0, floatmax(Float32)]
            else
                @test process!(outputs, captured, huge) === DenseReconstructionNonFiniteOutput
                @test outputs.output == fill(71f0, 3)
            end
        end
        matrix = Float32[0.5 0.4375; -0.625 0.125; 0.125 -0.75]
        oversized = copy(matrix)
        oversized[1, :] .= (0.75f0, 0.5f0)
        @test CUDAX._finite_two_column_gemv(matrix)
        @test !CUDAX._finite_two_column_gemv(oversized)
        @test !CUDAX._finite_two_column_gemv(reshape(Float32[0.5, 0.5], 1, 2))
        @test !CUDAX._finite_two_column_gemv(hcat(matrix, zeros(Float32, 3)))
        @test !CUDAX._finite_two_column_gemv(Float64.(matrix))

        for (fit, launches) in ((matrix, 1), (oversized, 2))
            graph = reconstruction_graph(fit; schema=TIP_TILT_TO_ACTUATORS_V1)
            captured = prepare_captured_graph(graph, CUDA.device())
            adapter = last(captured.nodes).adapter
            @test native_node_count(adapter) == launches
            outputs = (output=fill(71f0, 3),)
            x = fill(floatmax(Float32), 2)
            if fit === oversized
                @test process!(outputs, captured, (requested=x,)) === DenseReconstructionNonFiniteOutput
                @test outputs.output == fill(71f0, 3)
                x .= (0.125f0, -0.25f0)
            end
            @test process!(outputs, captured, (requested=x,)) == (output=true,)
            @test outputs.output == Float32.(BigFloat.(fit) * BigFloat.(x))
        end

        cpu = reconstruction_graph(matrix)
        prepared = last(cpu.nodes).prepared
        input, output, status = CUDA.zeros(Float32, 2), CUDA.zeros(Float32, 3), CUDA.zeros(Int32, 1)
        ordinary = prepare_capture(CompleteTransition(), CUDA.device(), prepared,
            (output,), (input,), status, Int32(2))
        proven = FGA.prepare_validation(ordinary, (true,))
        @test proven.reconstruct === ordinary.reconstruct
        @test proven.reconstruct isa CUDAX.CUBLASProjection
        @test native_node_count(ordinary) == native_node_count(proven) + 2

        # These adapters were prepared with pedantic mode. Restore the output
        # check if their commands are recorded in a different task math mode.
        for mode in (CUDA.DEFAULT_MATH, CUDA.FAST_MATH)
            CUDA.math_mode!(mode)
            @test native_node_count(ordinary) == native_node_count(proven) + 1
        end
        CUDA.math_mode!(CUDA.PEDANTIC_MATH)

        captured = prepare_captured_graph(cpu, CUDA.device())
        bad_graph = prepare_captured_graph(reconstruction_graph(oversized), CUDA.device())
        bounded = last(captured.nodes).adapter
        unbounded = last(bad_graph.nodes).adapter
        @test bounded.validate_input! isa CUDAX._FiniteInput
        @test CUDAX._finite_dense_reconstruction_output(bounded.reconstruct, bounded.validate_input!)
        @test !CUDAX._finite_dense_reconstruction_output(unbounded.reconstruct, unbounded.validate_input!)
        outputs = (output=fill(71f0, 3),)
        near_max = (requested=fill(floatmax(Float32), 2),)
        finite = (requested=Float32[0.125, -0.25],)
        invalid = (requested=Float32[NaN, floatmax(Float32)],)
        for (graph, rejected, failure, valid) in (
            (captured, invalid, VectorLinearCombinationNonFiniteInput, near_max),
            (bad_graph, near_max, DenseReconstructionNonFiniteOutput, finite),
            (bad_graph, invalid, VectorLinearCombinationNonFiniteInput, finite),
        )
            fill!(outputs.output, 71f0)
            @test process!(outputs, graph, rejected) === failure
            @test outputs.output == fill(71f0, 3)
            @test process!(outputs, graph, valid) == (output=true,)
            @test all(isfinite, outputs.output)
            reference = Float64.(graph === captured ? matrix : oversized) * Float64.(valid.requested)
            @test Float64.(outputs.output) ≈ reference rtol=8 * eps(Float32)
            replay = copy(outputs.output)
            reset!(graph)
            @test process!(outputs, graph, valid) == (output=true,)
            @test reinterpret(UInt32, outputs.output) == reinterpret(UInt32, replay)
        end
    finally
        CUDA.math_mode!(old_mode; precision=old_precision)
    end
end

end
