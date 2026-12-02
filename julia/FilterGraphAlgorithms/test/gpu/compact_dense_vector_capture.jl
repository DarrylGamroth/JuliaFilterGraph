using LinearAlgebra: Diagonal, I
using SparseArrays: sparse

function run_compact_dense_vector_capture_tests(device, ext, to_device, device_zeros,
        synchronize)
    @testset "captured dense-vector frame status binding" begin
        count = 3
        prepared = prepare_algorithm(DenseVectorReconstructorF32,
            DenseVectorReconstructorF32Configuration(input_count=count, output_count=count,
                initial_reconstructor=I, input_schema="org.example.test.input/1",
                output_schema="org.example.test.output/1",
                reconstructor_schema="org.example.test.calibration/1"))
        input = device_zeros(Float32, count)
        output = device_zeros(Float32, count)
        capture(status) = FilterGraphAlgorithms.prepare_capture(CompleteTransition(),
            device, prepared, (output,), (input,), status, Int32(1))
        @test_throws ArgumentError capture(device_zeros(Int32, 0))
        @test_throws ArgumentError capture(device_zeros(Int32, 2))
        @test_throws ArgumentError capture(device_zeros(Float32, 1))
        for port in (input, output)
            status = reinterpret(Int32, view(port, count:count))
            @test ext._capture_arrays_overlap(port, status)
            @test_throws ArgumentError capture(status)
        end
    end

    @testset "captured compact dense-vector calibration" begin
        count = 523
        columns = [count; 1; 1; 3; 5:277]
        rows = length(columns)
        selection = sparse(1:rows, columns, ones(Float32, rows), rows, count)
        diagonal = Diagonal(vcat(floatmax(Float32), fill(-2f0, count - 1)))
        subnormal = nextfloat(0f0)
        values = fill(0.25f0, count)
        values[1:4] .= (-0f0, 1f0, -subnormal, 0f0)
        inputs = (var"ordered-input"=copy(values),)
        metadata(sequence) = (var"ordered-input"=SampleMetadata(sequence),)

        for (matrix, storage, coefficient_storage) in (
                (diagonal, diagonal.diag, "fp32"),
                (selection, columns, "fp32"),
                (Matrix(selection), columns, "structured-fp32"))
            rows = size(matrix, 1)
            graph = mktemp() do path, io
                write(io, """
                filter.graph = {
                  nodes = [ { type = ndarray name = reconstruct label = dense-vector-reconstructor-f32
                    config = { input_count = $count output_count = $rows initial_reconstructor = null
                      coefficient_storage = "$coefficient_storage"
                      input_schema = org.example.test.input/1 output_schema = org.example.test.output/1
                      reconstructor_schema = org.example.test.calibration/1 } } ]
                  inputs = [ "reconstruct:ordered-input" "reconstruct:reconstructor" ]
                  outputs = [ "reconstruct:output" ]
                }
                """)
                flush(io)
                prepare_graph(path; algorithms=(DenseVectorReconstructorF32,))
            end
            replace_parameters!(graph, :reconstructor => matrix)
            captured = prepare_captured_graph(graph, device)
            prepared = only(graph.nodes).prepared
            adapter = only(captured.nodes).adapter
            @test adapter.reconstruct isa ext.CompactReconstructorProjection
            @test adapter.reconstructor === nothing
            coefficients = adapter.reconstruct.coefficients
            @test Array(coefficients) == storage

            expected = zeros(Float32, rows)
            @test FilterGraphAlgorithms.process!(expected, prepared, values) === nothing
            outputs = (output=fill(71f0, rows),)
            call(sequence) = FilterGraphs.process!(outputs, captured, inputs, metadata(sequence))
            @test call(1) == (output=true,)
            @test reinterpret(UInt32, outputs.output) == reinterpret(UInt32, expected)
            published = FilterGraphs.output_metadata(captured)
            for nonfinite in (NaN32, Inf32, -Inf32)
                # Coordinate 2 is never selected by the rectangular gather.
                inputs.var"ordered-input"[2] = nonfinite
                @test call(2) === DenseReconstructionNonFiniteInput
                @test isequal(outputs.output, expected)
                @test FilterGraphs.output_metadata(captured) == published
            end
            inputs.var"ordered-input"[2] = values[2]
            if matrix === diagonal
                inputs.var"ordered-input"[1] = 2f0
                @test call(3) === DenseReconstructionNonFiniteOutput
                @test isequal(outputs.output, expected)
                @test FilterGraphs.output_metadata(captured) == published
                inputs.var"ordered-input"[1] = values[1]
            end
            @test call(4) == (output=true,)
            @test isequal(outputs.output, expected)

            direct_input = to_device(values)
            direct_output = to_device(fill(71f0, rows))
            status = to_device(Int32[0x103])
            direct = FilterGraphAlgorithms.prepare_capture(CompleteTransition(), device,
                prepared, (direct_output,), (direct_input,), status, Int32(2))
            FilterGraphAlgorithms.enqueue!(direct)
            synchronize()
            @test only(Array(status)) == 0x103
            @test all(==(71f0), Array(direct_output))

            overlap = device_zeros(Float32, count + rows - 1)
            @test_throws ArgumentError FilterGraphAlgorithms.prepare_capture(
                CompleteTransition(), device, prepared, (view(overlap, count:length(overlap)),),
                (view(overlap, 1:count),), status, Int32(2),
            )
        end
    end

    @testset "captured uniform scaling by $scale preserves scalar product" for scale in (1f0, -0.25f0)
        values = Float32[0, -0.0, nextfloat(0f0), -nextfloat(0f0), 1, -2]
        count = length(values)
        prepared = prepare_algorithm(DenseVectorReconstructorF32,
            DenseVectorReconstructorF32Configuration(input_count=count, output_count=count,
                initial_reconstructor=scale * I, input_schema="org.example.test.input/1",
                output_schema="org.example.test.output/1",
                reconstructor_schema="org.example.test.calibration/1"))
        input = to_device(values)
        output = device_zeros(Float32, count)
        status = device_zeros(Int32, 1)
        captured = FilterGraphAlgorithms.prepare_capture(CompleteTransition(), device,
            prepared, (output,), (input,), status, Int32(1))
        if isone(scale)
            @test captured.reconstruct isa ext.IdentityProjection
        else
            @test captured.reconstruct isa ext.CompactReconstructorProjection
            @test captured.reconstruct.coefficients === scale
        end
        @test captured.reconstructor === nothing

        FilterGraphAlgorithms.enqueue!(captured)
        synchronize()
        @test iszero(only(Array(status)))
        expected = scale .* values
        @test reinterpret(UInt32, Array(output)) == reinterpret(UInt32, expected)

        bad = copy(values)
        bad[end] = NaN32
        copyto!(input, bad)
        FilterGraphAlgorithms.enqueue!(captured)
        synchronize()
        @test FilterGraphAlgorithms.complete!(captured, only(Array(status))) ===
            DenseReconstructionNonFiniteInput
        @test isequal(Array(output), expected)
    end
end
