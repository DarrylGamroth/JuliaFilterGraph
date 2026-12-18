const SHACK_HARTMANN_RECONSTRUCTION_GRAPH_TEXT = """
filter.graph = {
    nodes = [
        {
            type = ndarray
            name = reconstruct
            label = dense-vector-reconstructor-f32
            config = {
                output_count = 3
                input_count = 4
                input_schema = pipewireao/shack-hartmann-slopes-f32/1
                reconstructor_schema = pipewireao/shwfs-reconstructor-f32/1
                initial_reconstructor = [
                     1.0  2.0 3.0  4.0
                    -1.0  0.0 2.0 -2.0
                     0.5 -0.5 1.5 -1.5
                ]
                output_schema = pipewireao/controller-residual-error-f32/1
            }
        }
    ]
    links = []
    inputs = [ { name = slopes endpoint = "reconstruct:ordered-input" } "reconstruct:reconstructor" ]
    outputs = [ { name = reconstructed endpoint = "reconstruct:output" } ]
}
"""

const PYRAMID_RECONSTRUCTION_GRAPH_TEXT = """
filter.graph = {
    nodes = [
        {
            type = ndarray
            name = reconstruct
            label = dense-vector-reconstructor-f32
            config = {
                output_count = 3
                input_count = 4
                input_schema = pipewireao/pyramid-i4q-signal-f32/1
                reconstructor_schema = pipewireao/pyramid-i4q-reconstructor-f32/1
                initial_reconstructor = [
                     1.0 0.0 0.0 0.0
                     0.0 1.0 1.0 0.0
                    -1.0 0.0 0.0 0.5
                ]
                output_schema = pipewireao/controller-residual-error-f32/1
            }
        }
    ]
    links = []
    inputs = [ "reconstruct:ordered-input" "reconstruct:reconstructor" ]
    outputs = [ "reconstruct:output" ]
}
"""

const DENSE_VECTOR_RECONSTRUCTION_GRAPH_TEXT = """
filter.graph = {
    nodes = [
        {
            type = ndarray
            name = reconstruct
            label = dense-vector-reconstructor-f32
            config = {
                input_count = 3
                output_count = 2
                initial_reconstructor = [
                     1.0  10.0  100.0
                    -1.0 -10.0 -100.0
                ]
                input_schema = org.example.ao.ordered-input/1
                output_schema = org.example.ao.reconstructed-output/1
                reconstructor_schema = org.example.ao.dense-reconstructor/1
            }
        }
    ]
    links = []
    inputs = [ "reconstruct:ordered-input" "reconstruct:reconstructor" ]
    outputs = [ "reconstruct:output" ]
}
"""

const SHACK_HARTMANN_MEASURE_RECONSTRUCT_GRAPH_TEXT = """
filter.graph = {
    nodes = [
        {
            type = ndarray
            name = measure
            label = shack-hartmann-image-f32
            config = {
                image_size = [2, 2]
                image_schema = pipewireao/calibrated-pixels-f32/1
                subaperture_size = [1, 2]
                subaperture_count = 2
                initial_subaperture_origins = [ [0 0] [1 0] ]
                coordinate_scale = 1.0
                pixel_threshold = 0.0
                flux_threshold = 0.0
                reference_slopes = [ 0.0 0.0 0.0 0.0 ]
                active = [ true true ]
            }
        }
        {
            type = ndarray
            name = reconstruct
            label = dense-vector-reconstructor-f32
            config = {
                output_count = 1
                input_count = 4
                input_schema = pipewireao/shack-hartmann-slopes-f32/1
                reconstructor_schema = pipewireao/shwfs-reconstructor-f32/1
                initial_reconstructor = [ 1.0 0.0 0.0 0.0 ]
                output_schema = pipewireao/controller-residual-error-f32/1
            }
        }
    ]
    links = [
        { output = "measure:slopes" input = "reconstruct:ordered-input" }
    ]
    inputs = [
        "measure:image"
        "measure:subaperture-origins"
        "measure:coordinates"
        "measure:reference-slopes"
        "measure:thresholds"
        "measure:active"
        "reconstruct:reconstructor"
    ]
    outputs = [ { name = reconstructed endpoint = "reconstruct:output" } ]
}
"""

function reconstruction_graph_allocation_bytes(outputs, graph, inputs)
    return @allocated process!(outputs, graph, inputs)
end

@testset "complete-frame reconstructors prepare as Graph Nodes" begin
    shack_graph = prepare_graph_text(
        SHACK_HARTMANN_RECONSTRUCTION_GRAPH_TEXT;
        algorithms=(DenseVectorReconstructorF32,),
    )
    slopes = Float32[2 -1; 0.5 4]
    reconstructed = zeros(Float32, 3)
    outputs = (reconstructed=reconstructed,)
    inputs = (slopes=slopes,)
    @test keys(shack_graph.input_formats) == (:slopes,)
    @test keys(shack_graph.parameter_formats) == (:reconstructor,)
    @test shack_graph.parameter_formats.reconstructor.schema ==
          SHWFS_RECONSTRUCTOR_V1
    @test process!(outputs, shack_graph, inputs) == (reconstructed=true,)
    @test reconstructed == Float32[17.5, -9, -3.75]
    @test reconstruction_graph_allocation_bytes(outputs, shack_graph, inputs) == 0

    pyramid_graph = prepare_graph_text(
        PYRAMID_RECONSTRUCTION_GRAPH_TEXT;
        algorithms=(DenseVectorReconstructorF32,),
    )
    signal = Float32[1 2; 3 4]
    fill!(reconstructed, 0.0f0)
    input_names = (Symbol("ordered-input"),)
    outputs = (output=reconstructed,)
    pyramid_inputs = NamedTuple{input_names}((signal,))
    @test keys(pyramid_graph.input_formats) == input_names
    @test pyramid_graph.parameter_formats.reconstructor.schema ==
          PYRAMID_I4Q_RECONSTRUCTOR_V1
    @test process!(outputs, pyramid_graph, pyramid_inputs) ==
          (output=true,)
    @test reconstructed == Float32[1, 5, 1]
    @test reconstruction_graph_allocation_bytes(
        outputs,
        pyramid_graph,
        pyramid_inputs,
    ) == 0
end

@testset "Shack-Hartmann measurement and reconstruction dogfood Graph links" begin
    graph = prepare_graph_text(
        SHACK_HARTMANN_MEASURE_RECONSTRUCT_GRAPH_TEXT;
        algorithms=(ShackHartmannImageF32, DenseVectorReconstructorF32),
    )
    @test map(node -> node.name, graph.nodes) == (:measure, :reconstruct)
    @test keys(graph.input_formats) == (:image,)
    @test keys(graph.output_formats) == (:reconstructed,)

    image = Float32[1 2; 3 4]
    reconstructed = zeros(Float32, 1)
    outputs = (reconstructed=reconstructed,)
    inputs = (image=image,)
    @test process!(outputs, graph, inputs) == (reconstructed=true,)
    @test reconstructed ≈ Float32[1 / 6]
    @test reconstruction_graph_allocation_bytes(outputs, graph, inputs) == 0

    metadata = SampleMetadata(91, 0; timestamp_nanoseconds=9001, terminal=true)
    @test process!(outputs, graph, inputs, (image=metadata,)) ==
          (reconstructed=true,)
    @test FilterGraphs.output_metadata(graph).reconstructed == metadata
end

@testset "Private X/Y layout preserves slopes and rejection on replacement" begin
    for weighted in (false, true)
        text = SHACK_HARTMANN_MEASURE_RECONSTRUCT_GRAPH_TEXT
        if weighted
            text = replace(text,
                "shack-hartmann-image-f32" => "shack-hartmann-weighted-centroid-f32",
                "active = " => "initial_weights = [ [1 1] [1 1] ] active = ",
                "measure:active" => "measure:active\" \"measure:weights",
            )
        end
        algorithms = (ShackHartmannImageF32, ShackHartmannWeightedCentroidF32,
            DenseVectorReconstructorF32)
        direct = prepare_graph_text(text; algorithms)
        ordinary = prepare_graph_text(text; algorithms, strategy=FilterGraphs.Materialized)
        tapped = prepare_graph_text(replace(text,
            "outputs = [" => "outputs = [ \"measure:slopes\" "); algorithms)
        @test strides(first(first(direct.node_outputs))) == (2, 1)
        @test first(first(ordinary.node_outputs)) isa Matrix
        @test first(first(tapped.node_outputs)) isa Matrix
        if !weighted
            shared = prepare_graph_text(replace(text,
                "    ]\n    links = [" => """
                    { type = ndarray name = summary label = shack-hartmann-summary-f32
                      config = { subaperture_count = 2 } }
                    ]
                    links = [
                        { output = "measure:slopes" input = "summary:slopes" }
                        { output = "measure:flux" input = "summary:flux" }
                        { output = "measure:validity" input = "summary:validity" }
                    """,
                "outputs = [" => "outputs = [ \"summary:summary\" ",
            ); algorithms=(algorithms..., ShackHartmannSummaryF32))
            @test first(first(shared.node_outputs)) isa Matrix
        end
        scratch = direct.nodes[2].prepared.workspace.ordered_input
        fill!(scratch, NaN32)
        inputs = (image=Float32[1 2; 3 4],)
        expected = Float32[]
        for graph in (direct, ordinary)
            outputs = (reconstructed=zeros(Float32, 1),)
            replace_parameters!(graph, :reconstructor => Float32[1 2 4 8])
            @test process!(outputs, graph, inputs) == (reconstructed=true,)
            @test reconstruction_graph_allocation_bytes(outputs, graph, inputs) == 0
            previous = copy(outputs.reconstructed)
            @test previous[1] ≈ 1/6 + 4/14
            replace_parameters!(graph, Symbol("reference-slopes") => Float32[0 -1; 0 -2])
            @test process!(outputs, graph, inputs) == (reconstructed=true,)
            @test only(outputs.reconstructed) ≈ 1/6 + 2 + 4/14 + 16
            push!(expected, only(outputs.reconstructed))
            replace_parameters!(graph, :reconstructor => fill(floatmax(Float32), 1, 4))
            replace_parameters!(graph, Symbol("reference-slopes") => fill(-2f0, 2, 2))
            @test process!(outputs, graph, inputs) === DenseReconstructionNonFiniteOutput
            @test only(outputs.reconstructed) == last(expected)
            if graph === direct
                @test all(isnan, scratch)
            end
            reset!(graph)
            replace_parameters!(graph, :reconstructor => Float32[1 2 4 8])
            replace_parameters!(graph, Symbol("reference-slopes") => zeros(Float32, 2, 2))
            @test process!(outputs, graph, inputs) == (reconstructed=true,)
            @test outputs.reconstructed == previous
        end
        @test expected[1] === expected[2]
        @test first(first(direct.node_outputs)) == first(first(ordinary.node_outputs))
        @test all(iszero, scratch)
    end
end

@testset "Graph reconstructor replacement is failure-atomic" begin
    graph = prepare_graph_text(
        SHACK_HARTMANN_RECONSTRUCTION_GRAPH_TEXT;
        algorithms=(DenseVectorReconstructorF32,),
    )
    original = only(graph.nodes).prepared.plan
    invalid = zeros(Float32, 3, 4)
    invalid[1, 1] = NaN32
    @test_throws ArgumentError replace_parameters!(
        graph,
        :reconstructor => invalid,
    )
    @test only(graph.nodes).prepared.plan === original

    replacement = Float32[
        1 0 0 0
        0 1 0 0
        0 0 1 0
    ]
    @test replace_parameters!(graph, :reconstructor => replacement) === graph
    reconstructed = zeros(Float32, 3)
    @test process!(
        (reconstructed=reconstructed,),
        graph,
        (slopes=Float32[2 -1; 0.5 4],),
    ) == (reconstructed=true,)
    @test reconstructed == Float32[2, -1, 0.5]
end

@testset "dense vector reconstruction preserves Graph metadata and publication" begin
    graph = prepare_graph_text(
        DENSE_VECTOR_RECONSTRUCTION_GRAPH_TEXT;
        algorithms=(DenseVectorReconstructorF32,),
    )
    @test keys(graph.input_formats) == (Symbol("ordered-input"),)
    @test keys(graph.output_formats) == (:output,)
    @test graph.input_formats[Symbol("ordered-input")].schema ==
          "org.example.ao.ordered-input/1"
    @test graph.output_formats.output.schema ==
          "org.example.ao.reconstructed-output/1"
    @test graph.parameter_formats.reconstructor.schema ==
          "org.example.ao.dense-reconstructor/1"

    output = fill(71.0f0, 2)
    metadata = SampleMetadata(
        77,
        0;
        timestamp_nanoseconds=7_700,
        terminal=true,
        discontinuity=true,
    )
    input_name = Symbol("ordered-input")
    inputs = NamedTuple{(input_name,)}((Float32[2, 3, 4],))
    input_metadata = NamedTuple{(input_name,)}((metadata,))
    outputs = (output=output,)
    @test process!(outputs, graph, inputs, input_metadata) ==
          (output=true,)
    @test output == Float32[432, -432]
    @test FilterGraphs.output_metadata(graph).output == metadata

    @test replace_parameters!(
        graph,
        :reconstructor => fill(floatmax(Float32), 2, 3),
    ) === graph
    published_output = copy(output)
    published_metadata = FilterGraphs.output_metadata(graph)
    @test process!(
        outputs,
        graph,
        NamedTuple{(input_name,)}((Float32[2, 2, 2],)),
        input_metadata,
    ) === DenseReconstructionNonFiniteOutput
    @test output == published_output
    @test FilterGraphs.output_metadata(graph) == published_metadata
end
