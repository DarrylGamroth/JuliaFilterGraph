module ReconstructionTests

using FilterGraphAlgorithms, FilterGraphs, Test
import FilterGraphs as FG

function example(sensor, rows)
    path = joinpath(@__DIR__, "data", "examples", sensor, "readout.conf")
    graph = FG.read_graph_document(path)["filter.graph"]
    if rows
        source = first(graph["nodes"])
        source["label"] = sensor == "pyramid" ? "pyramid-measurement-block-f32" :
            "shack-hartmann-measurement-block-f32"
        c = source["config"]
        c["image_size"] = pop!(c, "detector_size")
        c["row_block_rows"] = 2
        for key in ("region_lines", "region_samples", "block_lines",
                "detector_origins", "detector_line_steps", "detector_sample_steps")
            delete!(c, key)
        end
        graph["inputs"] = ["measure:row-block"]
    end
    return graph
end

function compare_frames(description, rows)
    direct = prepare_graph(description; algorithms=algorithms())
    split = prepare_graph(description; algorithms=algorithms(), strategy=FG.Materialized)
    @test length(direct.nodes) == 1
    @test length(split.nodes) == 2
    @test direct.input_formats == split.input_formats
    @test direct.output_formats == split.output_formats
    @test direct.output_conditional == split.output_conditional == (reconstructed=true,)
    input = only(direct.input_formats)
    block = reshape(Float32.(1:prod(input.shape)), input.shape)
    outputs = ntuple(_ -> (reconstructed=fill(-31f0, 3),), 2)
    pack(x) = NamedTuple{keys(direct.input_formats)}((x,))
    function submit(sequence, index; corrupted=false)
        identity = SampleAcquisitionIdentity(ntuple(UInt8, 16), 1, sequence)
        publication = sequence == 7 ? 10 + index : sequence
        exposure = sequence == 6 ? 1 + index : 1
        sample = SampleMetadata(publication, rows ? 2index : index;
            acquisition_identity=identity, exposure_duration_nanoseconds=exposure,
            terminal=index + 1 == first(input.rate), corrupted)
        before = copy(first(outputs).reconstructed)
        results = map(outputs, (direct, split)) do out, graph
            FG.process!(out, graph, pack(block .+ Float32(sequence + index)), pack(sample))
        end
        @test first(results) == last(results)
        @test first(outputs) == last(outputs)
        @test FG.output_metadata(direct) == FG.output_metadata(split)
        first(results).reconstructed || @test first(outputs).reconstructed == before
        return first(results).reconstructed
    end
    for sequence in (1, 2, 4, 5, 6, 7)
        if sequence == 4
            @test !submit(3, 0)
            @test !submit(3, 1; corrupted=true)
        elseif sequence == 5
            FG.reset!(direct)
            FG.reset!(split)
        end
        for i in 1:Int(first(input.rate))
            @test submit(sequence, i-1) == (sequence != 6 && i == first(input.rate))
        end
    end
    if startswith(first(description["nodes"])["label"], "pyramid")
        # The first block contains a selected pixel in both geometries.
        for (graph, out, reason) in zip((direct, split), outputs,
                rows ? (PyramidRowNonFiniteInput, PyramidPixelRowNonFiniteInput) :
                    (PyramidReadoutNonFiniteInput, PyramidReadoutNonFiniteInput))
            before = copy(out.reconstructed)
            metadata = FG.output_metadata(graph)
            @test FG.process!(out, graph, pack(fill(NaN32, size(block))),
                pack(SampleMetadata(20))) === reason
            @test out.reconstructed == before
            @test FG.output_metadata(graph) == metadata
        end
        for i in 1:Int(first(input.rate))
            @test submit(21, i-1) == (i == first(input.rate))
        end
        @test FG.output_metadata(direct).reconstructed.discontinuity
    end
end

@testset "Private detector projection and indexed execution" begin
    for sensor in ("pyramid", "shack-hartmann"), rows in (true, false)
        compare_frames(example(sensor, rows), rows)
    end
    source = example("pyramid", false)
    push!(source["outputs"], Dict("name"=>"observed", "endpoint"=>"measure:count"))
    tapped = prepare_graph(source; algorithms=algorithms())
    @test length(tapped.nodes) == 2
    @test haskey(tapped.output_formats, :observed)
    pop!(source["outputs"])
    projection = last(source["nodes"])["config"]
    projection["initial_reconstructor"][1] = floatmax(Float32)
    @test length(prepare_graph(source; algorithms=algorithms()).nodes) == 2
    projection["input_count"] = 3
    @test_throws GraphConfigurationError prepare_graph(source; algorithms=algorithms())
    projection["input_count"] = 4
    projection["reconstructor_schema"] = SHWFS_RECONSTRUCTOR_V1
    @test_throws GraphConfigurationError prepare_graph(source; algorithms=algorithms())
end

end
