using FilterGraphAlgorithms, FilterGraphs, Test
import FilterGraphAlgorithms: process!, reset!

function window_graph(; neutral, tap=false, width=2)
    image_size = (2width + 1, 2width + 2)
    n = prod(image_size)
    calibration = (; image_size, initial_flat=neutral ? nothing :
        [0.51f0 + 0.01f0 * (i % 109) for i in 1:n],
        initial_background=neutral ? nothing : [0.71f0 * (i % 107) - 2.15f0 for i in 1:n])
    spots = (; image_size, image_schema=CALIBRATED_PIXELS_V1, subaperture_size=(width, width),
        subaperture_count=2, initial_subaperture_origins=[[0, 0], [width+1, width+2]],
        coordinate_scale=1f0, pixel_threshold=1f0, flux_threshold=8f0,
        reference_slopes=nothing, active=[true, false])
    outputs = ["spots:slopes", "spots:flux", "spots:validity"]
    tap && push!(outputs, "cal:calibrated")
    return prepare_graph((nodes=[
        (name="cal", label="pixel-calibration-u16-f32", config=calibration),
        (name="spots", label="shack-hartmann-image-f32", config=spots)],
        links=["cal:calibrated" => "spots:image"], inputs=["cal:raw"], outputs=outputs);
        algorithms=(PixelCalibrationU16F32, ShackHartmannImageF32))
end

function residual_graph(; full=true, tap=false, partial=false, strategy=FilterGraphs.Auto)
    return mktemp() do path, io
        write(io, scc_pixel_graph_text(; full))
        flush(io)
        graph = FilterGraphs.read_graph_document(path)["filter.graph"]
        n = full ? 10 : 7
        mask = fill(true, n)
        mask[2] = !partial
        push!(graph["nodes"], Dict("type"=>"ndarray", "name"=>"residual",
            "label"=>"scc-pixel-residual-f32", "config"=>Dict("pixel_count"=>n,
                "mask"=>mask, "initial_reference_image"=>Float32.(1:n),
                "minimum_valid_fraction"=>0.8f0)))
        for (source, dest) in (("difference", "difference"), ("output-validity", "difference-validity"),
                ("pair-status", "pair-status"))
            push!(graph["links"], Dict("output"=>"chop:$source", "input"=>"residual:$dest"))
        end
        graph["outputs"] = ["residual:selected-residuals", "residual:selected-validity",
            "residual:valid-fraction", "chop:pair-status"]
        tap && push!(graph["outputs"], "chop:difference")
        return prepare_graph(graph; strategy, algorithms=(PixelSelectionF32, PixelValidityF32,
            ChoppedImageDifferenceF32, SccPixelResidualF32))
    end
end

function check_lazy_pixels(device=nothing)
    prepare(graph) = isnothing(device) ? graph : prepare_captured_graph(graph, device)
    @testset "Private calibration and tapped plane" for neutral in (true, false), width in (2, 22)
        reference = prepare(window_graph(; neutral, width, tap=true))
        graph = prepare(window_graph(; neutral, width))
        if isnothing(device)
            @test graph.pixel_prefix === Val(:windows)
            @test isnothing(reference.pixel_prefix)
        else
            @test nameof(typeof(graph.nodes[2].adapter.image)) == :_WindowPixels
            @test isnothing(graph.nodes[2].adapter.image.flat) == neutral
        end
        actual, expected = scc_pixel_buffers(graph), scc_pixel_buffers(reference)
        dims = graph.input_formats.raw.shape
        boundary = zeros(UInt16, dims)
        boundary[1] = 8
        for raw in (zeros(UInt16, dims), boundary, fill(UInt16(20), dims),
                reshape(UInt16.(1:prod(dims)), dims), fill(typemax(UInt16), dims))
            process!(expected, reference, (; raw))
            process!(actual, graph, (; raw))
            @test isequal(actual, NamedTuple{keys(actual)}(expected))
        end
    end
    @testset "Chopped residual history, rejection and recovery" for
            (full, tap, partial, strategy) in ((true, false, false, FilterGraphs.Auto),
                (false, false, false, FilterGraphs.Auto), (true, true, false, FilterGraphs.Auto),
                (true, false, true, FilterGraphs.Auto), (false, false, false, FilterGraphs.Materialized))
        graph = prepare(residual_graph(; full, tap, partial, strategy))
        fused = !tap && !partial && strategy == FilterGraphs.Auto
        plan = FilterGraphs.execution_plan(graph)
        @test plan.strategy == strategy
        @test (:residual in plan.fused_nodes) == fused
        reference = FilterGraphs._select_execution_outputs(
            residual_graph(; full, tap=true, partial), keys(graph.output_formats))
        @test isnothing(reference.pixel_prefix)
        if isnothing(device)
            @test !isnothing(graph.pixel_prefix) == fused
        else
            @test (nameof(typeof(graph.nodes[4].adapter)) == :FusedSccResidual) == fused
        end
        actual, expected = scc_pixel_buffers(graph), scc_pixel_buffers(reference)
        for (sequence, level) in ((1, 9f0), (2, 3f0), (2, 0f0), (3, NaN32), (4, 2f0),
                (5, 6f0), (7, floatmax(Float32)), (8, -floatmax(Float32)), (9, 4f0), (10, 8f0))
            kind = isodd(sequence) ? ChoppedImageFringed : ChoppedImageUnfringed
            metadata = (image=scc_pixel_sample(sequence, kind),)
            image = fill(level, 2, 5)
            sequence == 5 && (image[1] = Inf32)
            prior = deepcopy(actual)
            status = process!(expected, reference, (; image), metadata)
            @test process!(actual, graph, (; image), metadata) == status
            @test isequal(actual, expected)
            status isa NamedTuple || @test isequal(prior, actual)
        end
        reset!(graph)
        metadata = (image=scc_pixel_sample(11, ChoppedImageFringed),)
        @test process!(actual, graph, (image=ones(Float32, 2, 5),), metadata) ===
            SccPixelResidualIncompletePair
    end
end
