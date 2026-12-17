module PixelPrefixTests
using Test, FilterGraphAlgorithms, FilterGraphs
using LinearAlgebra
const support = joinpath(@__DIR__, "support")
include(joinpath(support, "scc_pixels.jl"))
include(joinpath(support, "lazy_pixels.jl"))
check_lazy_pixels()

function frame_allocations(outputs, graph, input, metadata)
    process!(outputs, graph, input, metadata)
    return @allocated process!(outputs, graph, input, metadata)
end

struct DetectorRows <: AbstractMatrix{Float32}
    storage::Matrix{Float32}
end
Base.size(image::DetectorRows) = reverse(size(image.storage))
Base.getindex(image::DetectorRows, i::Int, j::Int) = image.storage[j, i]
FilterGraphAlgorithms.row_major_pixels(image::DetectorRows) = vec(image.storage)

function centroid_graph(; tap, strategy=FilterGraphs.Auto)
    selection = (; image_size=(2, 3), mask=[true, true, false, true, true, false],
        input_schema="test.image/1", output_schema=CENTER_OF_GRAVITY_PIXELS_V1)
    measurement = (; pixel_count=4,
        initial_coordinates=[[0f0, 0f0], [1f0, 0f0], [0f0, 1f0], [1f0, 1f0]])
    outputs = ["cog:centroid-offset", "cog:flux", "cog:validity"]
    tap && push!(outputs, "select:selected-pixels")
    return prepare_graph((nodes=[
        (name="select", label="pixel-selection-f32", config=selection),
        (name="cog", label="center-of-gravity-f32", config=measurement)],
        links=["select:selected-pixels" => "cog:pixels"], inputs=["select:image"],
        outputs=outputs); strategy, algorithms=(PixelSelectionF32, CenterOfGravityF32))
end

@testset "Private centroid respects detector order, edits and output taps" begin
    graph = centroid_graph(; tap=false)
    tapped = centroid_graph(; tap=true)
    stored = centroid_graph(; tap=false, strategy=FilterGraphs.Materialized)
    @test FilterGraphs.execution_plan(graph).fused_nodes == (:select, :cog)
    @test isempty(FilterGraphs.execution_plan(tapped).fused_nodes)
    @test FilterGraphs.execution_plan(stored) == (strategy=FilterGraphs.Materialized, fused_nodes=())
    packed = scc_pixel_buffers(stored)
    actual, reference = scc_pixel_buffers(graph), scc_pixel_buffers(tapped)
    image = DetectorRows(Float32[0 2; 1 1; NaN NaN])
    metadata = (image=SampleMetadata(1),)
    pixels = only(graph.node_outputs[1])
    fill!(pixels, -1f0)
    @test frame_allocations(actual, graph, (; image), metadata) == 0
    @test actual.var"centroid-offset" == [0.5f0, 0.75f0]
    for column in (2, 3, 1)
        for g in (graph, tapped, stored)
            g.nodes[1].prepared.plan.selected_columns[2] = column
        end
        process!(actual, graph, (; image), metadata)
        process!(reference, tapped, (; image), metadata)
        process!(packed, stored, (; image), metadata)
        @test isequal(actual, packed)
        @test isequal(only(stored.node_outputs[1]), reference.var"selected-pixels")
        @test isequal(actual, NamedTuple{keys(actual)}(reference))
        @test isequal(reference.var"selected-pixels"[2], image[1, column])
        @test only(actual.validity) == (column != 3)
        @test all(==(-1f0), pixels)
    end
end

@testset "Calibration replacement keeps the gap between windows private" begin
    graph = window_graph(; neutral=true, width=22)
    plane = only(graph.node_outputs[1])
    fill!(plane, NaN32)
    dims = graph.input_formats.raw.shape
    raw = fill(UInt16(2), dims)
    outputs = scc_pixel_buffers(graph)
    for gain in (1f0, 2f0)
        FilterGraphAlgorithms.replace_parameter!(graph.nodes[1].prepared, :flat, fill(gain, dims))
        @test frame_allocations(outputs, graph, (; raw), (raw=SampleMetadata(1),)) == 0
        @test all(==(2 * 22^2 * gain), outputs.flux)
        @test isnan(plane[23, 23])
    end
end

@testset "Completion snapshots share only exact coefficients" begin
    completion = Float32[1 0; 0 1; 0.5 0.5]
    inverse = Matrix{Float32}(I, 3, 3)
    shape = VdmShapeOffsetPlan(completion, inverse, ones(Float32, 3))
    plans = Any[shape, VdmToPdmPlan(completion, inverse)]
    touched = BitVector([false, true])
    FilterGraphs._share_completion_maps!(plans, touched)
    @test all(touched)
    @test plans[1].active_to_full === plans[2].active_to_full
    @test plans[1].active_offset == shape.active_offset
    completion[1, 2] = -0f0
    plans[2] = VdmToPdmPlan(completion, inverse)
    FilterGraphs._share_completion_maps!(plans, touched)
    @test !signbit(plans[1].active_to_full[1, 2])
    @test signbit(plans[2].active_to_full[1, 2])
end

@testset "Private pixel stages follow edits to prepared arrays" begin
    graph = window_graph(; neutral=true)
    raw = fill(UInt16(4), graph.input_formats.raw.shape)
    outputs = scc_pixel_buffers(graph)
    calibration = graph.nodes[1].prepared.plan
    calibration.flat[1, 1] = 2f0
    calibration.background[1, 1] = 1f0
    process!(outputs, graph, (; raw))
    @test first(outputs.flux) == 18f0

    graph = residual_graph()
    reference = FilterGraphs._select_execution_outputs(
        residual_graph(; tap=true), keys(graph.output_formats),
    )
    actual, expected = scc_pixel_buffers(graph), scc_pixel_buffers(reference)
    for (sequence, level) in enumerate((9f0, 3f0, 6f0))
        kind = isodd(sequence) ? ChoppedImageFringed : ChoppedImageUnfringed
        metadata = (image=scc_pixel_sample(sequence, kind),)
        image = fill(level, 2, 5)
        for g in (graph, reference)
            indices = g.nodes[4].prepared.plan.selected_indices
            indices[end] = sequence == 2 ? 1 : length(indices)
        end
        status = process!(expected, reference, (; image), metadata)
        @test process!(actual, graph, (; image), metadata) == status
        @test isequal(actual, expected)
    end
end
end
