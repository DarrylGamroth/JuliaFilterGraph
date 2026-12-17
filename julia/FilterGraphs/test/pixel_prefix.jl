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
