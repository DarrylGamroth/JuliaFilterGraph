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
end
