module CapturedLayoutTests

using Test
import FilterGraphAlgorithms as FGA
import FilterGraphs
const FG = FilterGraphs

include("../ext/captured_pupils.jl")
include("../ext/captured_scc_pixels.jl")

node(D, adapter) = FG.CapturedNode{D,typeof(adapter)}(adapter)

# Supply CPU storage and record the planner's adapter choices. The portable
# kernel tests exercise the numerical operations on the resulting layouts.
struct PupilPass end
FGA.preserves_inputs(::PupilPass) = true
FGA._is_pupil_projection(::PupilPass) = true
const _PupilMajorPixels = PermutedDimsArray
_prepare_ordered_pupil_output(::PupilPass, ::PupilPass) = (:ordered, :consume_ordered)

@testset "pupil-major storage requires one private reconstruction edge" begin
    image = node(FGA.PyramidPupilImageF32, PupilPass())
    reconstruct = node(FGA.DenseVectorReconstructorF32, PupilPass())
    nodes = (image, reconstruct)
    pixels = FG.NodeOutput{1,1}()
    routes = ((), (pixels,))
    outputs = ((zeros(Float32, 4, 3), zeros(Float32, 1)), (zeros(Float32, 2),))
    roots = Matrix{Float32}[]
    layout(protected) = _prepare_pupil_layouts(zeros, nodes, routes, protected, outputs,
        roots; extension=@__MODULE__)
    @test layout((pixels,)) === outputs
    @test isempty(roots)
    ordinary = (image, node(FGA.DenseVectorReconstructorF32, nothing))
    @test isnothing(_pupil_reconstructor_consumer(ordinary, routes, pixels))
    staged = layout(())
    values = Float32[1 2 3; 4 5 6; 7 8 9; 10 11 12]
    copyto!(staged[1][1], values)
    @test staged[1][1] == values
    @test vec(only(roots)) == Float32.(1:12)
    @test staged[1][2] === outputs[1][2] && staged[2] === outputs[2]

    # Public pixels keep their declared layout. The producer and consumer
    # can change together only when no second node reads that same value.
    fused = _prepare_pupil_fusion(nodes, routes, (pixels,); extension=@__MODULE__)
    @test map(n -> n.adapter, fused) == (:ordered, :consume_ordered)
    shared = (nodes..., reconstruct)
    fanout = (routes..., (pixels,))
    @test _prepare_pupil_fusion(shared, fanout, (pixels,); extension=@__MODULE__) === shared
    @test _prepare_pupil_layouts(zeros, shared, fanout, (), (outputs..., outputs[2]),
        roots; extension=@__MODULE__) === (outputs..., outputs[2])
    @test length(roots) == 1
end

struct CapturedKernel end
struct CapturedChoppedImage end
struct SccPixelResidual end
struct FusedSccPixelPreparation end
_fuse_scc_pixel_preparation(::CapturedKernel, ::CapturedKernel, ::CapturedChoppedImage,
    pixels, valid) = (; pixels, valid)
_fuse_chopped_residual(stores, ::SccPixelResidual) =
    stores.pixels || stores.valid ? nothing : (:history, :residual)

@testset "SCC elision preserves taps and readers outside the fused prefix" begin
    nodes = (node(FGA.PixelSelectionF32, CapturedKernel()),
        node(FGA.PixelValidityF32, CapturedKernel()),
        node(FGA.ChoppedImageDifferenceF32, CapturedChoppedImage()),
        node(FGA.SccPixelResidualF32, SccPixelResidual()))
    # Stage-local positions differ from the original graph's node indices.
    selected, validity = FG.NodeOutput{2,1}(), FG.NodeOutput{5,1}()
    pair = ntuple(i -> FG.NodeOutput{7,i}(), 3)
    routes = ((), (selected,), (selected, validity), pair)
    indices = (2, 5, 7, 8)
    plan(taps...) = _fuse_captured_scc_pixels(nodes, routes, indices;
        public_routes=taps, extension=@__MODULE__)
    @test plan()[3].adapter == (pixels=true, valid=true)
    @test plan(selected)[3].adapter == (pixels=true, valid=false)
    @test plan(validity)[3].adapter == (pixels=false, valid=true)
    for tapped in pair[1:2]
        @test plan(tapped)[4] === nodes[4]
    end
    private = plan(pair[3])
    @test all(n -> n.adapter isa FusedSccPixelPreparation, private[1:2])
    @test private[3].adapter === :history && private[4].adapter === :residual
    shared = _fuse_captured_scc_pixels((nodes..., nodes[4]), (routes..., pair),
        (indices..., 10); public_routes=(pair[3],), extension=@__MODULE__)
    @test shared[4] === shared[5] === nodes[4]
end

end
