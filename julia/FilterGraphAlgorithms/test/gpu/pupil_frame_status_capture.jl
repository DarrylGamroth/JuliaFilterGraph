module PupilFrameStatusCaptureTests

using CUDA, FilterGraphAlgorithms, FilterGraphs, Test
import FilterGraphAlgorithms: process!

function pupil_node(name, columns)
    return """
        {
            type = ndarray
            name = $name
            label = pyramid-pupil-image-f32
            config = {
                image_size = [4, $columns]
                pupil_size = [1, $columns]
                pupil_origins = [ [0 0] [1 0] [2 0] [3 0] ]
                pupil_mask = null
            }
        }
        """
end

function captured_pupils(columns; second=false)
    nodes = pupil_node("first", columns)
    inputs = """{ name = first_image endpoint = "first:image" }"""
    outputs = """{ name = first_mean endpoint = "first:mean-pupil-intensity" }"""
    if second
        nodes *= pupil_node("second", columns)
        inputs *= """ { name = second_image endpoint = "second:image" }"""
        outputs *= """ { name = second_mean endpoint = "second:mean-pupil-intensity" }"""
    end
    return mktemp() do path, io
        write(io, """
            filter.graph = {
                nodes = [ $nodes ]
                inputs = [ $inputs ]
                outputs = [ $outputs ]
            }
            """)
        flush(io)
        graph = prepare_graph(path; algorithms=(PyramidPupilImageF32,))
        return prepare_captured_graph(graph, CUDA.device())
    end
end

function graph_node_count(owner)
    count = Ref{Csize_t}(0)
    CUDA.CUDACore.cuGraphGetNodes(owner.executable.graph, C_NULL, count)
    return count[]
end

@testset "leading fused pupil initializes reused frame status" begin
    owner = captured_pupils(2)
    @test graph_node_count(owner) == 1
    status = owner.executable.frame_status.value
    image = fill(2.0f0, 4, 2)
    output = (first_mean=Float32[-1],)
    image[4, 2] = NaN32
    @test process!(output, owner, (first_image=image,)) === PyramidPixelImageNonFiniteInput
    @test only(Array(status)) != 0
    @test output.first_mean == Float32[-1]

    image[4, 2] = 2.0f0
    @test process!(output, owner, (first_image=image,)) == (first_mean=true,)
    @test only(Array(status)) == 0
    @test output.first_mean == Float32[2]
end

@testset "later fused pupil preserves an earlier rejection" begin
    owner = captured_pupils(2; second=true)
    @test graph_node_count(owner) == 2
    first, second = fill(2.0f0, 4, 2), fill(4.0f0, 4, 2)
    inputs = (first_image=first, second_image=second)
    outputs = (first_mean=Float32[-1], second_mean=Float32[-1])
    @test process!(outputs, owner, inputs) == (first_mean=true, second_mean=true)
    second_pupil = owner.nodes[2].adapter
    @test only(Array(second_pupil.previous_gain)) == 0.25f0

    first[4, 2] = NaN32
    fill!(second, 8.0f0)
    @test process!(outputs, owner, inputs) === PyramidPixelImageNonFiniteInput
    @test FilterGraphs.rejection_context(owner).node === :first
    @test only(Array(second_pupil.previous_gain)) == 0.25f0
    @test outputs.second_mean == Float32[4]

    first[4, 2] = 2.0f0
    @test process!(outputs, owner, inputs) == (first_mean=true, second_mean=true)
    @test only(Array(second_pupil.previous_gain)) == 0.125f0
    @test outputs.second_mean == Float32[8]
end

@testset "unfused pupil retains a standalone status clear" begin
    owner = captured_pupils(65)
    @test graph_node_count(owner) == 4
    status = owner.executable.frame_status.value
    fill!(status, Int32(0x301))
    CUDA.synchronize()
    image = fill(2.0f0, 4, 65)
    output = (first_mean=Float32[-1],)
    @test process!(output, owner, (first_image=image,)) == (first_mean=true,)
    @test only(Array(status)) == 0
    @test output.first_mean == Float32[2]
end

end # module
