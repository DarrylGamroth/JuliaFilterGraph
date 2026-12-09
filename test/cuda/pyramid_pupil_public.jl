# Also run with the minimum supported release of FilterGraphAlgorithms.
using CUDA, FilterGraphAlgorithms, FilterGraphs, KernelAbstractions, Test

@testset "public CUDA pupil ports across package versions" begin
    description = (
        nodes=[
            (name="pupil", label="pyramid-pupil-image-f32",
                config=(image_size=(2, 2), pupil_size=(1, 1),
                    pupil_origins=[[0, 0], [1, 0], [0, 1], [1, 1]], pupil_mask=[true])),
            (name="project", label="pwfs-pupil-reconstructor-f32",
                config=(reconstructed_count=1, selected_pixel_count=1,
                    initial_reconstructor=Float32[1, 0, 0, 0],
                    reconstructed_schema="org.example.ao.pupil-reconstruction/1")),
        ],
        links=["pupil:reconstruction-pixels" => "project:reconstruction-pixels"],
        inputs=["pupil:image"],
        outputs=["pupil:reconstruction-pixels", "pupil:mean-pupil-intensity", "project:reconstructed"],
    )
    graph = prepare_graph(description; algorithms=(PyramidPupilImageF32, PyramidPupilReconstructorF32))
    gpu = prepare_captured_graph(graph, CUDA.device())
    outputs = (var"reconstruction-pixels"=zeros(Float32, 4, 1),
               var"mean-pupil-intensity"=zeros(Float32, 1), reconstructed=zeros(Float32, 1))
    for (image_value, pixel_value) in ((4f0, 0f0), (8f0, 2f0))
        status = FilterGraphs.process!(outputs, gpu, (image=fill(image_value, 2, 2),))
        @test all(values(status))
        @test all(==(pixel_value), outputs.var"reconstruction-pixels")
        @test only(outputs.var"mean-pupil-intensity") == image_value
        @test only(outputs.reconstructed) == pixel_value
    end
end
