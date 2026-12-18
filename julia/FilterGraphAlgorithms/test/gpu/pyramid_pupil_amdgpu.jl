module AMDPyramidPupilCaptureTests

using AMDGPU, FilterGraphAlgorithms, FilterGraphs, Test
import FilterGraphs: output_metadata, process!, process_device!, reset!

const FGA = FilterGraphAlgorithms
const AMDEXT = Base.get_extension(FGA, :FilterGraphAlgorithmsAMDGPUExt)
const HIP = AMDGPU.HIP

function kernel_nodes(graph)
    count = Ref{Csize_t}(0)
    HIP.hipGraphGetNodes(graph.executable.graph, C_NULL, count)
    nodes = Vector{HIP.hipGraphNode_t}(undef, count[])
    HIP.hipGraphGetNodes(graph.executable.graph, nodes, count)
    kind = Ref{HIP.hipGraphNodeType}()
    for node in nodes
        HIP.hipGraphNodeGetType(node, kind)
        @test kind[] == HIP.hipGraphNodeTypeKernel
    end
    return length(nodes)
end

function pupil_graph(columns; public_pixels=true, coefficient=nothing)
    mask = [isodd(i) for i in 1:columns]
    selected = count(mask)
    coefficients = Float32.(1:4selected) ./ 128f0
    if coefficient !== nothing
        fill!(coefficients, 0f0)
        coefficients[1] = coefficient
    end
    outputs = (reconstructed="reconstruct:output", mean="measure:mean-pupil-intensity")
    if public_pixels
        outputs = (; outputs..., pixels="measure:reconstruction-pixels")
    end
    return prepare_graph((;
        nodes=(
            (name=:measure, label="pyramid-pupil-image-f32", config=(
                image_size=(2, 2columns), pupil_size=(1, columns),
                pupil_origins=[[0, 0], [1, 0], [0, columns], [1, columns]],
                pupil_mask=mask)),
            (name=:reconstruct, label="dense-vector-reconstructor-f32", config=(
                output_count=1, input_count=4 * selected,
                input_schema=PYRAMID_RECONSTRUCTION_PIXELS_V1,
                reconstructor_schema=PWFS_RECONSTRUCTOR_V1,
                initial_reconstructor=coefficients,
                output_schema="org.example.ao.pupil-reconstruction/1")),
        ),
        links=((output="measure:reconstruction-pixels", input="reconstruct:ordered-input"),),
        inputs=(image="measure:image",), outputs,
    ); algorithms=(PyramidPupilImageF32, DenseVectorReconstructorF32))
end

host_outputs(graph) = map(format -> zeros(Float32, format.shape), graph.output_formats)

@testset "HIP pupil layout, cutoff and previous gain" begin
    for (columns, public_pixels) in ((3, true), (3, false), (64, true), (65, true))
        cpu = pupil_graph(columns; public_pixels)
        gpu = prepare_captured_graph(cpu, AMDGPU.device())
        pupil, reconstruction = map(node -> node.adapter, gpu.nodes)
        fused = columns <= 64
        @test (pupil.mean! isa AMDEXT._FusedPupilMean) == fused
        @test kernel_nodes(gpu) == (fused ? 3 : 8)
        @test (reconstruction.order! isa AMDEXT._PupilMajorOrder) == fused
        @test reconstruction.input === pupil.output
        if public_pixels
            @test pupil.output isa AMDGPU.ROCArray{Float32,2}
            @test gpu.device_outputs.pixels === pupil.output
            if fused
                @test pupil.mean!.ordered_pixels === reconstruction.ordered_input
                @test pointer(reconstruction.ordered_input) != pointer(pupil.output)
            end
        else
            @test pupil.output isa AMDEXT._PupilMajorPixels
            @test pointer(reconstruction.ordered_input) == pointer(parent(pupil.output))
        end
        expected, actual = host_outputs(cpu), host_outputs(gpu)
        initial = reshape(Float32.(1:(4columns)), 2, 2columns)
        image = copy(initial)
        for sequence in 1:3
            image .= initial .+ Float32(sequence)
            metadata = (; image=SampleMetadata(sequence))
            @test process!(actual, gpu, (; image), metadata) ===
                  process!(expected, cpu, (; image), metadata)
            for (result, reference) in zip(values(actual), values(expected))
                @test result ≈ reference rtol=8eps(Float32)
            end
            @test output_metadata(gpu) == output_metadata(cpu)
            if fused && public_pixels
                @test Array(reconstruction.ordered_input) == vec(permutedims(actual.pixels))
            end
        end
        # A mask-excluded pupil sample still participates in the mean.
        retained = only(Array(pupil.previous_gain))
        image[1, 2] = NaN32
        @test process!(actual, gpu, (; image)) === PyramidPixelImageNonFiniteInput
        @test only(Array(pupil.previous_gain)) == retained
        reset!(gpu)
        @test all(values(process!(actual, gpu, (; image=initial))))
        @test all(iszero, actual.reconstructed)
    end
end

@testset "HIP fused pupil overflow and downstream rejection" begin
    for (coefficient, levels, failure, recovery) in (
        (0.25f0, (floatmin(Float32), 8f0, 2f0), PyramidPixelImageNonFiniteOutput,
            2f0 / floatmin(Float32)),
        (3f38, (1f0, 2f0, 0.5f0), DenseReconstructionNonFiniteOutput, 0.25f0),
    )
        cpu = pupil_graph(3; coefficient)
        gpu = prepare_captured_graph(cpu, AMDGPU.device())
        expected, actual = host_outputs(cpu), host_outputs(gpu)
        image = fill(levels[1], 2, 6)
        metadata = (; image=SampleMetadata(1))
        @test all(values(process!(expected, cpu, (; image), metadata)))
        @test all(values(process!(actual, gpu, (; image), metadata)))
        published = map(copy, actual)
        saved_metadata = output_metadata(gpu)
        fill!(image, levels[2])
        @test process!(expected, cpu, (; image), (; image=SampleMetadata(2))) === failure
        @test process!(actual, gpu, (; image), (; image=SampleMetadata(2))) === failure
        @test actual == published
        @test output_metadata(gpu) == saved_metadata
        gain = failure === PyramidPixelImageNonFiniteOutput ? inv(levels[1]) : inv(levels[2])
        @test only(Array(gpu.nodes[1].adapter.previous_gain)) == gain
        fill!(image, levels[3])
        @test all(values(process!(expected, cpu, (; image), (; image=SampleMetadata(3)))))
        @test all(values(process!(actual, gpu, (; image), (; image=SampleMetadata(3)))))
        @test actual == expected
        @test all(==(recovery), actual.pixels)

        # Borrowed device output is also withheld after speculative writes.
        reset!(gpu)
        fill!(image, levels[1])
        @test all(values(process!(actual, gpu, (; image), metadata)))
        fill!(image, levels[2])
        called = Ref(false)
        @test process_device!(gpu, (; image=AMDGPU.ROCArray(image)),
                (; image=SampleMetadata(2))) do _
            called[] = true
        end === failure
        @test !called[]
        @test output_metadata(gpu) == saved_metadata
        @test only(Array(gpu.nodes[1].adapter.previous_gain)) == gain
    end
end

end
