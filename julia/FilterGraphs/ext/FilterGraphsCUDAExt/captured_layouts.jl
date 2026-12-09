using FilterGraphAlgorithms: PyramidPupilImageF32, PyramidPupilReconstructorF32
import FilterGraphAlgorithms

# Only this qualified internal layout may bypass dense CUDA storage admission.
FilterGraphs._captured_storage(
    array::PermutedDimsArray{Float32,2,(2,1),(2,1),<:CUDA.CuArray},
) = parent(array)

function _pupil_reconstructor_consumer(nodes, routes, source)
    consumers = findall(inputs -> source in inputs, routes)
    length(consumers) == 1 || return nothing
    consumer = only(consumers)
    nodes[consumer] isa FilterGraphs.CapturedNode{PyramidPupilReconstructorF32} || return nothing
    routes[consumer] == (source,) || return nothing
    return consumer
end

function FilterGraphs._prepare_captured_layouts(
        ::CUDA.CuDevice, nodes, routes, protected_routes, outputs, roots=nothing)
    all(node -> FilterGraphAlgorithms.preserves_inputs(node.adapter), nodes) ||
        return outputs
    return ntuple(length(nodes)) do index
        node = nodes[index]
        node isa FilterGraphs.CapturedNode{PyramidPupilImageF32} || return outputs[index]
        source = FilterGraphs.NodeOutput{index, 1}()
        source in protected_routes && return outputs[index]
        isnothing(_pupil_reconstructor_consumer(nodes, routes, source)) && return outputs[index]
        pixels, mean = outputs[index]
        # Preserve the logical (pupil, selected) matrix while storing pixels in
        # the reconstructor's existing pupil-major order. No matrix permutation
        # or change to floating-point accumulation is needed.
        storage = CUDA.zeros(eltype(pixels), size(pixels, 2), size(pixels, 1))
        isnothing(roots) || push!(roots, storage)
        return (PermutedDimsArray(storage, (2, 1)), mean)
    end
end

function FilterGraphs._prepare_captured_fusion(device::CUDA.CuDevice, nodes, routes, public_routes)
    nodes = FilterGraphs._prepare_captured_fusion(device, nodes, routes)
    isempty(public_routes) && return nodes
    all(node -> FilterGraphAlgorithms.preserves_inputs(node.adapter), nodes) || return nodes
    extension = Base.get_extension(FilterGraphAlgorithms, :FilterGraphAlgorithmsCUDAExt)
    extension === nothing && return nodes
    # FilterGraphs also supports releases with only the staged pupil layout.
    isdefined(extension, :_prepare_ordered_pupil_output) || return nodes
    for (index, node) in enumerate(nodes)
        node isa FilterGraphs.CapturedNode{PyramidPupilImageF32} || continue
        source = FilterGraphs.NodeOutput{index, 1}()
        source in public_routes || continue
        consumer = _pupil_reconstructor_consumer(nodes, routes, source)
        isnothing(consumer) && continue
        reconstruction = nodes[consumer]
        pair = extension._prepare_ordered_pupil_output(node.adapter, reconstruction.adapter)
        isnothing(pair) && continue
        producer_adapter, consumer_adapter = pair
        nodes = Base.setindex(nodes,
            FilterGraphs._captured_node_with_adapter(node, producer_adapter), index)
        nodes = Base.setindex(nodes,
            FilterGraphs._captured_node_with_adapter(reconstruction, consumer_adapter), consumer)
    end
    return nodes
end
