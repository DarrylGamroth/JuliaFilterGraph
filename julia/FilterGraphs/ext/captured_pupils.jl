using FilterGraphAlgorithms: PyramidPupilImageF32, PyramidPupilReconstructorF32
import FilterGraphAlgorithms

function _pupil_reconstructor_consumer(nodes, routes, source)
    consumers = findall(inputs -> source in inputs, routes)
    length(consumers) == 1 || return nothing
    consumer = only(consumers)
    node = nodes[consumer]
    if node isa FilterGraphs.CapturedNode{FilterGraphAlgorithms.DenseVectorReconstructorF32}
        extension = Base.get_extension(FilterGraphAlgorithms, algorithm_extension)
        extension !== nothing && node.adapter isa extension.PyramidPupilReconstruction ||
            return nothing
    elseif !(node isa FilterGraphs.CapturedNode{PyramidPupilReconstructorF32})
        return nothing
    end
    routes[consumer] == (source,) || return nothing
    return consumer
end

function _prepare_pupil_layouts(allocate, nodes, routes, protected_routes, outputs, roots;
        extension=Base.get_extension(FilterGraphAlgorithms, algorithm_extension))
    extension !== nothing && isdefined(extension, :_PupilMajorPixels) || return outputs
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
        storage = allocate(eltype(pixels), size(pixels, 2), size(pixels, 1))
        isnothing(roots) || push!(roots, storage)
        return (PermutedDimsArray(storage, (2, 1)), mean)
    end
end

function _prepare_pupil_fusion(nodes, routes, public_routes;
        extension=Base.get_extension(FilterGraphAlgorithms, algorithm_extension))
    isempty(public_routes) && return nodes
    all(node -> FilterGraphAlgorithms.preserves_inputs(node.adapter), nodes) || return nodes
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
