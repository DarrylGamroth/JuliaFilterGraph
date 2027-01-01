# Cold qualification. Unknown adapters must opt in explicitly: a hidden
# in-place update would advance accepted history even on an expired frame.
function FG._paired_nodes(::CUDACapturedContext, graph, nodes, bindings,
        inputs, outputs, public_outputs)
    ext = Base.get_extension(FilterGraphAlgorithms, :FilterGraphAlgorithmsCUDAExt)
    (ext !== nothing && isdefined(ext, :_paired_adapters)) ||
        throw(FG.GraphConfigurationError("paired CUDA state requires matching Algorithms"))
    stateless = Union{ext.PixelCalibration,ext.PyramidPupilReconstruction,
        ext.DenseVectorReconstruction,ext.ControllerToVdm,
        ext.VdmShapeOffset,ext.VdmToPdm,ext.PdmOffset,ext.PdmFeedbackToVdm,
        ext.VdmFeedbackToController}
    stateful = Union{ext.PyramidPupilImage,ext.BiquadCascade,ext.PdmCommand}
    length(bindings) <= 1 ||
        throw(FG.GraphConfigurationError("paired CUDA capture supports one feedback edge"))
    feedback = isempty(bindings) ? nothing : only(bindings)
    if feedback !== nothing
        # Use the feedback source and destination as the two alternating
        # buffers. Only the integrator may read the previous feedback, and
        # the new value must be a private final vector result.
        source, destination = feedback.source, feedback.destination
        writer = last(nodes).adapter
        consumers = [i for (i, routes) in enumerate(graph.input_routes)
            for input in FG._route_inputs(routes, inputs, outputs) if input === destination]
        length(consumers) == 1 &&
            nodes[only(consumers)].adapter isa ext.ClosedLoopCorrection &&
            nodes[only(consumers)].adapter.vectors.constraint_feedback === destination &&
            writer isa ext.VectorCombination && writer.output === source &&
            !any(a -> FG._captured_mightalias(a, source), values(public_outputs)) &&
            !any(a -> FG._captured_mightalias(a, source), values(inputs)) &&
            count(a -> FG._captured_mightalias(a, source), Iterators.flatten(outputs)) == 1 ||
            throw(FG.GraphConfigurationError("paired feedback needs an exclusive final vector and one integrator"))
    end
    pairs = map(nodes) do node
        a = node.adapter
        variants = if a isa ext.ClosedLoopCorrection
            old = a.vectors.constraint_feedback
            next = feedback !== nothing && old === feedback.destination ? feedback.source : old
            ext._paired_adapters(a, next)
        elseif a isa stateful
            ext._paired_adapters(a)
        elseif a isa ext.VectorCombination
            target = feedback !== nothing && a === last(nodes).adapter ?
                feedback.destination : a.output
            (ext._paired_vector(a, a.output), ext._paired_vector(a, target))
        elseif a isa stateless
            (a, a)
        end
        variants === nothing && throw(FG.GraphConfigurationError(
            "unqualified paired CUDA adapter $(nameof(typeof(a)))"))
        return map(adapter -> FG._captured_node_with_adapter(node, adapter), variants)
    end
    return map(first, pairs), map(last, pairs)
end

# Keep every captured address on the graph owner itself, including during
# failed-drain quarantine. The binding resets delayed feedback under the
# ordinary retained-stream drain guard. Replay needs no feedback copy.
struct PairedFeedback{N,B}
    variants::N
    bindings::B
end

FG._reset_captured_feedback!(pair::PairedFeedback) =
    FG._reset_captured_feedback!(pair.bindings)

function FG._retain_paired_state(c::CUDACapturedExecutable, variants, bindings)
    return CUDACapturedExecutable(c.graph, c.executable, c.frame_status,
        c.host_inputs, PairedFeedback(variants, bindings), c.host_selection, c.readback, c.timeline)
end
