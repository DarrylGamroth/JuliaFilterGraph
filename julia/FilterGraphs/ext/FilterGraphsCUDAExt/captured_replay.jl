function FilterGraphs._prepare_captured_replay(context::CUDACapturedContext, graph)
    captured = graph.executable
    isnothing(graph.camera_metadata) && all(isnothing, values(graph.default_input_metadata)) &&
        all(isempty, values(graph.required_sample_metadata)) ||
        throw(ArgumentError("captured replay composition requires fixed metadata-free inputs"))
    captured.feedback isa Tuple && isempty(captured.feedback) ||
        throw(ArgumentError("captured replay composition requires external feedback"))
    all(values(graph.availability)) ||
        throw(ArgumentError("captured replay composition requires unconditional outputs"))
    _require_deferred_captured_adapters(graph.nodes)
    FilterGraphs._with_captured_context(context) do
        _require_captured_child_recording(captured.graph)
    end
    return FilterGraphs._CapturedReplay(graph, captured, graph.device_inputs, graph.device_outputs)
end

function _require_deferred_captured_adapters(nodes)
    ext = Base.get_extension(FilterGraphs.FilterGraphAlgorithms, :FilterGraphAlgorithmsCUDAExt)
    isnothing(ext) && throw(ArgumentError("captured replay requires CUDA Algorithms"))
    # On these adapters preflight has no frame-dependent work and completion
    # only decodes the shared status. Device kernels own state transitions.
    supported = Union{
        ext.FusedSccPixelPreparation, ext.ShackHartmannImage, ext.ShackHartmannReconstruction,
        ext.PixelCalibration, ext.PyramidPupilImage, ext.PyramidPupilReconstruction,
        ext.ClosedLoopCorrection, ext.ControllerToVdm, ext.VdmShapeOffset, ext.VdmToPdm,
        ext.PdmOffset, ext.PdmCommand, ext.PdmFeedbackToVdm, ext.VdmFeedbackToController,
        ext.VectorCombination, ext.BiquadCascade, ext.DenseVectorReconstruction,
    }
    for node in nodes
        node.adapter isa supported ||
            throw(ArgumentError("adapter $(typeof(node.adapter)) is unqualified for deferred completion"))
    end
    return nothing
end

function _require_captured_child_recording(graph)
    driver = CUDA.CUDACore
    count = Ref{Csize_t}(0)
    driver.cuGraphGetNodes(graph, C_NULL, count)
    nodes = Vector{driver.CUgraphNode}(undef, count[])
    driver.cuGraphGetNodes(graph, nodes, count)
    isempty(nodes) && throw(ArgumentError("captured replay requires a nonempty child graph"))
    kind = Ref{driver.CUgraphNodeType}()
    for node in nodes
        driver.cuGraphNodeGetType(node, kind)
        kind[] in (driver.CU_GRAPH_NODE_TYPE_KERNEL, driver.CU_GRAPH_NODE_TYPE_MEMSET) ||
            throw(ArgumentError("captured replay child contains unsupported node kind $(kind[])"))
    end
    return nothing
end

function FilterGraphs._captured_replay_bindings(context::CUDACapturedContext, replay)
    return (; replay.inputs, replay.outputs, status=replay.executable.frame_status.value,
        child=replay.executable.graph, context.stream)
end

function FilterGraphs._check_captured_replay_stream(context::CUDACapturedContext, stream::CUDA.CuStream)
    CUDA.context() == context.runtime_context &&
        (isnothing(stream.ctx) || stream.ctx == context.runtime_context) ||
        throw(ArgumentError("captured replay requires a stream in the child's CUDA context"))
    return nothing
end

struct CUDACapturedReplayStream
    context::CUDA.CuContext
    stream::CUDA.CuStream
end

function FilterGraphs._synchronize_captured_graph!(recovery::CUDACapturedReplayStream)
    return CUDA.context!(recovery.context) do
        CUDA.synchronize(recovery.stream; blocking=true)
    end
end

function FilterGraphs._drain_captured_replay_stream!(context::CUDACapturedContext, stream, replay, roots)
    recovery = CUDACapturedReplayStream(context.runtime_context, stream)
    FilterGraphs._drain_captured_storage!(recovery, replay.executable, (; replay, roots, recovery))
    return nothing
end
