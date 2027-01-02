function _cuda_ordered_pupil_region(nodes, routes, status, mirror_region)
    ext = Base.get_extension(FG.FilterGraphAlgorithms, :FilterGraphAlgorithmsCUDAExt)
    ext === nothing && return nothing
    isdefined(ext, :_enqueue_ordered_pupil_mean_with_gain!) || return nothing
    last_node = mirror_region === nothing ? length(nodes) : first(mirror_region.early) - 1
    for i in 1:last_node-1
        nodes[i] isa FG.CapturedNode{PyramidPupilImageF32} || continue
        pupil = nodes[i].adapter
        pupil isa ext.PyramidPupilImage || continue
        (pupil.mean! isa ext._OrderedPupilMean ||
            (isdefined(ext, :_ParallelPupilMean) && pupil.mean! isa ext._ParallelPupilMean)) || continue
        pupil.validate! isa ext._BoundedPupil || continue
        # The private layout qualifies the sole direct reconstructor edge and
        # rules out publication and feedback of speculative pupil pixels.
        pupil.output isa ext._PupilMajorPixels || continue
        nodes[i+1] isa FG.CapturedNode || continue
        routes[i+1] == (FG.NodeOutput{i,1}(),) || continue
        reconstructor = nodes[i+1].adapter
        reconstructor isa ext.PyramidPupilReconstruction || continue
        reconstructor.input === pupil.output || continue
        pupil.frame_status === reconstructor.frame_status === status || continue
        # The direct cuBLAS launch ignores frame status. Both range and input
        # certificates must already cover the prediction; the adapter must
        # have no ordering, validation, or publication kernel that reads status.
        reconstructor.validate_input! isa ext._FiniteInput || continue
        reconstructor.order! isa ext._PupilMajorOrder || continue
        reconstructor.projection isa ext.CUBLASProjection || continue
        reconstructor.validate_output! isa ext._BoundedOutput || continue
        any(array -> FG._captured_mightalias(reconstructor.output, array),
            (pupil.image, pupil.mean_output)) && continue
        return (; index=i, extension=ext)
    end
    return nothing
end

function _capture_ordered_pupil(graph, context, status, nodes, region, last_node, finish!, timeline)
    i, ext = region.index, region.extension
    pupil = nodes[i].adapter
    prefix = nodes[1:i-1]
    enqueue_prefix! = _serial_frame_enqueue(status, prefix, ())
    head = _capture_segment(graph, CUDA.CuGraphNode[], context) do
        if isnothing(timeline)
            something(enqueue_prefix!, FG._enqueue_captured_frame!)(status, prefix)
        else
            _enqueue_timed_frame!(timeline, status, prefix, enqueue_prefix!)
            _mark!(timeline, _next_marker(timeline))
        end
        ext._enqueue_previous_pupil_pixels!(pupil)
    end
    # Every old-gain read has finished. The pupil mean owns status and gain
    # while cuBLAS writes a disposable reconstruction candidate. Consumers
    # and feedback wait for both branches and observe the mean's rejection.
    mean = _capture_segment(graph, head, context) do
        ext._enqueue_ordered_pupil_mean_with_gain!(pupil)
        if !isnothing(timeline)
            # This algorithm starts before the fork and ends on the mean branch.
            start = _next_marker(timeline)
            stop = _mark!(timeline, start + 1)
            push!(timeline.spans, (first=i, last=i, start=start, stop=stop))
        end
    end
    projected = _capture_segment(graph, head, context) do
        _enqueue_segment!(timeline, (nodes[i+1],), i)
    end
    frontier = vcat(mean, projected)
    suffix = nodes[i+2:last_node]
    isempty(suffix) && finish! === nothing && return frontier
    return _capture_segment(graph, frontier, context) do
        _enqueue_segment!(timeline, suffix, i + 1)
        finish! === nothing || finish!()
    end
end

function _record_captured_ordered_pupil(context, status, nodes, feedback, region)
    try
        FG._with_captured_workspace(context) do
            FG._warm_captured!(context, status, nodes, feedback)
        end
        timeline = _algorithm_timeline(nodes)
        function record(timeline)
            graph = CUDA.CuGraph()
            finish! = isempty(feedback) ? nothing : () -> FG._enqueue_captured_feedback!(feedback)
            _capture_ordered_pupil(graph, context, status, nodes, region, length(nodes), finish!, timeline)
            return _require_cuda_graph_fixed_storage(graph)
        end
        graph, executable = _record_replays(record, context, timeline)
        outcome = CapturedFrameOutcome(status.value, status.host)
        return _prepare_cuda_executable(context, graph, executable, outcome, feedback, timeline)
    catch
        FG._drain_captured_storage!(context, (context, status, nodes, feedback, region))
        rethrow()
    end
end
