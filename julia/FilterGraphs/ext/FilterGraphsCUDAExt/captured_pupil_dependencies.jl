function _cuda_ordered_pupil_region(nodes, routes, status, mirror_region)
    ext = Base.get_extension(FG.FilterGraphAlgorithms, :FilterGraphAlgorithmsCUDAExt)
    ext === nothing && return nothing
    isdefined(ext, :_enqueue_previous_pupil_pixels!) || return nothing
    last_node = mirror_region === nothing ? length(nodes) : first(mirror_region.early) - 1
    for i in 1:last_node-1
        nodes[i] isa FG.CapturedNode{PyramidPupilImageF32} || continue
        pupil = nodes[i].adapter
        pupil isa ext.PyramidPupilImage && pupil.mean! isa ext._OrderedPupilMean || continue
        pupil.validate! isa ext._BoundedPupil || continue
        # The private layout qualifies the sole direct reconstructor edge and
        # rules out publication and feedback of speculative pupil pixels.
        pupil.output isa ext._PupilMajorPixels || continue
        nodes[i+1] isa FG.CapturedNode{PyramidPupilReconstructorF32} || continue
        routes[i+1] == (FG.NodeOutput{i,1}(),) || continue
        reconstructor = nodes[i+1].adapter
        reconstructor isa ext.PyramidPupilReconstruction || continue
        reconstructor.input === pupil.output || continue
        pupil.frame_status === reconstructor.frame_status === status || continue
        any(array -> FG._captured_mightalias(reconstructor.output, array),
            (pupil.image, pupil.mean_output)) && continue
        return (; index=i, extension=ext, status=similar(status))
    end
    return nothing
end

@kernel function _join_ordered_pupil!(status, reconstruction_status, previous_gain, candidate_gain)
    @inbounds if iszero(status[1])
        # The bound excludes pixel failure. The pupil transition commits even
        # when the next node rejects. Any prior or mean failure wins the join.
        previous_gain[1] = candidate_gain[1]
        status[1] = reconstruction_status[1]
    end
end

function _capture_ordered_pupil(graph, context, status, nodes, region, last_node, finish!)
    i, ext, reconstruction_status = region.index, region.extension, region.status
    pupil = nodes[i].adapter
    reconstruction = _branch_node(
        nodes[i+1], reconstruction_status, ext.PyramidPupilReconstruction, false,
    )
    prefix = nodes[1:i-1]
    enqueue_prefix! = something(_serial_frame_enqueue(status, prefix, ()), FG._enqueue_captured_frame!)
    backend = KernelAbstractions.get_backend(status.value)
    copy! = _copy_branch_status!(backend, 1)
    join! = _join_ordered_pupil!(backend, 1)
    enqueue_mean!() = ext._enqueue_ordered_pupil_mean!(pupil)
    function enqueue_reconstruction!()
        ext._enqueue_previous_pupil_pixels!(pupil, reconstruction_status)
        FG.FilterGraphAlgorithms.enqueue!(reconstruction.adapter)
    end
    join_pupil!() = join!(status.value, reconstruction_status, pupil.previous_gain,
        pupil.candidate_gain; ndrange=1)

    # Compile the new mean specialization and join outside graph capture. The
    # caller has already warmed and reset the ordinary graph. Reset the
    # pupil gain again after this extra warm-up.
    FG._with_captured_workspace(context) do
        copy!(reconstruction_status, status.value; ndrange=1)
        enqueue_mean!()
        enqueue_reconstruction!()
        join_pupil!()
        FG.FilterGraphAlgorithms.reset!(pupil)
        FG._synchronize_captured_graph!(context)
    end
    head = _capture_segment(graph, CUDA.CuGraphNode[], context) do
        enqueue_prefix!(status, prefix)
        copy!(reconstruction_status, status.value; ndrange=1)
    end
    mean = _capture_segment(enqueue_mean!, graph, head, context)
    projected = _capture_segment(enqueue_reconstruction!, graph, head, context)
    return _capture_segment(graph, vcat(mean, projected), context) do
        join_pupil!()
        FG._enqueue_captured_nodes!(nodes[i+2:last_node])
        finish!()
    end
end

function _record_captured_ordered_pupil(context, status, nodes, feedback, region)
    try
        FG._with_captured_workspace(context) do
            FG._warm_captured!(context, status, nodes, feedback)
        end
        graph = CUDA.CuGraph()
        _capture_ordered_pupil(graph, context, status, nodes, region, length(nodes),
            () -> FG._enqueue_captured_feedback!(feedback))
        _require_cuda_graph_fixed_storage(graph)
        executable = _instantiate_cuda_graph(context, graph)
        outcome = CapturedFrameOutcome(status.value, status.host)
        return CUDACapturedExecutable(graph, executable, outcome, nothing, feedback)
    catch
        FG._drain_captured_storage!(context, (context, status, nodes, feedback, region))
        rethrow()
    end
end
