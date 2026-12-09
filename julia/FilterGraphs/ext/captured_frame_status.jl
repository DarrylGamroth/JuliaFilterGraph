function _first_node_enqueue(ext, node::FilterGraphs.CapturedNode{PyramidPupilImageF32}, status)
    isdefined(ext, :_enqueue_pupil_image!) || return nothing
    pupil = node.adapter
    pupil isa ext.PyramidPupilImage && pupil.frame_status === status || return nothing
    applicable(ext._enqueue_pupil_image!, pupil.mean!, pupil, Val(true)) || return nothing
    return () -> ext._enqueue_pupil_image!(pupil.mean!, pupil, Val(true))
end

function _first_node_enqueue(ext, node::FilterGraphs.CapturedNode{FilterGraphAlgorithms.PixelCalibrationU16F32}, status)
    # The graph host and algorithm extensions can be upgraded independently.
    isdefined(ext, :_enqueue_pixel_calibration!) || return nothing
    calibration = node.adapter
    calibration isa ext.PixelCalibration && calibration.frame_status === status || return nothing
    return () -> ext._enqueue_pixel_calibration!(calibration, status)
end

_first_node_enqueue(ext, node, status) = nothing

function _serial_frame_enqueue(frame_status, nodes, feedback)
    isempty(feedback) && !isempty(nodes) || return nothing
    ext = Base.get_extension(FilterGraphAlgorithms, algorithm_extension)
    isnothing(ext) && return nothing
    enqueue_first! = _first_node_enqueue(ext, first(nodes), frame_status.value)
    isnothing(enqueue_first!) && return nothing

    # The first node owns initial status publication in this ordered recording.
    # Every later node still sees any rejection written by its predecessors.
    return function (_, scheduled_nodes)
        enqueue_first!()
        return FilterGraphs._enqueue_captured_nodes!(Base.tail(scheduled_nodes))
    end
end
