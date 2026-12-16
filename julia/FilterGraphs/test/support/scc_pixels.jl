function scc_pixel_graph_text(; full=false)
    mask = full ? trues(10) : Bool[true, false, true, true, false, true, true, false, true, true]
    selected = count(mask)
    return """
    filter.graph = {
        nodes = [
            {
                type = ndarray
                name = select
                label = pixel-selection-f32
                config = {
                    image_size = [2 5]
                    mask = [$(join(mask, ' '))]
                    input_schema = pipewireao/calibrated-pixels-f32/1
                    output_schema = pipewireao/calibrated-pixels-f32/1
                }
            }
            {
                type = ndarray
                name = finite
                label = pixel-validity-f32
                config = {
                    extent = $selected
                    input_schema = pipewireao/calibrated-pixels-f32/1
                }
            }
            {
                type = ndarray
                name = chop
                label = chopped-image-difference-f32
                config = {
                    pixel_count = $selected
                    trigger_high_is_fringed = true
                    require_acquisition_identity = true
                }
            }
        ]
        links = [
            { output = "select:selected-pixels" input = "finite:input" }
            { output = "select:selected-pixels" input = "chop:image" }
            { output = "finite:validity" input = "chop:input-validity" }
        ]
        inputs = ["select:image"]
        outputs = [
            "select:selected-pixels"
            "finite:validity"
            "chop:difference"
            "chop:output-validity"
            "chop:pair-status"
        ]
    }
    """
end

function scc_pixel_sample(sequence, kind; acquisition_sequence=sequence, generation=1)
    return SampleMetadata(sequence; terminal=true, chopped_image_kind=kind,
        acquisition_identity=SampleAcquisitionIdentity(ntuple(UInt8, 16), generation, acquisition_sequence),
        exposure_duration_nanoseconds=10)
end

scc_pixel_buffers(graph) = map(
    format -> zeros(format.element_type, format.shape), graph.output_formats,
)
