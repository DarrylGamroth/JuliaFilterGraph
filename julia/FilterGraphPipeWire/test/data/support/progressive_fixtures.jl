# Generated snapshot from julia/FilterGraphAlgorithms/test/gpu/progressive_fixtures.jl.
# Regenerate with julia test/update_snapshots.jl julia/FilterGraphAlgorithms/test/gpu/progressive_fixtures.jl.
const ROW = (; image_size=(4, 4), row_block_rows=1)
const READOUT = (; detector_size=(4, 4), region_lines=4, block_lines=1, region_samples=2,
    detector_origins=[[0, 0], [3, 3]], detector_line_steps=[[1, 0], [-1, 0]],
    detector_sample_steps=[[0, 1], [0, -1]])
const PYRAMID = (; pupil_size=(2, 2), pupil_origins=[[2, 2], [0, 0], [2, 0], [0, 2]],
    pupil_mask=Bool[true, false, true, true])
const SHACK_HARTMANN = (; subaperture_size=(2, 2), subaperture_count=4,
    initial_subaperture_origins=[[1, 1], [0, 2], [2, 0], [0, 0]],
    coordinate_scale=1f0, pixel_threshold=3f0, flux_threshold=1f0,
    reference_slopes=Float32[0.1, 0.2, 0.3, -0.3, 0.4, 0.5, -0.1, 0.7],
    active=Bool[true, false, true, true])
const PACKET = (; measurements_schema="test.filtered-measurements/1",
    column_indices_schema="test.reconstructor-columns/1",
    measurement_count_schema="test.measurement-count/1")
const RECONSTRUCTED = (; reconstructed_count=2, reconstructed_schema=CONTROLLER_RESIDUAL_ERROR_V1)

function detector_blocks(image, layout)
    if layout === :row
        return [image[row:row, :] for row in axes(image, 1)]
    end
    readout = FGA._prepare_detector_readout(
        READOUT.detector_size..., READOUT.region_lines, READOUT.block_lines, READOUT.region_samples,
        READOUT.detector_origins, READOUT.detector_line_steps, READOUT.detector_sample_steps,
    )
    indices = FGA._readout_detector_indices(readout)
    return [reshape(image[group], FGA.detector_readout_block_shape(readout)) for group in indices]
end

function outputs_for(prepared::FGA.PreparedAlgorithm{D}) where {D}
    return Tuple(fill(format.element_type(91), format.shape)
        for (port, format) in zip(FGA.algorithm_ports(D), algorithm_formats(prepared))
        if port.direction isa FGA.OutputPort)
end

metadata(key, sample) = NamedTuple{(key,)}((sample,))
