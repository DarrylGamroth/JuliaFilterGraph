# Only a serial prefix with one private consumer can bypass a port. Preserve
# the usual node admission, metadata, commit and rejection boundaries.
function _pixel_prefix(nodes, routes, outputs)
    length(nodes) >= 2 || return nothing
    first(routes) isa Tuple{ExternalInput} || return nothing
    first_port = NodeOutput{1,1}()
    private(route, start) = !(route in outputs) &&
        !any(i -> route in routes[i], start:length(routes))
    if nodes[1] isa PreparedNode{FilterGraphAlgorithms.PixelCalibrationU16F32} &&
            nodes[2] isa PreparedNode{FilterGraphAlgorithms.ShackHartmannImageF32} &&
            routes[2] === (first_port,) && private(first_port, 3) &&
            isdefined(FilterGraphAlgorithms, :_measure_calibrated_windows!)
        return Val(:windows)
    end
    _private_centroid(nodes, routes, outputs, (1, 2)) && return Val(:centroid)
    length(nodes) >= 4 || return nothing
    valid = NodeOutput{2,1}()
    ports = (NodeOutput{3,1}(), NodeOutput{3,2}(), NodeOutput{3,3}())
    if nodes[1] isa PreparedNode{FilterGraphAlgorithms.PixelSelectionF32} &&
            nodes[2] isa PreparedNode{FilterGraphAlgorithms.PixelValidityF32} &&
            nodes[3] isa PreparedNode{FilterGraphAlgorithms.ChoppedImageDifferenceF32} &&
            nodes[4] isa PreparedNode{FilterGraphAlgorithms.SccPixelResidualF32} &&
            routes[2] === (first_port,) && routes[3] === (first_port, valid) &&
            routes[4] === ports && private(first_port, 4) && private(valid, 4) &&
            private(ports[1], 5) && private(ports[2], 5) &&
            all(nodes[4].prepared.plan.mask) && isdefined(FilterGraphAlgorithms, :_chopped_residual!)
        # Residual mask replacements must preserve count, hence full support.
        return Ref(0)
    end
    return nothing
end

# A composition branch uses global node indices. Check all routes, including
# consumers outside the branch and external taps, before bypassing a port.
function _private_centroid(nodes, routes, outputs, indices)
    a, b = indices[1], indices[2]
    port = NodeOutput{a,1}()
    return nodes[a] isa PreparedNode{FilterGraphAlgorithms.PixelSelectionF32} &&
        nodes[b] isa PreparedNode{FilterGraphAlgorithms.CenterOfGravityF32} &&
        isdefined(FilterGraphAlgorithms, :_selected_centroid!) &&
        routes[b] === (port,) && !(port in outputs) &&
        all(i -> i == b || !(port in routes[i]), eachindex(routes))
end

_skip_pixels!(args...) = nothing
_pixel_processes(::Nothing, graph, segment, inputs) = nothing

@inline function _pixel_processes(prefix, graph, segment, inputs)
    segment.nodes === graph.nodes && segment.outputs === graph.node_outputs || return nothing
    image = only(_route_inputs(first(graph.input_routes), inputs, graph.node_outputs))
    return _pixel_processes(prefix, graph.nodes, graph.node_outputs, image)
end

@inline function _pixel_processes(::Val{:centroid}, nodes::Tuple, outputs::Tuple,
        image, staged=false)
    if !staged && (isnothing(FilterGraphAlgorithms.row_major_pixels(image)) ||
            Base.mightalias(only(first(outputs)), image))
        return nothing
    end
    function measure!(offset, flux, valid, prepared, _, _metadata)
        return FilterGraphAlgorithms._selected_centroid!(
            offset, flux, valid, prepared.plan, first(nodes).prepared.plan, image,
        )
    end
    rest = map(_ -> FilterGraphAlgorithms._process_admitted!, Base.tail(Base.tail(nodes)))
    return (_skip_pixels!, measure!, rest...)
end

@inline function _pixel_processes(::Val{:windows}, nodes::Tuple, outputs::Tuple, raw)
    function measure!(slopes, flux, validity, spots, plane, metadata)
        return FilterGraphAlgorithms._measure_calibrated_windows!(slopes, flux, validity,
            spots, plane, raw, nodes[1].prepared.plan, metadata)
    end
    rest = map(_ -> FilterGraphAlgorithms._process_admitted!, Base.tail(Base.tail(nodes)))
    return (_skip_pixels!, measure!, rest...)
end

@inline function _pixel_processes(count::Base.RefValue{Int}, nodes::Tuple, outputs::Tuple, image)
    # A full mask does not imply identity after an edit to the index vector.
    # Both paths commit to the same chopped-image workspace.
    residual = nodes[4].prepared.plan
    residual.selected_indices == eachindex(residual.reference_image) || return nothing
    function chop!(_, _, pair, prepared, _, _, metadata, _)
        return FilterGraphAlgorithms._chopped_residual!(outputs[4], pair, prepared.workspace,
            prepared.plan, nodes[1].prepared.plan, nodes[4].prepared.plan, image,
            FilterGraphAlgorithms._sample_metadata(metadata), count)
    end
    function finish!(values, _, fraction, prepared, _, _, pair, _...)
        pair[1] == UInt8(FilterGraphAlgorithms.ChoppedImageComplete) ||
            return FilterGraphAlgorithms.SccPixelResidualIncompletePair
        fraction[1] = Float32(count[]) / Float32(length(values))
        count[] >= prepared.plan.minimum_valid_count ||
            return FilterGraphAlgorithms.SccPixelResidualInsufficientValidPixels
        return nothing
    end
    rest = map(_ -> FilterGraphAlgorithms._process_admitted!, nodes[5:end])
    return (_skip_pixels!, _skip_pixels!, chop!, finish!, rest...)
end
