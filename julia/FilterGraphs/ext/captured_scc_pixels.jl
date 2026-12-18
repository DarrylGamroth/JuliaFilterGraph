function _fuse_captured_scc_pixels(nodes, routes, indices=eachindex(nodes);
        public_routes=(), extension=Base.get_extension(FGA, algorithm_extension))
    extension !== nothing && isdefined(extension, :_fuse_scc_pixel_preparation) || return nodes

    if !isempty(public_routes) && isdefined(extension, :_window_centroids)
        for i in 1:(length(nodes)-1)
            calibration, spots = nodes[i], nodes[i+1]
            calibration isa FG.CapturedNode{FGA.PixelCalibrationU16F32} &&
                spots isa FG.CapturedNode{FGA.ShackHartmannImageF32} || continue
            plane = FG.NodeOutput{indices[i],1}()
            routes[i+1] === (plane,) && !(plane in public_routes) || continue
            any(j -> plane in routes[j], (i+2):length(nodes)) && continue
            calibration.adapter isa extension.PixelCalibration &&
                spots.adapter isa extension.ShackHartmannImage || continue
            fused = extension._window_centroids(calibration.adapter, spots.adapter)
            fused === nothing && continue
            skipped = extension.FusedSccPixelPreparation()
            nodes = Base.setindex(nodes, FG._captured_node_with_adapter(calibration, skipped), i)
            nodes = Base.setindex(nodes, FG._captured_node_with_adapter(spots, fused), i+1)
        end
    end

    for i in 1:(length(nodes)-2)
        selection, validity, chop = nodes[i], nodes[i+1], nodes[i+2]
        selection isa FG.CapturedNode{FGA.PixelSelectionF32} &&
            validity isa FG.CapturedNode{FGA.PixelValidityF32} &&
            chop isa FG.CapturedNode{FGA.ChoppedImageDifferenceF32} || continue
        selection_index, validity_index = indices[i], indices[i+1]
        selected = FG.NodeOutput{selection_index,1}()
        valid = FG.NodeOutput{validity_index,1}()
        routes[i+1] === (selected,) && routes[i+2] === (selected, valid) || continue
        selection.adapter isa extension.CapturedKernel &&
            validity.adapter isa extension.CapturedKernel &&
            chop.adapter isa extension.CapturedChoppedImage || continue

        # An empty route set means the owner has not proved which ports are
        # private (including composition stages and feedback captures).
        keep(route) = isempty(public_routes) || route in public_routes ||
            any(j -> route in routes[j], (i+3):length(nodes))
        fuse = extension._fuse_scc_pixel_preparation
        args = (selection.adapter, validity.adapter, chop.adapter)
        stores = (keep(selected), keep(valid))
        fused = applicable(fuse, args..., stores...) ? fuse(args..., stores...) : fuse(args...)
        fused === nothing && continue
        skipped = extension.FusedSccPixelPreparation()
        result = Base.setindex(nodes, FG._captured_node_with_adapter(selection, skipped), i)
        result = Base.setindex(result, FG._captured_node_with_adapter(validity, skipped), i+1)
        if i+3 <= length(nodes) && !isempty(public_routes) &&
                isdefined(extension, :_fuse_chopped_residual) &&
                nodes[i+3] isa FG.CapturedNode{FGA.SccPixelResidualF32} &&
                nodes[i+3].adapter isa extension.SccPixelResidual
            residual = nodes[i+3]
            ports = ntuple(k -> FG.NodeOutput{indices[i+2],k}(), 3)
            private(port) = !(port in public_routes) &&
                !any(j -> port in routes[j], (i+4):length(nodes))
            if routes[i+3] === ports && private(ports[1]) && private(ports[2])
                combined = extension._fuse_chopped_residual(fused, residual.adapter)
                if combined !== nothing
                    fused, adapter = combined
                    result = Base.setindex(result, FG._captured_node_with_adapter(residual, adapter), i+3)
                end
            end
        end
        # Each captured stage admits only one camera metadata consumer.
        return Base.setindex(result, FG._captured_node_with_adapter(chop, fused), i+2)
    end
    return nodes
end
