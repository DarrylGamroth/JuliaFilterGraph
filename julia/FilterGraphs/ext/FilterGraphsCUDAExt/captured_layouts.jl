# Only this qualified internal layout may bypass dense CUDA storage admission.
FilterGraphs._captured_storage(
    array::PermutedDimsArray{Float32,2,(2,1),(2,1),<:CUDA.CuArray},
) = parent(array)

function FilterGraphs._prepare_captured_layouts(
        ::CUDA.CuDevice, nodes, routes, protected_routes, outputs, roots=nothing)
    return _prepare_pupil_layouts(CUDA.zeros, nodes, routes, protected_routes, outputs, roots)
end

function FilterGraphs._prepare_captured_fusion(device::CUDA.CuDevice, nodes, routes, public_routes)
    nodes = _fuse_captured_scc_pixels(nodes, routes; public_routes)
    nodes = _prepare_pupil_fusion(nodes, routes, public_routes)
    return _fuse_mirror_projection(nodes)
end

function _fuse_mirror_projection(nodes)
    ext = Base.get_extension(FilterGraphAlgorithms, :FilterGraphAlgorithmsCUDAExt)
    isnothing(ext) && return nodes
    return map(nodes) do node
        node isa FG.CapturedNode{FilterGraphAlgorithms.VdmToPdmF32} || return node
        c = node.adapter
        c isa ext.VdmToPdm && c.project_pdm isa ext.IdentityProjection &&
            c.complete_vdm isa ext.CUBLASProjection || return node
        ext._capture_arrays_overlap(c.input, c.output) && return node
        # Only graph-owned candidate storage may take an unconditional GEMV.
        # Publication still checks status, including overflow and role validation.
        direct = ext.VdmToPdm(c.clear_scratch!, c.validate_input!, c.complete_vdm,
            ext.IdentityProjection(nothing), c.validate_output!, c.output, c.role_output,
            c.correction_roles, c.frame_status, c.active_to_full, c.vdm_to_pdm,
            c.output, c.input, c.input_failure, c.output_failure)
        FG._captured_node_with_adapter(node, direct)
    end
end
