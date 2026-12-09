# Only this qualified internal layout may bypass dense CUDA storage admission.
FilterGraphs._captured_storage(
    array::PermutedDimsArray{Float32,2,(2,1),(2,1),<:CUDA.CuArray},
) = parent(array)

function FilterGraphs._prepare_captured_layouts(
        ::CUDA.CuDevice, nodes, routes, protected_routes, outputs, roots=nothing)
    return _prepare_pupil_layouts(CUDA.zeros, nodes, routes, protected_routes, outputs, roots)
end

function FilterGraphs._prepare_captured_fusion(device::CUDA.CuDevice, nodes, routes, public_routes)
    nodes = FilterGraphs._prepare_captured_fusion(device, nodes, routes)
    return _prepare_pupil_fusion(nodes, routes, public_routes)
end
