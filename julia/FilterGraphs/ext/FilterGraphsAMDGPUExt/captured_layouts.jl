FilterGraphs._captured_storage(
    array::PermutedDimsArray{Float32,2,(2,1),(2,1),<:AMDGPU.ROCArray},
) = parent(array)

function FilterGraphs._prepare_captured_layouts(
        ::AMDGPU.HIPDevice, nodes, routes, protected_routes, outputs, roots=nothing)
    return _prepare_pupil_layouts(AMDGPU.zeros, nodes, routes, protected_routes, outputs, roots)
end

function FilterGraphs._prepare_captured_fusion(device::AMDGPU.HIPDevice, nodes, routes, public_routes)
    nodes = FilterGraphs._prepare_captured_fusion(device, nodes, routes)
    return _prepare_pupil_fusion(nodes, routes, public_routes)
end

function FilterGraphs._prepare_captured_executable(context::HIPCapturedContext, status,
        nodes, feedback, routes, inputs, outputs)
    enqueue_frame! = _serial_frame_enqueue(status, nodes, feedback)
    return FilterGraphs._capture_warm_and_record(context, status, nodes, feedback; enqueue_frame!)
end
