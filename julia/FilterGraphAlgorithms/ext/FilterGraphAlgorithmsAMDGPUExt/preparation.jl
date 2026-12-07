capture_support(::Type{PdmSystemFlatF32}, ::AMDGPU.HIPDevice) = SupportsCapture()
function prepare_capture(protocol::CompleteTransition, device::AMDGPU.HIPDevice,
        prepared::PreparedAlgorithm{PdmSystemFlatF32, <:PdmSystemFlatPlan},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end

capture_support(::Type{PdmEngineeringOffsetF32}, ::AMDGPU.HIPDevice) = SupportsCapture()
function prepare_capture(protocol::CompleteTransition, device::AMDGPU.HIPDevice,
        prepared::PreparedAlgorithm{PdmEngineeringOffsetF32, <:PdmEngineeringOffsetPlan},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end

capture_support(::Type{ClosedLoopCorrectionF32}, ::AMDGPU.HIPDevice) = SupportsCapture()
function prepare_capture(protocol::CompleteTransition, device::AMDGPU.HIPDevice,
        prepared::PreparedAlgorithm{ClosedLoopCorrectionF32, <:ClosedLoopCorrectionPlan, <:ClosedLoopCorrectionWorkspace},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index, _BlockAny())
end
