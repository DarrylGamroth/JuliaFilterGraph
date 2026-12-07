# Each native extension binds DeviceType and supplies its capture adapters.

capture_support(::Type{FrameDelayF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{FrameDelayF32, <:FrameDelayPlan, <:FrameDelayWorkspace},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end

capture_support(::Type{LeakyIntegratorF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{LeakyIntegratorF32, <:LeakyIntegratorPlan, <:LeakyIntegratorWorkspace},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end

capture_support(::Type{ControllerToVdmF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{ControllerToVdmF32, <:ControllerToVdmPlan},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32, workgroups = nothing)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index, workgroups)
end

capture_support(::Type{<:Union{PdmCommandF32,TipTiltCommandF32}}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{<:Union{PdmCommandF32,TipTiltCommandF32}, <:PdmCommandPlan{Float32}, <:PdmCommandWorkspace{Float32}},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end

capture_support(::Type{PdmFeedbackToVdmF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{PdmFeedbackToVdmF32, <:PdmFeedbackToVdmPlan, <:PdmFeedbackToVdmWorkspace},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32, workgroups = nothing)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index, workgroups)
end

capture_support(::Type{VdmFeedbackToControllerF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{VdmFeedbackToControllerF32, <:VdmFeedbackToControllerPlan},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32, workgroups = nothing)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index, workgroups)
end

capture_support(::Type{VdmToPdmF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{VdmToPdmF32, <:VdmToPdmPlan},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32, workgroups = nothing)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index, workgroups)
end

capture_support(::Type{PixelCalibrationU16F32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{PixelCalibrationU16F32, <:PixelCalibrationPlan},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end

capture_support(::Type{SccPixelResidualF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{SccPixelResidualF32, <:SccPixelResidualPlan},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end

capture_support(::Type{SccReconstructorF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{SccReconstructorF32, <:DenseReconstructorPlan},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32, workgroups = nothing)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index, workgroups)
end

capture_support(::Type{DenseVectorReconstructorF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{DenseVectorReconstructorF32, <:DenseReconstructorPlan},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32, workgroups = nothing)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index, workgroups)
end

capture_support(::Type{SccSpatialCarrierDemodulationF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{SccSpatialCarrierDemodulationF32, <:SccSpatialCarrierDemodulationPlan},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end

capture_support(::Type{SccWeightedRegularizedReconstructorF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{SccWeightedRegularizedReconstructorF32, <:SccWeightedRegularizedReconstructionPlan},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end

capture_support(::Type{BiOEdgeImageF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{BiOEdgeImageF32, <:BiOEdgeImagePlan{Float32}, <:BiOEdgeImageWorkspace{Float32}},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end

capture_support(::Type{CurvaturePairedImageF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{CurvaturePairedImageF32, <:CurvaturePairedImagePlan{Float32}, <:CurvaturePairedSignalWorkspace{Float32}},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end

capture_support(::Type{CurvaturePairedChannelF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{CurvaturePairedChannelF32, <:CurvaturePairedChannelPlan{Float32}, <:CurvaturePairedSignalWorkspace{Float32}},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end

capture_support(::Type{PyramidImageF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{PyramidImageF32, <:PyramidImagePlan{Float32}, <:PyramidImageWorkspace{Float32}},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end

capture_support(::Type{PyramidReconstructorF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{PyramidReconstructorF32, <:DenseReconstructorPlan, <:DenseReconstructorWorkspace},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32, workgroups = nothing)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index, workgroups)
end

capture_support(::Type{ShackHartmannImageF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{ShackHartmannImageF32, <:ShackHartmannImagePlan},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end

capture_support(::Type{ShackHartmannReconstructorF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{ShackHartmannReconstructorF32, <:DenseReconstructorPlan, <:DenseReconstructorWorkspace},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32, workgroups = nothing)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index, workgroups)
end

capture_support(::Type{ShackHartmannWeightedCentroidF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{ShackHartmannWeightedCentroidF32, <:ShackHartmannWeightedCentroidPlan},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end

capture_support(::Type{ZernikePupilSignalF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{ZernikePupilSignalF32, <:ZernikePupilSignalPlan{Float32}, <:ZernikePupilSignalWorkspace{Float32}},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end


capture_support(::Type{PyramidPupilImageF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{PyramidPupilImageF32, <:PyramidPixelImagePlan, <:PyramidPixelWorkspace},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end

capture_support(::Type{PyramidPupilReconstructorF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{PyramidPupilReconstructorF32, <:DenseReconstructorPlan, <:DenseReconstructorWorkspace},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32, workgroups = nothing)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index, workgroups)
end

# Complete captured transitions for control and vector algorithms.

capture_support(::Type{BiquadCascadeF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{BiquadCascadeF32, <:BiquadCascadePlan{Float32}, <:BiquadCascadeWorkspace{Float32}},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end

capture_support(::Type{ClosedLoopIntegratorF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{ClosedLoopIntegratorF32, <:ClosedLoopCorrectionPlan, <:ClosedLoopCorrectionWorkspace},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index, _BlockAny())
end

capture_support(::Type{VectorLinearCombinationF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{VectorLinearCombinationF32, <:VectorLinearCombinationPlan},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end

capture_support(::Type{VectorOffsetF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{VectorOffsetF32, <:VectorOffsetPlan},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end

capture_support(::Type{VdmShapeOffsetF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(
        protocol::CompleteTransition, device::DeviceType,
        prepared::PreparedAlgorithm{VdmShapeOffsetF32, <:VdmShapeOffsetPlan},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    return _prepare_capture(protocol, device, prepared, outputs, inputs,
        frame_status, node_index)
end
