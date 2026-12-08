struct HIPOutputSnapshotTransfer{D}
    staging::D
    stream::AMDGPU.HIPStream
    staged::AMDGPU.HIP.HIPEvent
    complete::AMDGPU.HIP.HIPEvent
end

function FilterGraphs._prepare_output_snapshot_transfer(context::HIPCapturedContext, source::AMDGPU.ROCArray)
    stream = AMDGPU.HIPStream()
    return HIPOutputSnapshotTransfer(
        similar(source),
        stream,
        AMDGPU.HIP.HIPEvent(context.stream; do_record=false),
        AMDGPU.HIP.HIPEvent(stream; do_record=false),
    )
end

@inline FilterGraphs._with_output_snapshot_device(f::F, context::HIPCapturedContext) where {F} =
    AMDGPU.device!(f, context.device)

function FilterGraphs._pin_output_snapshot_destination!(::HIPCapturedContext, destination)
    iszero(sizeof(destination)) && return nothing
    GC.@preserve destination AMDGPU.HIP.hipHostRegister(
        pointer(destination), sizeof(destination), AMDGPU.HIP.hipHostRegisterDefault,
    )
    return nothing
end

function FilterGraphs._unpin_output_snapshot_destination!(::HIPCapturedContext, destination)
    iszero(sizeof(destination)) && return nothing
    GC.@preserve destination AMDGPU.HIP.hipHostUnregister(pointer(destination))
    return nothing
end

function FilterGraphs._enqueue_output_snapshot!(
        context::HIPCapturedContext, transfer::HIPOutputSnapshotTransfer, destination, source,
)
    staging = transfer.staging
    bytes = sizeof(destination)
    GC.@preserve staging destination source begin
        if !iszero(bytes)
            AMDGPU.HIP.hipMemcpyAsync(pointer(staging), pointer(source), bytes,
                AMDGPU.HIP.hipMemcpyDeviceToDevice, context.stream)
        end
        AMDGPU.HIP.record(transfer.staged)
        AMDGPU.HIP.hipStreamWaitEvent(transfer.stream, transfer.staged, 0)
        if !iszero(bytes)
            AMDGPU.HIP.hipMemcpyAsync(pointer(destination), pointer(staging), bytes,
                AMDGPU.HIP.hipMemcpyDeviceToHost, transfer.stream)
        end
        AMDGPU.HIP.record(transfer.complete)
    end
    return nothing
end

FilterGraphs._output_snapshot_complete(transfer::HIPOutputSnapshotTransfer) =
    AMDGPU.HIP.isdone(transfer.complete)

function FilterGraphs._drain_output_snapshot!(context::HIPCapturedContext, transfer::HIPOutputSnapshotTransfer)
    _synchronize_captured_graph!(context)
    AMDGPU.synchronize(transfer.stream; blocking=true)
    return nothing
end
