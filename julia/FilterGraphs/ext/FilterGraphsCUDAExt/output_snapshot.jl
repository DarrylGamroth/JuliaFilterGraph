struct CUDAOutputSnapshotTransfer{D}
    staging::D
    stream::CUDA.CuStream
    staged::CUDA.CuEvent
    complete::CUDA.CuEvent
end

function FilterGraphs._prepare_output_snapshot_transfer(::CUDACapturedContext, source::CUDA.CuArray)
    return CUDAOutputSnapshotTransfer(
        similar(source),
        CUDA.CuStream(flags=CUDA.STREAM_NON_BLOCKING),
        CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING),
        CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING),
    )
end

@inline FilterGraphs._with_output_snapshot_device(f::F, context::CUDACapturedContext) where {F} =
    CUDA.context!(f, context.runtime_context)

function FilterGraphs._pin_output_snapshot_destination!(::CUDACapturedContext, destination)
    iszero(sizeof(destination)) && return nothing
    GC.@preserve destination CUDA.CUDACore.cuMemHostRegister_v2(pointer(destination), sizeof(destination), 0)
    return nothing
end

function FilterGraphs._unpin_output_snapshot_destination!(::CUDACapturedContext, destination)
    iszero(sizeof(destination)) && return nothing
    GC.@preserve destination CUDA.CUDACore.cuMemHostUnregister(pointer(destination))
    return nothing
end

function FilterGraphs._enqueue_output_snapshot!(
        context::CUDACapturedContext, transfer::CUDAOutputSnapshotTransfer, destination, source,
)
    staging = transfer.staging
    bytes = sizeof(destination)
    GC.@preserve staging destination source begin
        if !iszero(bytes)
            CUDA.CUDACore.cuMemcpyDtoDAsync_v2(pointer(staging), pointer(source), bytes, context.stream)
        end
        CUDA.CUDACore.cuEventRecord(transfer.staged, context.stream)
        CUDA.CUDACore.cuStreamWaitEvent(transfer.stream, transfer.staged, 0)
        if !iszero(bytes)
            CUDA.CUDACore.cuMemcpyDtoHAsync_v2(pointer(destination), pointer(staging), bytes, transfer.stream)
        end
        CUDA.CUDACore.cuEventRecord(transfer.complete, transfer.stream)
    end
    return nothing
end

FilterGraphs._output_snapshot_complete(transfer::CUDAOutputSnapshotTransfer) =
    CUDA.isdone(transfer.complete)

function FilterGraphs._drain_output_snapshot!(context::CUDACapturedContext, transfer::CUDAOutputSnapshotTransfer)
    # A failure may have queued work before inserting the cross-stream event.
    _synchronize_captured_graph!(context)
    CUDA.synchronize(transfer.stream; blocking=true)
    return nothing
end
