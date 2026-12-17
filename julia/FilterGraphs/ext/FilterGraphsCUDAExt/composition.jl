const CapturedContext = CUDACapturedContext
const algorithm_extension = :FilterGraphAlgorithmsCUDAExt
include("../captured_composition.jl")

_prepare_shared_projection(::CUDACapturedContext, nodes) = _fuse_mirror_projection(nodes)

# CUDA.jl rejects a raw host destination during capture because its lifetime
# is unknown. The composition owns this pinned array through every replay,
# including synchronization or a failed drain. Let the driver infer the copy
# direction for allocations backed by the CUDA memory pool.
function _capture_readback!(context, host::Array{T}, device::CUDA.CuArray{T}) where {T}
    isempty(host) && return
    isbitstype(T) && size(host) == size(device) || throw(DimensionMismatch(
        "composition readback requires matching fixed-size buffers"))
    GC.@preserve host device begin
        CUDA.CUDACore.cuMemcpyAsync(reinterpret(CUDA.CuPtr{Cvoid}, pointer(host)),
            pointer(device), sizeof(host), context.stream)
    end
    return nothing
end

# Endpoint probes can span a pageable gap. Require one registered allocation
# covering the complete contiguous input, including any payload offset.
_camera_registered(::Nothing, bytes) = false
function _camera_registered(source::Ptr, bytes)
    driver = CUDA.CUDACore
    bytes > 0 && driver.is_pinned(source) || return false
    base = driver.attribute(UInt, source, driver.CU_POINTER_ATTRIBUTE_RANGE_START_ADDR)
    extent = driver.attribute(UInt, source, driver.CU_POINTER_ATTRIBUTE_RANGE_SIZE)
    return UInt(source) >= base && bytes <= extent && UInt(source) - base <= extent - UInt(bytes)
end

function _upload_camera!(context::CUDACapturedContext, device::CUDA.CuArray{T},
        staging::Array{T}, image::AbstractArray{T}) where {T}
    size(image) == size(device) || throw(DimensionMismatch("camera extent mismatch"))
    source = FG._camera_pointer(image)
    if _camera_registered(source, sizeof(staging))
        # A foreign loan must end even if a later graph synchronization fails.
        # The device input is private and the previous replay has completed.
        CUDA.CUDACore.cuMemcpyHtoD_v2(pointer(device), source, sizeof(staging))
    else
        copyto!(staging, image)
        _copy_to_captured!(context, device, staging)
    end
    return nothing
end

function _capture_composition_stage(context::CUDACapturedContext, status, nodes,
        camera, inputs, host_inputs, outputs, host_outputs)
    extension = Base.get_extension(FGA, algorithm_extension)
    specialize = camera !== nothing && isdefined(extension, :_chopped_variant)
    function enqueue_stage!(frame_status, stage_nodes)
        specialize || _copy_camera_metadata!(context, camera)
        FG._copy_to_captured_inputs!(context, inputs, host_inputs)
        fill!(frame_status.value, Int32(0))
        FG._enqueue_captured_nodes!(stage_nodes)
        _capture_readback!(context, frame_status.host, frame_status.value)
        foreach((host, device) -> _capture_readback!(context, host, device),
            host_outputs, outputs)
    end
    record(stage) = FG._capture_warm_and_record(context, status, stage;
        enqueue_frame! = enqueue_stage!)
    specialize || return record(nodes)
    # Each stage has at most one chopped transition. All four executables
    # share buffers and state. Only two scalar arguments change at capture.
    return ntuple(4) do i
        flags = (Int32((i - 1) & 1), Int32((i - 1) >> 1))
        variants = map(nodes) do node
            adapter = extension._chopped_variant(node.adapter, camera.adapter.flags, flags)
            FG._captured_node_with_adapter(node, adapter)
        end
        record(variants)
    end
end

_stage_executable(executable::CUDACapturedExecutable, camera) = executable
function _stage_executable(variants::Tuple, camera::CapturedCameraMetadata)
    paired, fringed = camera.host_flags
    return variants[1 + paired + 2 * fringed]
end

function _replay_composition_stage!(context::CUDACapturedContext, execution)
    executable = _stage_executable(execution.executable, execution.camera_metadata)
    _launch_captured_graph!(context, executable)
    _synchronize_captured_graph!(context)
    return FG._read_captured_frame_status(executable.frame_status)
end

# Smaller windows do not benefit from the additional reduction launches.
const _PARALLEL_COG_MIN_SAMPLES = 4_096

_prepare_composition_node(args...) = FG._prepare_captured_node(args...)

function _prepare_composition_node(node::FG.PreparedNode{FGA.CenterOfGravityF32},
        outputs, routes, device_inputs, node_outputs, device, status, index, workgroups)
    inputs = FG._route_inputs(routes, device_inputs, node_outputs)
    extension = Base.get_extension(FGA, :FilterGraphAlgorithmsCUDAExt)
    ordered = length(only(inputs)) < _PARALLEL_COG_MIN_SAMPLES
    adapter = extension._prepare_center_of_gravity(device, node.prepared,
        outputs, inputs, status; ordered)
    return FG.CapturedNode{FGA.CenterOfGravityF32,typeof(adapter)}(adapter)
end

"""Capture the stages of a fresh prepared composition on CUDA.

Bind calibration before capture. Runtime properties are read at each stage's
execution boundary. The host retains arrival admission and publication, while each accepted stage runs as a native
CUDA executable. One shared DM transition consumes the retained corrections
after the admitted camera stages finish. For a chopped camera, the CUDA
extensions can prepare four executables for the paired and fringed bits.
This trades three extra captures at preparation for one fewer host transfer
per replay. They share the same camera history and output buffers.

Set `device_io=true` for PipeWire device loans. This capture omits camera and
command host transfers and cannot be used with host arrays.
Set `registered_inputs=true` to
upload a contiguous pinned camera directly before graph launch. The caller
must keep its storage registered and unchanged until processing returns.
Ordinary images retain the staging fallback. Set `parallel_cog=true` to enable a
parallel reduction for large CoG windows. Validity remains guarded by ordered
fallback. A change of reduction order can shift the calibrated zero and
accumulate in feedback. Qualify the reference centroid, response matrix and
command history for the chosen reduction before enabling it.
"""
function FG.prepare_captured_graph(composition::FG.PreparedComposition, device::CUDA.CuDevice;
        parallel_cog::Bool=false, registered_inputs::Bool=false, device_io::Bool=false)
    prepare_node = parallel_cog ? _prepare_composition_node : FG._prepare_captured_node
    extension = Base.get_extension(FGA, :FilterGraphAlgorithmsCUDAExt)
    return _prepare_captured_composition(composition, device, extension, prepare_node;
        registered_inputs, device_io)
end

FG._supports_device_frame(stage::CapturedCompositionStage) = stage.device_io
FG._with_device_loan(f, stage::CapturedCompositionStage) =
    FG._with_device_loan(f, stage.context)

function _upload_camera!(context::CUDACapturedContext, device::CUDA.CuArray,
        staging, image::FG._DeviceInput)
    _loan_copy!(context, device, image.stream, pointer(device),
        _device_pointer(image.address), sizeof(device))
end

function FG._publish_device_stage!(stage::CapturedCompositionStage, frame, present)
    isempty(stage.outputs.device) && return nothing
    FG._with_captured_context(stage.context) do
        _loan_outputs!(stage.context, stage, frame, stage.outputs.device, present)
    end
    return nothing
end
