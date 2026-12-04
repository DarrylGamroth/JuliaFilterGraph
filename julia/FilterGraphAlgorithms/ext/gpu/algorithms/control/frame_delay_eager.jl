import FilterGraphAlgorithms: _commit_frame_delay!, _finish_frame_delay!, _frame_delay_metadata_history,
    _NO_SAMPLE_METADATA, _process_frame_delay!, _reset_frame_delay!, prepare_algorithm

struct DeviceFrameDelay{S,V,R}
    device::DeviceType
    status::S
    host_status::Vector{Int32}
    validate!::V
    initialize!::R
end

@kernel function _initialize_frame_delay_history!(history, initial_state)
    index = @index(Global, Linear)
    @inbounds history[index] = initial_state[mod1(index, length(initial_state))]
end

function prepare_algorithm(prepared::PreparedAlgorithm{FrameDelayF32,<:FrameDelayPlan},
        device::DeviceType)
    return _with_eager_device(device) do
        _require_capture_workgroup(device, VALIDATION_WORKGROUP_SIZE;
            shared_memory=VALIDATION_WORKGROUP_SIZE * sizeof(Int32))
        initial = _capture_array(device, prepared.workspace.initial_state)
        extent = length(initial)
        history = similar(initial, extent, prepared.plan.delay_frames)
        status = _capture_zeros(device, Int32, 1)
        backend = KernelAbstractions.get_backend(initial)
        execution = DeviceFrameDelay(device, status, zeros(Int32, 1),
            _validate_projection_values!(backend, VALIDATION_WORKGROUP_SIZE),
            _initialize_frame_delay_history!(backend, PROJECTION_WORKGROUP_SIZE))
        workspace = FrameDelayWorkspace(initial, history, similar(initial), 1,
            _frame_delay_metadata_history(prepared.plan), _NO_SAMPLE_METADATA, execution)
        reset!(workspace)
        return PreparedAlgorithm(FrameDelayF32, prepared.plan, workspace, prepared.formats)
    end
end

function _process_frame_delay!(backend::DeviceFrameDelay, output, workspace, plan, input)
    _require_current_device(backend.device)
    _require_array_device("frame-delay output", output, backend.device)
    _require_array_device("frame-delay input", input, backend.device)
    (output !== input || !iszero(plan.delay_frames)) &&
        _capture_arrays_overlap(output, input) && throw(
        ArgumentError("frame-delay buffers must be disjoint or identical at zero delay"),
    )
    fill!(backend.status, Int32(0))
    backend.validate!(backend.status, input, Int32(1); ndrange=VALIDATION_WORKGROUP_SIZE)
    copyto!(backend.host_status, backend.status)
    iszero(only(backend.host_status)) || return FrameDelayNonFiniteInput

    if iszero(plan.delay_frames)
        output === input || copyto!(output, input)
    else
        extent = length(input)
        copyto!(output, 1, workspace.history, (workspace.head - 1) * extent + 1, extent)
        copyto!(workspace.candidate_input, input)
    end
    return nothing
end

function _commit_frame_delay!(backend::DeviceFrameDelay, workspace, head)
    _require_current_device(backend.device)
    extent = length(workspace.candidate_input)
    copyto!(workspace.history, (head - 1) * extent + 1, workspace.candidate_input, 1, extent)
    return nothing
end

function _finish_frame_delay!(backend::DeviceFrameDelay)
    _require_current_device(backend.device)
    KernelAbstractions.synchronize(KernelAbstractions.get_backend(backend.status))
    return nothing
end

function _reset_frame_delay!(backend::DeviceFrameDelay, workspace)
    _with_eager_device(backend.device) do
        if !isempty(workspace.history)
            backend.initialize!(workspace.history, workspace.initial_state;
                ndrange=length(workspace.history))
        end
        copyto!(workspace.candidate_input, workspace.initial_state)
        _finish_frame_delay!(backend)
    end
    return nothing
end
