import FilterGraphAlgorithms: ModalLqgF32, ModalLqgPlan,
    ModalLqgNonFiniteInput, ModalLqgNonFiniteOutput, _modal_lqg_step,
    _process_modal_lqg!, _validate_modal_lqg_storage, _validate_modal_lqg_buffers, _replace_prepared_parameter,
    _plan_adopted!, commit!, discard!, modal_lqg_state, prepare_algorithm, recover!, reset!

@kernel function _stage_modal_lqg_modes!(
    candidate, staged_command, failures, status, coefficients, previous, reacquire,
    candidate_reacquire, residual, applied, valid,
)
    mode = @index(Global, Linear)
    if @inbounds iszero(status[1])
        @inbounds begin
            measured = valid[1]
            if mode == 1
                candidate_reacquire[1] = !measured
            end
            p1, p2, command, input_finite = if !measured
                _modal_lqg_step(coefficients, previous, residual, applied, mode, Val(false), Val(false))
            elseif reacquire[1]
                _modal_lqg_step(coefficients, previous, residual, applied, mode, Val(true), Val(true))
            else
                _modal_lqg_step(coefficients, previous, residual, applied, mode, Val(true), Val(false))
            end
            candidate[mode, 1] = p1
            candidate[mode, 2] = p2
            staged_command[mode] = command
            # Input failures take precedence across the entire frame, as on CPU.
            output_finite = isfinite(p1) & isfinite(p2) & isfinite(command)
            failures[mode] = !input_finite ? UInt8(2) : UInt8(!output_finite)
        end
    end
end

@kernel function _validate_modal_lqg_modes!(status, failures, input_failure, output_failure)
    lane = @index(Local, Linear)
    local_failures = @localmem Int32 (VALIDATION_WORKGROUP_SIZE,)
    @uniform active = @inbounds iszero(status[1])
    failure = Int32(0)
    mode = Int(lane)
    while active && mode <= length(failures)
        @inbounds failure = max(failure, Int32(failures[mode]))
        mode += VALIDATION_WORKGROUP_SIZE
    end
    @inbounds local_failures[lane] = failure
    @synchronize
    for stride in (128, 64, 32, 16, 8, 4, 2, 1)
        _reduce_validation!(local_failures, Int(lane), stride)
        @synchronize
    end
    if active && lane == 1
        @inbounds begin
            failure = local_failures[1]
            if !iszero(failure)
                status[1] = failure == 2 ? input_failure : output_failure
            end
        end
    end
end

@kernel function _publish_modal_lqg!(output, status, staged_command, committed, candidate,
    reacquire, candidate_reacquire,
)
    mode = @index(Global, Linear)
    if @inbounds iszero(status[1])
        @inbounds begin
            output[mode] = staged_command[mode]
            committed[mode, 1] = candidate[mode, 1]
            committed[mode, 2] = candidate[mode, 2]
            if mode == 1
                reacquire[1] = candidate_reacquire[1]
            end
        end
    end
end

function _device_modal_lqg_workspace(device, cpu; retain_state=false)
    modes = length(cpu.candidate_command)
    committed_state = retain_state ? _capture_array(device, cpu.committed_state) :
        _capture_zeros(device, Float32, modes, 2)
    candidate_state = similar(committed_state)
    candidate_command = _capture_zeros(device, Float32, modes)
    reacquire = _capture_array(device, Bool[retain_state && cpu.reacquire])
    candidate_reacquire = similar(reacquire)
    return (; committed_state, candidate_state, candidate_command, reacquire, candidate_reacquire)
end

_modal_lqg_failures(index) = _control_failures(index, (ModalLqgNonFiniteInput, ModalLqgNonFiniteOutput))

function _modal_lqg_kernels(backend)
    return (
        _stage_modal_lqg_modes!(backend, PROJECTION_WORKGROUP_SIZE),
        _validate_modal_lqg_modes!(backend, VALIDATION_WORKGROUP_SIZE),
        _publish_modal_lqg!(backend, PROJECTION_WORKGROUP_SIZE),
    )
end

function _modal_lqg_launches(
    kernels, workspace, output, status, mode_failures, coefficients, inputs, failures,
)
    extent = length(output)
    return (
        CapturedKernel(kernels[1], (workspace.candidate_state, workspace.candidate_command,
            mode_failures, status, coefficients, workspace.committed_state, workspace.reacquire,
            workspace.candidate_reacquire, inputs...), extent),
        CapturedKernel(kernels[2], (status, mode_failures, first(failures[1]), first(failures[2])),
            VALIDATION_WORKGROUP_SIZE),
        CapturedKernel(kernels[3], (output, status, workspace.candidate_command,
            workspace.committed_state, workspace.candidate_state, workspace.reacquire,
            workspace.candidate_reacquire), extent),
    )
end

capture_support(::Type{ModalLqgF32}, ::DeviceType) = SupportsCapture()

function prepare_capture(::CompleteTransition, device::DeviceType,
    prepared::PreparedAlgorithm{ModalLqgF32,<:ModalLqgPlan},
    outputs::Tuple, inputs::Tuple, status, index::Int32,
)
    _check_control_capture(device, prepared, outputs, inputs, status; input_overlap=:exact)
    _validate_modal_lqg_storage(prepared.workspace, prepared.plan)
    workspace = _device_modal_lqg_workspace(device, prepared.workspace; retain_state=true)
    coefficients = _capture_array(device, prepared.plan.coefficients)
    output = only(outputs)
    mode_failures = _capture_zeros(device, UInt8, length(output))
    failures = _modal_lqg_failures(index)
    kernels = _modal_lqg_kernels(KernelAbstractions.get_backend(output))
    launches = _modal_lqg_launches(kernels, workspace, output, status, mode_failures,
        coefficients, inputs, failures)
    return ControlCapture(launches, failures, ((workspace.committed_state, nothing),
        (workspace.reacquire, nothing)))
end

struct DeviceModalLqgPlan{C,K} <: FilterGraphAlgorithms.AbstractAlgorithmPlan
    coefficients::C
    kernels::K
    device::DeviceType
end

struct DeviceModalLqgWorkspace{W,S,F}
    state::W
    status::S
    mode_failures::F
    host_status::Vector{Int32}
    device::DeviceType
end

function prepare_algorithm(prepared::PreparedAlgorithm{ModalLqgF32,<:ModalLqgPlan}, device::DeviceType)
    return _with_eager_device(device) do
        _require_capture_workgroup(device, VALIDATION_WORKGROUP_SIZE;
            shared_memory=VALIDATION_WORKGROUP_SIZE * sizeof(Int32))
        coefficients = _capture_array(device, prepared.plan.coefficients)
        plan = DeviceModalLqgPlan(coefficients,
            _modal_lqg_kernels(KernelAbstractions.get_backend(coefficients)), device)
        state = _device_modal_lqg_workspace(device, prepared.workspace)
        workspace = DeviceModalLqgWorkspace(state, _capture_zeros(device, Int32, 1),
            _capture_zeros(device, UInt8, size(coefficients, 1)), zeros(Int32, 1), device)
        return PreparedAlgorithm(ModalLqgF32, plan, workspace, prepared.formats)
    end
end

function _replace_prepared_parameter(replacement, plan::DeviceModalLqgPlan, values)
    cpu = replacement(plan, values)
    return _with_eager_device(plan.device) do
        DeviceModalLqgPlan(_capture_array(plan.device, cpu.coefficients), plan.kernels, plan.device)
    end
end

modal_lqg_state(workspace::DeviceModalLqgWorkspace) = workspace.state.committed_state
# The publish kernel commits device state and reacquisition together after
# numerical validation. The checked wrapper only interprets the disposition.
commit!(workspace::DeviceModalLqgWorkspace) = workspace
discard!(workspace::DeviceModalLqgWorkspace) = workspace

function reset!(workspace::DeviceModalLqgWorkspace)
    _with_eager_device(workspace.device) do
        fill!(workspace.state.committed_state, 0f0)
        fill!(workspace.state.reacquire, false)
    end
    return workspace
end

_plan_adopted!(workspace::DeviceModalLqgWorkspace) = reset!(workspace)
recover!(workspace::DeviceModalLqgWorkspace) = reset!(workspace)

function _process_modal_lqg!(output, workspace::DeviceModalLqgWorkspace, plan::DeviceModalLqgPlan,
    residual, applied, valid,
)
    _require_current_device(plan.device)
    _require_array_device("modal LQG output", output, plan.device)
    _require_array_device("modal LQG residual", residual, plan.device)
    _require_array_device("modal LQG applied command", applied, plan.device)
    _require_array_device("modal LQG measurement validity", valid, plan.device)
    state = workspace.state
    _validate_modal_lqg_buffers(output, state, plan, residual, applied)
    status = workspace.status
    fill!(status, Int32(0))
    failures = _modal_lqg_failures(Int32(1))
    launches = _modal_lqg_launches(plan.kernels, state, output, status, workspace.mode_failures,
        plan.coefficients, (residual, applied, valid), failures)
    foreach(enqueue!, launches)
    copyto!(workspace.host_status, status)
    return complete!(ControlCapture(launches, failures), only(workspace.host_status))
end
