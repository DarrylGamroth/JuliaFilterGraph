import FilterGraphAlgorithms: ExposureMeanF32, ExposureMeanPlan, ExposureMeanWorkspace,
    _check_exposure_device, _finite_exposure_input, _update_exposure_vectors!,
    _update_exposure_lane!, prepare_algorithm

@kernel function _exposure_vectors!(integral, mean, input, retain_weight, publish_weight,
        duration, retain_integral, publish_integral)
    i = @index(Global, Linear)
    x = @inbounds Float64(input[i])
    _update_exposure_lane!(integral, mean, i, x, retain_weight, publish_weight,
        duration, retain_integral, publish_integral)
end

struct DeviceExposureMean{S,V,K}
    device::DeviceType
    status::S
    host_status::Vector{Int32}
    validate!::V
    update!::K
end

function prepare_algorithm(prepared::PreparedAlgorithm{ExposureMeanF32,<:ExposureMeanPlan},
        device::DeviceType)
    return _with_eager_device(device) do
        _require_capture_workgroup(device, VALIDATION_WORKGROUP_SIZE;
            shared_memory=VALIDATION_WORKGROUP_SIZE * sizeof(Int32))
        extent = only(algorithm_format(prepared, :input).shape)
        integral = _capture_zeros(device, Float64, extent)
        mean = _capture_zeros(device, Float32, extent)
        status = _capture_zeros(device, Int32, 1)
        backend = KernelAbstractions.get_backend(integral)
        execution = DeviceExposureMean(device, status, zeros(Int32, 1),
            _validate_projection_values!(backend, VALIDATION_WORKGROUP_SIZE),
            _exposure_vectors!(backend, PROJECTION_WORKGROUP_SIZE))
        workspace = ExposureMeanWorkspace(integral, mean, execution)
        return PreparedAlgorithm(ExposureMeanF32, prepared.plan, workspace, prepared.formats)
    end
end

function _check_exposure_device(backend::DeviceExposureMean, mean, input)
    _require_current_device(backend.device)
    _require_array_device("exposure mean output", mean, backend.device)
    _require_array_device("exposure mean input", input, backend.device)
    return nothing
end

function _finite_exposure_input(backend::DeviceExposureMean, input)
    fill!(backend.status, Int32(0))
    backend.validate!(backend.status, input, Int32(1); ndrange=VALIDATION_WORKGROUP_SIZE)
    copyto!(backend.host_status, backend.status)
    return iszero(only(backend.host_status))
end

function _update_exposure_vectors!(backend::DeviceExposureMean, integral, mean, input, retain_weight,
        publish_weight, duration, retain_integral, publish_integral)
    backend.update!(integral, mean, input, retain_weight, publish_weight, duration,
        retain_integral, publish_integral; ndrange=length(input))
    return nothing
end
