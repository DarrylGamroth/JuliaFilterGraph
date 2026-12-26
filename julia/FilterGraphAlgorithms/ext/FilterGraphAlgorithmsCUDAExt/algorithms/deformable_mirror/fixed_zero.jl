@kernel function _scatter_fixed_zero!(out, active, indices, status)
    i = @index(Global, Linear)
    if iszero(@inbounds status[1])
        @inbounds begin
            j = indices[i]
            out[i] = iszero(j) ? 0f0 : active[j]
        end
    end
end

capture_support(::Type{FixedZeroVdmToPdmF32}, ::CUDA.CuDevice) = SupportsCapture()

function prepare_capture(::CompleteTransition, device::CUDA.CuDevice,
        prepared::PreparedAlgorithm{FixedZeroVdmToPdmF32}, outputs::Tuple,
        inputs::Tuple, status, ::Int32)
    backend = _check_capture_ports(device, prepared, outputs, inputs, status)
    _require_capture_workgroup(device, 256)
    plan = prepared.plan
    indices = zeros(Int, plan.physical_count)
    indices[plan.active] .= eachindex(plan.active)
    args = (only(outputs), only(inputs), _capture_array(device, indices), status)
    return CapturedKernel(_scatter_fixed_zero!(backend, 256), args, length(indices))
end
