@kernel function _whiten_windows!(out, raw, data, origins, rows, cols, status)
    j = @index(Global, Linear)
    if iszero(@inbounds status[1])
        c, r = divrem(j - 1, rows)
        FilterGraphAlgorithms._whiten_site!(out, raw, data, origins, rows, cols, r + 1, c + 1)
    end
end

capture_support(::Type{PyramidWhiteningU16F32}, ::CUDA.CuDevice) = SupportsCapture()

function prepare_capture(::CompleteTransition, device::CUDA.CuDevice,
        prepared::PreparedAlgorithm{PyramidWhiteningU16F32}, outputs::Tuple,
        inputs::Tuple, status, ::Int32)
    backend = _check_capture_ports(device, prepared, outputs, inputs, status)
    _require_capture_workgroup(device, 256)
    plan = prepared.plan
    rows, cols = plan.regions.region_size
    args = (only(outputs), only(inputs), _capture_array(device, plan.coefficients),
        Tuple(plan.regions.origins), rows, cols, status)
    return CapturedKernel(_whiten_windows!(backend, 256), args, rows * cols)
end
