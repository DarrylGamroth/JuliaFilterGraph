import FilterGraphAlgorithms:
    PixelCalibrationPlan,
    PixelCalibrationU16F32,
    PreparedAlgorithm,
    _calibrated_pixel,
    complete!,
    enqueue!,
    preflight,
    reset!

@kernel function _pixel_calibration!(output, flat, background, input, initial_status)
    index = @index(Global, Linear)
    # Calibration has no status readers. One lane can initialize the shared
    # status before the next kernel in a serial graph starts.
    if initial_status !== nothing && index == 1
        @inbounds initial_status[1] = Int32(0)
    end
    if index <= length(output)
        @inbounds output[index] = _calibrated_pixel(
            input[index],
            flat[index],
            background[index],
        )
    end
end

struct PixelCalibration{Calibrate,O,F,B,I,S,Bounds}
    calibrate!::Calibrate
    output::O
    flat::F
    background::B
    input::I
    frame_status::S
    bounds::Bounds
    neutral::Bool
end

_capture_pixel_bounds(device, plan) = nothing

function _prepare_capture(
    ::CompleteTransition,
    device,
    prepared::PreparedAlgorithm{PixelCalibrationU16F32,<:PixelCalibrationPlan},
    outputs::Tuple,
    inputs::Tuple,
    frame_status,
    node_index::Int32,
)
    length(outputs) == 1 || throw(
        ArgumentError("PixelCalibrationU16F32 capture requires one output"),
    )
    length(inputs) == 1 || throw(
        ArgumentError("PixelCalibrationU16F32 capture requires one input"),
    )
    output = only(outputs)
    input = only(inputs)
    FilterGraphAlgorithms._validate_declared_array(
        FilterGraphAlgorithms.algorithm_format(prepared, :raw),
        input,
    )
    FilterGraphAlgorithms._validate_declared_array(
        FilterGraphAlgorithms.algorithm_format(prepared, :calibrated),
        output,
    )
    _require_capture_array("raw detector input", input, device)
    _require_capture_array("calibrated detector output", output, device)
    _require_capture_array("captured frame status", frame_status, device)
    node_index > 0 || throw(ArgumentError("captured node index must be positive"))

    # Check the current coefficients once, alongside the captured snapshot.
    neutral = all(isone, prepared.plan.flat) &&
        all(x -> reinterpret(UInt32, x) == 0, prepared.plan.background)
    flat = _capture_array(device, prepared.plan.flat)
    background = _capture_array(device, prepared.plan.background)
    backend = KernelAbstractions.get_backend(output)
    return PixelCalibration(
        _pixel_calibration!(
            backend,
            PROJECTION_WORKGROUP_SIZE,
        ),
        output,
        flat,
        background,
        input,
        frame_status,
        _capture_pixel_bounds(device, prepared.plan), neutral,
    )
end

preflight(::PixelCalibration) = nothing

enqueue!(captured::PixelCalibration) = _enqueue_pixel_calibration!(captured, nothing)

function _enqueue_pixel_calibration!(captured::PixelCalibration, initial_status)
    captured.calibrate!(
        captured.output,
        captured.flat,
        captured.background,
        captured.input,
        initial_status;
        ndrange=length(captured.output),
    )
    return nothing
end

complete!(::PixelCalibration, ::Int32) = nothing
reset!(captured::PixelCalibration) = captured

FilterGraphAlgorithms.preserves_inputs(::PixelCalibration) = true
FilterGraphAlgorithms.validation_bindings(c::PixelCalibration) =
    (; inputs=(c.input,), outputs=(c.output,), status=c.frame_status)

# Finiteness requires proving the Float32 result at both UInt16 endpoints.
FilterGraphAlgorithms.finite_output(c::PixelCalibration, ::Val{1}) = c.bounds !== nothing

# Cold certificates for fixed Float32 calibration. No bound calculation runs
# during replay, and an unavailable certificate retains the checked adapter.
struct _PixelBounds
    magnitude::Float64
    quantum_exponent::Union{Nothing,Int}
end

const _CaptureBound = Union{_PixelBounds,_FiniteBound}

# The least significant set bit gives the exact dyadic quantum of a nonzero
# Float32 value. Zero imposes no lattice constraint.
function _dyadic_exponent(value::Float32)
    bits = reinterpret(UInt32, value) & 0x7fffffff
    iszero(bits) && return nothing
    isfinite(value) || return nothing
    encoded = Int(bits >> 23)
    fraction = bits & 0x007fffff
    mantissa = iszero(encoded) ? fraction : fraction | 0x00800000
    return (iszero(encoded) ? -149 : encoded - 150) + trailing_zeros(mantissa)
end

function _pixel_bounds(flat, background)
    _supported_bound_arithmetic() || return nothing
    magnitude = 0.0
    quantum = nothing
    for (coefficient, offset) in zip(flat, background)
        all(isfinite, (coefficient, offset)) || return nothing
        # UInt16 to Float32 conversion is exact. The rounded subtraction
        # and fixed-coefficient multiplication are monotone (in either
        # direction), so finite endpoints bound the whole input domain.
        lower = FilterGraphAlgorithms._calibrated_pixel(UInt16(0), coefficient, offset)
        upper = FilterGraphAlgorithms._calibrated_pixel(typemax(UInt16), coefficient, offset)
        all(isfinite, (lower, upper)) || return nothing
        magnitude = max(magnitude, abs(Float64(lower)), abs(Float64(upper)))
        iszero(coefficient) && continue
        offset_quantum = _dyadic_exponent(offset)
        difference_quantum = isnothing(offset_quantum) ? 0 : min(0, offset_quantum)
        product_quantum = max(-149, difference_quantum + _dyadic_exponent(coefficient))
        quantum = isnothing(quantum) ? product_quantum : min(quantum, product_quantum)
    end
    return _PixelBounds(magnitude, quantum)
end


_capture_output_bound(c::PixelCalibration, ::Val{1}) = c.bounds
