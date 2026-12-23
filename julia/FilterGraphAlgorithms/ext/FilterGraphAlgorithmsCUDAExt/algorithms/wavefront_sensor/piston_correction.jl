@kernel function _regularize_neighbours!(out, y, u, offsets, indices, weights, limits,
        status, failure)
    i = @index(Global, Linear)
    μ = 0f0
    @inbounds for j in (offsets[i]+1):offsets[i+1]
        k = indices[j]+1
        μ = fma(weights[j], u[k]+y[k], μ)
    end
    @inbounds v = FilterGraphAlgorithms._limit_increment(y[i], (u[i]+y[i])-μ, limits[i])
    @inbounds out[i] = v
    _check_candidate!(status, failure, v)
end

# Each projection uses the same 32 independent partials per mode as compact
# reconstruction. Keep E*x and L*y separate until the last warp reduction.
@kernel function _piston_delta!(delta, target, measured)
    i = @index(Global, Linear)
    @inbounds a = _compact_warp_sum(target[i])
    @inbounds b = _compact_warp_sum(measured[i])
    if (i-1) % 32 == 0
        @inbounds delta[(i-1) ÷ 32 + 1] = a-b
    end
end

@kernel function _lift_piston!(out, y, lift, delta, status, failure)
    i = @index(Global, Linear)
    @inbounds v = y[i]
    @inbounds for j in 1:length(delta)
        v = fma(lift[i,j], delta[j], v)
    end
    @inbounds out[i] = v
    _check_candidate!(status, failure, v)
end

struct _CorrectionCapture{B,V,F}
    buffers::B
    validate!::V
    run!::F
    input_failure::Int32
    output_failure::Int32
end

const _CorrectionNode = Union{NeighbourRegularizationF32,DifferentialPistonF32}
capture_support(::Type{<:_CorrectionNode}, ::CUDA.CuDevice) = SupportsCapture()

function _correction_runner(device, backend, p::NeighbourRegularizationPlan)
    kernel! = _regularize_neighbours!(backend, 256)
    offsets = _capture_array(device, p.offsets)
    indices = _capture_array(device, p.indices)
    weights = _capture_array(device, p.weights)
    limits = _capture_array(device, p.limits)
    return (b, failure) -> kernel!(b.out, b.y, b.x, offsets, indices, weights, limits,
        b.status, failure; ndrange=length(b.out))
end

function _correction_runner(device, backend, p::DifferentialPistonPlan)
    modes = size(p.lift, 2)
    E = _capture_array(device, permutedims(p.estimator))
    L = _capture_array(device, permutedims(p.readout))
    U = _capture_array(device, p.lift)
    target = _capture_zeros(device, Float32, 32*modes)
    measured = _capture_zeros(device, Float32, 32*modes)
    delta = _capture_zeros(device, Float32, modes)
    project! = _compact_project!(backend, 256)
    difference! = _piston_delta!(backend, 256)
    lift! = _lift_piston!(backend, 256)
    return function (b, failure)
        project!(target, E, b.x; ndrange=256*length(target))
        project!(measured, L, b.y; ndrange=256*length(measured))
        difference!(delta, target, measured; ndrange=length(target))
        lift!(b.out, b.y, U, delta, b.status, failure; ndrange=length(b.out))
    end
end

function prepare_capture(::CompleteTransition, device::CUDA.CuDevice,
        prepared::PreparedAlgorithm{A}, outputs::Tuple, inputs::Tuple,
        status, node_index::Int32) where {A<:_CorrectionNode}
    _require_current_device(device)
    _require_capture_workgroup(device, 256)
    length(inputs) == 2 || throw(ArgumentError("expected two correction inputs"))
    y, x = inputs
    out = only(outputs)
    port = A === DifferentialPistonF32 ? :measurements : :adopted
    for (name, array) in ((:increment, y), (port, x), (:output, out))
        format = FilterGraphAlgorithms.algorithm_format(prepared, name)
        FilterGraphAlgorithms._validate_declared_array(format, array)
        _require_capture_array(String(name), array, device)
    end
    _require_capture_array("frame status", status, device)
    status isa CUDA.CuVector{Int32} && length(status) == 1 ||
        throw(ArgumentError("expected one Int32 status word"))
    any(a -> _capture_arrays_overlap(a, status), (y, x, out)) ||
        any(a -> _capture_arrays_overlap(a, out), (y, x)) ?
        throw(ArgumentError("aliased correction storage")) : nothing
    backend = KernelAbstractions.get_backend(out)
    return _CorrectionCapture((; y, x, out, status),
        _validate_projection_values!(backend, VALIDATION_WORKGROUP_SIZE),
        _correction_runner(device, backend, prepared.plan),
        _failure_code(node_index, DenseReconstructionNonFiniteInput),
        _failure_code(node_index, DenseReconstructionNonFiniteOutput))
end

preflight(::_CorrectionCapture) = nothing
reset!(c::_CorrectionCapture) = c

function enqueue!(c::_CorrectionCapture)
    b = c.buffers
    for a in (b.y, b.x)
        c.validate!(b.status, a, c.input_failure; ndrange=VALIDATION_WORKGROUP_SIZE)
    end
    c.run!(b, c.output_failure)
    return nothing
end

function complete!(c::_CorrectionCapture, status::Int32)
    status == c.input_failure && return DenseReconstructionNonFiniteInput
    status == c.output_failure && return DenseReconstructionNonFiniteOutput
    return nothing
end
