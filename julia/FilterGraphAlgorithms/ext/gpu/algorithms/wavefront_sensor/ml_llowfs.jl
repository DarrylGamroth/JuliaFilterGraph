import FilterGraphAlgorithms: MlLlowfsF32, MlLlowfsParametersMissing, MlLlowfsNonFiniteInput,
    MlLlowfsInvalidFlux, MlLlowfsInvalidStandardDeviation, MlLlowfsNonFiniteOutput
import FilterGraphAlgorithms.SimpleChains as SC

@kernel function _llowfs_convolution!(out, input, weights, bias, activation, status)
    i = @index(Global, Linear)
    @inbounds if iszero(status[1])
        r,c,channel = Tuple(CartesianIndices(out)[i])
        x = 0f0
        for k in axes(weights, 3), b in axes(weights, 2), a in axes(weights, 1)
            x = fma(input[r+a-1,c+b-1,k], weights[a,b,k,channel], x)
        end
        out[i] = activation(x + bias[channel])
    end
end

@kernel function _llowfs_max_pool!(out, input, window, status)
    i = @index(Global, Linear)
    @inbounds if iszero(status[1])
        r,c,k = Tuple(CartesianIndices(out)[i])
        x = -Inf32
        for b in 1:window[2], a in 1:window[1]
            x = max(x, input[(r-1)*window[1]+a, (c-1)*window[2]+b, k])
        end
        out[i] = x
    end
end

@inline function _llowfs_dot(weights, input, row)
    x = 0f0
    @inbounds for j in axes(weights, 2)
        x = fma(weights[row, j], input[j], x)
    end
    return x
end

@kernel function _llowfs_dense!(out, input, weights, bias, activation, status)
    row = @index(Global, Linear)
    @inbounds if iszero(status[1])
        x = _llowfs_dot(weights, input, row) + bias[row]
        out[row] = activation(x)
    end
end

function _llowfs_layer(device, backend, layer::SC.Conv, parameters, input, out, status)
    weights, bias = map(x -> _capture_array(device, Array(x)), parameters)
    return CapturedKernel(_llowfs_convolution!(backend, 128),
        (out, input, weights, bias, layer.f, status), length(out))
end

function _llowfs_layer(device, backend, ::SC.MaxPool{W}, ::Nothing, input, out, status) where {W}
    return CapturedKernel(_llowfs_max_pool!(backend, 128), (out, input, W, status), length(out))
end

function _llowfs_layer(device, backend, layer::SC.TurboDense, parameters, input, out, status)
    weights, bias = map(x -> _capture_array(device, Array(x)), parameters)
    return CapturedKernel(_llowfs_dense!(backend, 128),
        (out, input, weights, bias, layer.f, status), length(out))
end

_fused_llowfs_readout(backend, layer, out) = false
function _llowfs_readout end

# This chain is serial and has no residual branches. A layer consumes only the
# preceding activation. Flatten is a view and must keep its parent's slot.
function _llowfs_activations(device, shape, layers)
    layout = Tuple{Int,Tuple}[(1, shape)]
    capacities = [prod(shape), 0]
    slot = 1
    for layer in layers
        shape, _ = FilterGraphAlgorithms._llowfs_layer_extents(layer, shape)
        if !(layer isa SC.Flatten)
            slot = 3 - slot
            capacities[slot] = max(capacities[slot], prod(shape))
        end
        push!(layout, (slot, shape))
    end
    storage = map(n -> iszero(n) ? nothing : _capture_zeros(device, Float32, n), capacities)
    return map(layout) do (slot, dims)
        reshape(view(storage[slot], 1:prod(dims)), dims)
    end
end

struct CapturedMlLlowfs{K,F}
    kernels::K
    failures::F
end

capture_support(::Type{MlLlowfsF32}, ::DeviceType) = SupportsCapture()
function prepare_capture(::CompleteTransition, device::DeviceType, p::PreparedAlgorithm{MlLlowfsF32},
        outputs::Tuple, inputs::Tuple, status, index::Int32)
    _check_capture_ports(device, p, outputs, inputs, status)
    backend = KernelAbstractions.get_backend(only(inputs))
    errors = (MlLlowfsParametersMissing, MlLlowfsNonFiniteInput, MlLlowfsInvalidFlux,
        MlLlowfsInvalidStandardDeviation, MlLlowfsNonFiniteOutput)
    failures = map(f -> _failure_code(index, f), errors)
    length(p.plan.parameters) == p.plan.model.parameter_count ||
        throw(DimensionMismatch("ML LLOWFS plan has the wrong parameter extent"))
    chain = p.plan.model.chain
    parameters = SC.params(chain, p.plan.parameters)
    _, rows, columns = size(only(inputs))
    fused = _fused_llowfs_readout(backend, last(chain.layers), only(outputs))
    layers = fused ? Base.front(chain.layers) : chain.layers
    activations = _llowfs_activations(device, (rows, columns, 1), layers)
    input = first(activations)
    normalize = _capture_crop_normalization(backend, input, only(inputs), status,
        p.plan.ready ? Int32(0) : failures[1],
        (nonfinite=failures[2], flux=failures[3], deviation=failures[4]))
    kernels = (normalize,)
    for (i, layer) in pairs(layers)
        out = activations[i + 1]
        if !(layer isa SC.Flatten)
            launch = _llowfs_layer(device, backend, layer, parameters[i], input, out, status)
            kernels = (kernels..., launch)
        end
        input = out
    end
    if fused
        readout = _llowfs_readout(device, backend, last(chain.layers), last(parameters),
            input, only(outputs), status, last(failures))
        return CapturedMlLlowfs((kernels..., readout), map(Pair, failures, errors))
    end
    validate = CapturedKernel(_validate_projection_values_portable!(backend, VALIDATION_WORKGROUP_SIZE),
        (status, input, last(failures)), VALIDATION_WORKGROUP_SIZE)
    publish = CapturedKernel(_publish_llowfs!(backend,32), (only(outputs),input,status), length(input))
    return CapturedMlLlowfs((kernels..., validate, publish), map(Pair, failures, errors))
end

@kernel function _publish_llowfs!(out, input, status)
    i = @index(Global, Linear)
    @inbounds iszero(status[1]) && (out[i] = input[i])
end

preflight(::CapturedMlLlowfs) = nothing
enqueue!(a::CapturedMlLlowfs) = foreach(enqueue!, a.kernels)
function complete!(a::CapturedMlLlowfs, status::Int32)
    for (code, failure) in a.failures
        status == code && return failure
    end
    return nothing
end
reset!(a::CapturedMlLlowfs) = a
