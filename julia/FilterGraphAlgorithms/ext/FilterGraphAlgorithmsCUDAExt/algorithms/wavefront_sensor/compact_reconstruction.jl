# The two cuBLAS contractions consume the packed row-major data as transposes.
# Each warp finishes one selected row with the same lane order as the CPU.
@inline function _stencil_lane(input, weights, indices, bank, bases, groups, side, row, lane)
    total = 0f0
    @inbounds origin = Int(bases[row]) + 1
    @inbounds group = Int(groups[row]) + 1
    # A lane spans one column of alternating rows on each plane.
    first = origin + ((lane - 1) ÷ 16) * side + (lane - 1) % 16
    pixels = ntuple(Val(16)) do k
        column = first + ((k - 1) ÷ 8) * side^2 + ((k - 1) % 8) * (2 * side)
        @inbounds input[column]
    end
    @inbounds for k in 1:16
        total = fma(bank[lane + 32 * (k - 1), group], pixels[k], total)
    end
    @inbounds begin
        x0 = input[Int(indices[lane, row]) + 1]
        x1 = input[Int(indices[lane + 32, row]) + 1]
        total = fma(weights[lane, row], x0, total)
        total = fma(weights[lane + 32, row], x1, total)
    end
    return total
end

@inline function _finish_correction(total, left, low, row, lane)
    @inbounds for j in lane:32:length(low)
        total = fma(left[j, row], low[j], total)
    end
    for stride in (16, 8, 4, 2, 1)
        total += CUDA.shfl_down_sync(CUDA.FULL_MASK, total, stride)
    end
    return total
end

# One unreduced value per lane preserves the original FP32 FMA chain.
@kernel function _compact_stencil_lanes!(prefix, input, weights, indices, bank,
        bases, groups, side)
    i = @index(Global, Linear)
    row, lane = (i - 1) ÷ 32 + 1, (i - 1) % 32 + 1
    @inbounds prefix[i] = _stencil_lane(input, weights, indices, bank, bases, groups,
        side, row, lane)
end

@kernel function _compact_finish_stencil!(output, prefix, left, low)
    i = @index(Global, Linear)
    row, lane = (i - 1) ÷ 32 + 1, (i - 1) % 32 + 1
    @inbounds total = _finish_correction(prefix[i], left, low, row, lane)
    if lane == 1
        @inbounds output[row] = total
    end
end

@kernel function _compact_correct!(output, input, weights, indices, left, low,
        bank, bases, groups, side, ::Val{N}) where {N}
    i = @index(Global, Linear)
    row = (i - 1) ÷ 32 + 1
    lane = (i - 1) % 32 + 1
    if row <= length(output)
        total = 0f0
        if N
            total = _stencil_lane(input, weights, indices, bank, bases, groups, side, row, lane)
        elseif size(weights, 1) == 256
            # Gather independently before the ordered sequence of eight FMAs.
            values = ntuple(Val(8)) do k
                j = lane + 32 * (k - 1)
                @inbounds input[Int(indices[j, row]) + 1]
            end
            @inbounds for k in 1:8
                j = lane + 32 * (k - 1)
                total = fma(weights[j, row], values[k], total)
            end
        else
            @inbounds for j in lane:32:size(weights, 1)
                total = fma(weights[j, row], input[Int(indices[j, row]) + 1], total)
            end
        end
        total = _finish_correction(total, left, low, row, lane)
        if lane == 1
            @inbounds output[row] = total
        end
    end
end

# Combining the selected grid entry is the only operation that needs both
# branches. An invalid candidate must not overwrite an earlier input failure.
@kernel function _compact_combine!(output, grid, rows, correction, status, failure)
    i = @index(Global, Linear)
    @inbounds value = grid[rows[i]] + correction[i]
    @inbounds output[i] = value
    _check_candidate!(status, failure, value)
end

@kernel function _compact_narrow!(dest, input, status, failure)
    i = @index(Global, Linear)
    @inbounds value = Float16(input[i])
    @inbounds dest[i] = value
    _check_candidate!(status, failure, Float32(value))
end

@inline function _compact_warp_sum(value)
    for stride in (16, 8, 4, 2, 1)
        value += CUDA.shfl_down_sync(CUDA.FULL_MASK, value, stride)
    end
    return value
end

# Map one block to one chunk. A pair shares a launch, never an accumulator.
@inline _projection_chunk(out, q, x, block) = (out, q, x, block)
@inline function _projection_chunk(out::Tuple, q::Tuple, x::Tuple, block)
    n = length(out[1])
    return block <= n ? (out[1], q[1], x[1], block) :
        (out[2], q[2], x[2], block - n)
end

# A fixed 32 chunks per mode gives one warp per mode in the restoration.
@kernel unsafe_indices=true function _compact_project!(dest, matrices, inputs)
    partial, q, output, block = _projection_chunk(dest, matrices, inputs, CUDA.blockIdx().x)
    t = CUDA.threadIdx().x
    sums = @localmem Float32 (8,)
    mode = (block - 1) ÷ 32 + 1
    i = (block - 1) % 32 * 256 + t
    v = 0f0
    while i <= length(output)
        @inbounds v = fma(q[i, mode], output[i], v)
        i += 8192
    end
    v = _compact_warp_sum(v)
    if t % 32 == 1
        @inbounds sums[(t - 1) ÷ 32 + 1] = v
    end
    @synchronize
    if t <= 32
        @inbounds total = _compact_warp_sum(t <= 8 ? sums[t] : 0f0)
        if t == 1
            @inbounds partial[block] = total
        end
    end
end

# Fetch each warp's independent partials and targets before reducing.
@inline function _compact_coefficients(partial, low, warp, lane, ::Val{P}) where {P}
    inputs = ntuple(Val(cld(P, 8))) do k
        j = warp + 8 * (k - 1)
        @inbounds j <= P ? (low[j], partial[(j - 1) * 32 + lane]) : (0f0, 0f0)
    end
    return map(x -> x[1] - _compact_warp_sum(x[2]), inputs)
end

@kernel unsafe_indices=true function _compact_restore!(
        output, q, low, partial, status, failure, ::Val{P}) where {P}
    t = CUDA.threadIdx().x
    i = (CUDA.blockIdx().x - 1) * 256 + t
    warp = (t - 1) ÷ 32 + 1
    lane = (t - 1) % 32 + 1
    coeff = @localmem Float32 (32,)
    values = _compact_coefficients(partial, low, warp, lane, Val(P))
    if lane == 1
        @inbounds for k in eachindex(values)
            coeff[warp + 8 * (k - 1)] = values[k]
        end
    end
    @synchronize
    if i <= length(output)
        delta = 0f0
        @inbounds for k in 1:P
            delta = fma(q[i, k], coeff[k], delta)
        end
        @inbounds value = output[i] + delta
        @inbounds output[i] = value
        _check_candidate!(status, failure, value)
    end
end

struct _CompactCapture{Buffers,Validate,Correct,Combine}
    buffers::Buffers
    validate!::Validate
    correct!::Correct
    combine!::Combine
    input_failure::Int32
    output_failure::Int32
end

capture_support(::Type{CompactReconstructorF32}, ::CUDA.CuDevice) = SupportsCapture()

function prepare_capture(::CompleteTransition, device::CUDA.CuDevice,
        prepared::PreparedAlgorithm{CompactReconstructorF32}, outputs::Tuple,
        inputs::Tuple, status, node_index::Int32)
    _require_current_device(device)
    _require_capture_workgroup(device, 256)
    input, output = only(inputs), only(outputs)
    for (name, array) in ((Symbol("ordered-input"), input), (:output, output))
        format = FilterGraphAlgorithms.algorithm_format(prepared, name)
        FilterGraphAlgorithms._validate_declared_array(format, array)
        _require_capture_array(String(name), array, device)
    end
    _require_capture_array("frame status", status, device)
    status isa CUDA.CuVector{Int32} && length(status) == 1 ||
        throw(ArgumentError("expected one Int32 status word"))
    (_capture_arrays_overlap(input, output) || _capture_arrays_overlap(input, status) ||
        _capture_arrays_overlap(output, status)) &&
        throw(ArgumentError("compact capture requires disjoint ports and status"))
    p = prepared.plan
    width, side, channels = size(p.horizontal)
    grid = size(p.vertical, 2)
    h = p.protected
    T = h == 0 ? Float32 : Float16
    mid = _capture_zeros(device, T, width, side, channels)
    planes = h == 0 ? reshape(input, side, side, channels) :
        _capture_zeros(device, T, side, side, channels)
    backend = KernelAbstractions.get_backend(output)
    low = _capture_zeros(device, Float32, size(p.right, 2))
    residual = iszero(h) ? low : view(low, (h + 1):length(low))
    mixed = iszero(h) ? nothing : (;
        q=_capture_array(device, permutedims(p.left[1:h, :])),
        partial=_capture_zeros(device, Float32, 32 * h),
        narrow! = _compact_narrow!(backend, 256),
        project! = _compact_project!(backend, 256),
        restore! = _compact_restore!(backend, 256))
    buffers = (; input, output, status, planes, mixed, low, residual,
        mid, stacked=reshape(mid, grid, :), grid=_capture_zeros(device, Float32, grid, grid),
        correction=_capture_zeros(device, Float32, length(output)),
        scratch=_capture_zeros(device, UInt8, 4 * 1024 * 1024),
        horizontal=_capture_array(device, permutedims(T.(p.horizontal), (2, 1, 3))),
        vertical=_capture_array(device, T.(p.vertical)),
        weights=_capture_array(device, p.weights), indices=_capture_array(device, p.indices),
        left=_capture_array(device, p.left[(h + 1):end, :]), right=_capture_array(device, p.right),
        bank=_capture_array(device, p.bank), bases=_capture_array(device, p.bases),
        groups=_capture_array(device, p.groups), side,
        rows=_capture_array(device, Int32.(p.rows)),
        alpha=_capture_array(device, Float32[1]), beta=_capture_array(device, Float32[0]))
    return _CompactCapture(buffers, _validate_projection_values!(backend, VALIDATION_WORKGROUP_SIZE),
        _compact_correct!(backend, 256), _compact_combine!(backend, 256),
        _failure_code(node_index, DenseReconstructionNonFiniteInput),
        _failure_code(node_index, DenseReconstructionNonFiniteOutput))
end

function preflight(::_CompactCapture)
    CUDA.CUDACore.math_mode() === CUDA.PEDANTIC_MATH ||
        throw(ArgumentError("compact reconstruction requires CUDA.PEDANTIC_MATH"))
    return nothing
end

# Only change dependencies during native recording. In eager warmup and on
# older CUDA installations the same operations execute in stream order.
function _compact_fork(first, second, stream)
    if isnothing(stream)
        first()
        second()
        return nothing
    end
    roots = CUDACore.capture_frontier(stream)
    isempty(roots) && throw(CUDA.CaptureError("missing compact input dependencies"))
    first()
    branch = CUDACore.capture_frontier(stream)
    isempty(branch) && throw(CUDA.CaptureError("missing compact product dependencies"))
    CUDACore.cuStreamUpdateCaptureDependencies_v2(stream, roots, C_NULL, length(roots),
        CUDACore.CU_STREAM_SET_CAPTURE_DEPENDENCIES)
    second()
    CUDACore.cuStreamUpdateCaptureDependencies_v2(stream, branch, C_NULL, length(branch),
        CUDACore.CU_STREAM_ADD_CAPTURE_DEPENDENCIES)
    return nothing
end

function _compact_residual!(b, stream)
    # Never let the independent reductions reuse the same cuBLAS workspace.
    isnothing(stream) || _bind_cuda_conditional_workspace!(b.scratch)
    try
        CUDA.CUBLAS.gemv!('T', b.alpha, b.right, b.input, b.beta, b.low)
    finally
        if !isnothing(stream)
            parent = _cuda_conditional_workspace[]
            if isnothing(parent)
                CUDA.CUBLAS.cublasSetStream_v2(CUDA.CUBLAS.handle(), stream)
            else
                _bind_cuda_conditional_workspace!(parent)
            end
        end
    end
    return nothing
end

# Explicit Ex arithmetic avoids changing the task-wide math policy. The
# destination of the first product rounds once to Float16 after FP32 accumulation.
function _compact_mixed_product!(b, trans, a, x, y)
    blas = CUDA.CUBLAS
    m, n, k = size(y, 1), size(y, 2), size(x, 1)
    blas.cublasGemmStridedBatchedEx(blas.handle(), trans, 'N', m, n, k,
        b.alpha, a, Float16, size(a, 1), m * k, x, Float16, k, k * n,
        b.beta, y, eltype(y), m, m * n, size(y, 3), blas.CUBLAS_COMPUTE_32F,
        blas.CUBLAS_GEMM_DEFAULT)
    return nothing
end

enqueue!(c::_CompactCapture) = _enqueue_compact!(c, nothing)

function _enqueue_compact!(c::_CompactCapture, progressive, final_product=nothing)
    preflight(c)
    b = c.buffers
    mixed = b.mixed
    if isnothing(mixed)
        c.validate!(b.status, b.input, c.input_failure; ndrange=VALIDATION_WORKGROUP_SIZE)
    else
        mixed.narrow!(b.planes, b.input, b.status, c.input_failure; ndrange=length(b.input))
    end
    parallel = isdefined(CUDACore, :capture_frontier) &&
        CUDA.driver_version() >= v"12.3" && CUDACore.is_capturing()
    stream = parallel ? CUDA.stream() : nothing
    correct = () -> c.correct!(b.correction, b.input, b.weights, b.indices, b.left,
        b.residual, b.bank, b.bases, b.groups, b.side, Val(!isempty(b.bank));
        ndrange=32 * length(b.output))
    if !isnothing(progressive) && !isnothing(progressive.stencil)
        r = progressive.readout
        slot = last(r.order) ÷ r.rows + 1
        _compact_split_stencil!(b, progressive.stencil, final_product, stream, slot)
    elseif isnothing(mixed)
        if isnothing(progressive)
            _compact_fork(
                () -> CUDA.CUBLAS.gemm_strided_batched!('T', 'N', b.alpha, b.horizontal,
                    b.planes, b.beta, b.mid),
                () -> _compact_residual!(b, stream), stream)
        elseif !isnothing(final_product)
            # All measurements are now valid dependencies of both branches.
            _compact_fork(() -> _compact_product!(b, final_product),
                () -> _compact_residual!(b, stream), stream)
        elseif isnothing(progressive.partials)
            _compact_residual!(b, nothing)
        else
            progressive.reduce!(b.low, progressive.partials; ndrange=32 * length(b.low))
        end
        _compact_fork(
            () -> CUDA.CUBLAS.gemm!('N', 'N', b.alpha, b.stacked, b.vertical, b.beta, b.grid),
            correct, stream)
    else
        # Only the grid selection needs both results. Keep the two chains
        # independent across the intermediate cuBLAS reductions.
        _compact_fork(
            () -> begin
                _compact_mixed_product!(b, 'T', b.horizontal, b.planes, b.mid)
                _compact_mixed_product!(b, 'N', b.stacked, b.vertical, b.grid)
            end,
            () -> begin
                _compact_residual!(b, stream)
                correct()
            end, stream)
    end
    c.combine!(b.output, b.grid, b.rows, b.correction, b.status, c.output_failure;
        ndrange=length(b.output))
    if !isnothing(mixed)
        mixed.project!(mixed.partial, mixed.q, b.output; ndrange=256 * length(mixed.partial))
        mixed.restore!(b.output, mixed.q, b.low, mixed.partial, b.status, c.output_failure,
            Val(size(mixed.q, 2));
            ndrange=256 * cld(length(b.output), 256))
    end
    return nothing
end

function complete!(c::_CompactCapture, status::Int32)
    status == c.input_failure && return DenseReconstructionNonFiniteInput
    status == c.output_failure && return DenseReconstructionNonFiniteOutput
    return nothing
end

reset!(c::_CompactCapture) = c

include("progressive_compact.jl")
