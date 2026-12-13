module FilterGraphAlgorithmsCuTileExt

using CUDA
import cuTile
import FilterGraphAlgorithms: enqueue!

const ct = cuTile
const FLOAT32_MAX = floatmax(Float32)

# A tile covers four groups of the same 32 logical lanes. Keep the order
# explicit even when the compiler maps these lanes to a different block size.
function _feedback!(y, x, w, status, input_failure, output_failure)
    row = ct.bid(1)
    acc = zeros(Float64, 32, 1)
    invalid = zeros(Bool, 128, 1)
    for k in Int32(1):cld(Int32(size(w, 1)), Int32(128))
        v = reshape(ct.load(x, (k,), (128,); padding_mode=ct.PaddingMode.Zero), (128, 1))
        a = ct.load(w, (k, row), (128, 1); padding_mode=ct.PaddingMode.Zero)
        invalid = invalid .| .!(abs.(v) .<= FLOAT32_MAX)
        a1 = ct.extract(a, (1, 1), (32, 1))
        x1 = ct.extract(v, (1, 1), (32, 1))
        acc = fma.(Float64.(a1), Float64.(x1), acc)
        a2 = ct.extract(a, (2, 1), (32, 1))
        x2 = ct.extract(v, (2, 1), (32, 1))
        acc = fma.(Float64.(a2), Float64.(x2), acc)
        a3 = ct.extract(a, (3, 1), (32, 1))
        x3 = ct.extract(v, (3, 1), (32, 1))
        acc = fma.(Float64.(a3), Float64.(x3), acc)
        a4 = ct.extract(a, (4, 1), (32, 1))
        x4 = ct.extract(v, (4, 1), (32, 1))
        acc = fma.(Float64.(a4), Float64.(x4), acc)
    end
    bad = any(invalid; dims=1)
    t32 = reshape(acc, (32,))
    t16 = ct.extract(t32, (1,), (16,)) .+ ct.extract(t32, (2,), (16,))
    t8 = ct.extract(t16, (1,), (8,)) .+ ct.extract(t16, (2,), (8,))
    t4 = ct.extract(t8, (1,), (4,)) .+ ct.extract(t8, (2,), (4,))
    t2 = ct.extract(t4, (1,), (2,)) .+ ct.extract(t4, (2,), (2,))
    dot = ct.extract(t2, (1,), (1,)) .+ ct.extract(t2, (2,), (1,))
    result = Float32.(dot)
    # Each row scans the entire input, so all rows agree on input failure.
    # An earlier node's failure always wins. A successful row may only write
    # the graph's private candidate, never the published result.
    code = if bad[1, 1]
        input_failure
    elseif !(abs(result[1]) <= FLOAT32_MAX)
        output_failure
    else
        Int32(0)
    end
    previous = ct.atomic_cas(status, 1, Int32(0), code)
    if previous == Int32(0) && code == Int32(0)
        ct.store(y; index=row, tile=result)
    end
    return
end

# A compiled TileKernel expects arguments adapted to TileArray just as
# CUDA.@cuda would supply them. Keep the CuArray owners in the adapter.
struct FeedbackKernel{K}
    compiled::K
end

function (kernel::FeedbackKernel)(args...; blocks)
    kernel.compiled(map(ct.cuTileconvert, args)...; blocks)
    return nothing
end

function _compile(c, warps)
    compiled = CUDA.@cuda backend=cuTile launch=false num_worker_warps=warps _feedback!(
        c.output, c.input, c.reconstructor, c.frame_status, c.input_failure, c.output_failure)
    return FeedbackKernel(compiled)
end

function _run!(c, input, prior=Int32(0))
    copyto!(c.input, input)
    fill!(c.output, NaN32)
    fill!(c.frame_status, prior)
    enqueue!(c)
    return only(Array(c.frame_status))
end

function _qualify!(c, probe, expected)
    _run!(c, probe) == 0 && isequal(Array(c.output), expected) || return false
    _run!(c, probe, Int32(1)) == 1 && all(isnan, Array(c.output)) || return false

    # Scratch calibration tests final rounding, overflow and failure priority.
    w = zeros(Float32, size(c.reconstructor))
    w[1, :] .= 2
    copyto!(c.reconstructor, w)
    x = fill(floatmax(Float32), length(probe))
    _run!(c, x) == c.output_failure || return false
    x[end] = NaN32
    _run!(c, x) == c.input_failure || return false
    if length(x) >= 17
        w[1, :] .= 2.0f0^60
        w[2, :] .= 1
        w[17, :] .= -2.0f0^60
        copyto!(c.reconstructor, w)
        fill!(x, 1)
        _run!(c, x) == 0 && all(isone, Array(c.output)) || return false
    end
    return true
end

function _median_replay(c, stream, expected)
    fill!(c.output, NaN32)
    CUDA.synchronize(; blocking=true)
    elapsed = CUDA.stream!(stream) do
        _measure_replay(c, stream)
    end
    only(Array(c.frame_status)) == 0 && isequal(Array(c.output), expected) ||
        return nothing
    return elapsed
end

function _measure_replay(c, stream)
    graph = CUDA.CUDACore.instantiate(CUDA.capture(() -> enqueue!(c); stream))
    samples = Vector{UInt64}(undef, 41)
    GC.@preserve c begin
        for i in -15:length(samples)
            start = time_ns()
            CUDA.CUDACore.launch(graph, stream)
            CUDA.synchronize(stream; blocking=true)
            i > 0 && (samples[i] = time_ns() - start)
        end
    end
    return partialsort!(samples, 21)
end

_supported_shape(rows, entries) = rows < (1 << 24) && entries <= typemax(Int32)

function tune_feedback(c, adapter)
    # Calibration and ports belong to the caller. Even a rejected candidate
    # must leave them untouched. Only the winning kernel survives preparation.
    # Tile IR uses a 24-bit launch grid and signed 32-bit array offsets.
    _supported_shape(length(c.output), length(c.reconstructor)) || return c
    stream = CUDA.CuStream(; flags=CUDA.STREAM_NON_BLOCKING)
    x, w = similar(c.input), similar(c.reconstructor)
    y, status = similar(c.output), similar(c.frame_status)
    n = length(x)
    probe = Float32[mod(i, 17) - 8 for i in 1:n] ./ (16f0 * n)
    copyto!(w, c.reconstructor)
    base = adapter(c, nothing, x, w, y, status)
    _run!(base, probe) == 0 || return c
    expected = Array(y)
    best = _median_replay(base, stream, expected)
    isnothing(best) && return c
    winner = c
    for warps in (nothing, 1)
        kernel = try
            _compile(c, warps)
        catch err
            # Only compilation is optional. Driver errors during execution
            # or capture must reach the caller.
            err isa Union{ArgumentError,ErrorException,ProcessFailedException,
                ct.TileCompilerTimeoutError} || rethrow()
            @debug "cuTile feedback compiler unavailable" warps exception=(err, catch_backtrace())
            continue
        end
        candidate = adapter(c, kernel, x, w, y, status)
        copyto!(w, c.reconstructor)
        if !_qualify!(candidate, probe, expected)
            @warn "Excluded cuTile feedback kernel after parity check" warps
            continue
        end
        copyto!(w, c.reconstructor)
        _run!(candidate, probe) == 0 && isequal(Array(y), expected) || continue
        elapsed = _median_replay(candidate, stream, expected)
        isnothing(elapsed) && continue
        @debug "CUDA feedback preparation" warps elapsed_ns=Int(elapsed) best_ns=Int(best)
        if elapsed < best
            best = elapsed
            winner = adapter(c, kernel, c.input, c.reconstructor, c.output, c.frame_status)
        end
    end
    return winner
end

end
