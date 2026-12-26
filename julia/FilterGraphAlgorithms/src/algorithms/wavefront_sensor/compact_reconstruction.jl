# Reversed dimensions preserve the row-major wire order in Julia storage.
struct _CompactPlan <: AbstractAlgorithmPlan
    protected::Int
    horizontal::Array{Float32,3}
    vertical::Matrix{Float32}
    weights::Matrix{Float32}
    indices::Matrix{UInt16}
    left::Matrix{Float32}
    right::Matrix{Float32}
    rows::Vector{Int}
    bank::Matrix{Float32}
    bases::Vector{Int32}
    groups::Vector{Int32}
end

struct _CompactWorkspace
    mid::Matrix{Float32}
    grid::Vector{Float32}
    low::Vector{Float32}
    lanes::Vector{Float32}
    result::Vector{Float32}
end

commit!(w::_CompactWorkspace) = w
discard!(w::_CompactWorkspace) = w
reset!(w::_CompactWorkspace) = w

function _compact_dimensions(config)
    (; channels, side, grid, rank, sparse, modes, outputs) = config
    all(>(0), (channels, side, grid, rank, sparse, modes, outputs)) ||
        throw(ArgumentError("compact extents must be positive"))
    # Compute in arbitrary precision before admitting any allocation or offset.
    columns = big(channels) * side * side
    columns <= 65536 && big(grid)^2 <= 2^24 ||
        throw(ArgumentError("compact offsets exceed their representation"))
    words = 2 * big(channels) * side * grid * rank +
        big(outputs) * (2 * big(sparse) + modes + 1) + columns * modes
    initial = config.initial_reconstructor
    groups = config.stencil_groups
    protected = config.protected_modes
    0 <= protected <= min(modes - 1, 32, outputs) ||
        throw(ArgumentError("invalid protected mode count"))
    protected == 0 || groups > 0 ||
        throw(ArgumentError("mixed operation requires a calibrated stencil"))
    groups >= 0 || throw(ArgumentError("negative stencil group count"))
    if groups > 0
        channels == 2 && side >= 16 && sparse == 64 ||
            throw(ArgumentError("invalid stencil geometry"))
        words += 512 * big(groups) + 2 * big(outputs) + (protected > 0 ? 2 : 0)
        isnothing(initial) || length(initial) == words ||
            throw(DimensionMismatch("wrong calibrated stencil extent"))
    elseif !isnothing(initial) && length(initial) > words
        extra = length(initial) - words - 2 * big(outputs)
        channels == 2 && side >= 16 && sparse == 64 && extra > 0 &&
            iszero(extra % 512) || throw(DimensionMismatch("invalid stencil extent"))
        words = length(initial)
    end
    words <= typemax(UInt32) ÷ sizeof(Float32) ||
        throw(ArgumentError("compact calibration exceeds the packed size limit"))
    return Int(columns), Int(words)
end

function _compact_plan(side, width, channels, grid, sparse, modes, outputs, data, protected)
    all(isfinite, data) || throw(ArgumentError("nonfinite compact coefficient"))
    if protected > 0
        data[end - 1] == -1 && data[end] == protected ||
            throw(ArgumentError("wrong mixed calibration tag"))
        data = @view data[1:(end - 2)]
    end
    cursor = 0
    function take(dims...)
        first = cursor + 1
        cursor += prod(dims)
        return reshape(data[first:cursor], dims)
    end
    columns = channels * side^2
    horizontal = permutedims(take(side, width, channels), (2, 1, 3))
    vertical = take(channels * width * side ÷ grid, grid)
    weights = take(sparse, outputs)
    offsets = take(sparse, outputs)
    left = take(modes, outputs)
    right = take(columns, modes)
    rows = take(outputs)
    all(i -> isinteger(i) && 0 <= i < columns, offsets) &&
        all(i -> isinteger(i) && 0 <= i < grid^2, rows) ||
        throw(ArgumentError("invalid compact coordinate"))
    if cursor == length(data)
        bank, bases, groups = zeros(Float32, 512, 0), Int32[], Int32[]
    else
        count = (length(data) - cursor - 2 * outputs) ÷ 512
        bank, origins, ids = take(512, count), take(outputs), take(outputs)
        all(v -> isinteger(v) && 0 <= v < side^2 &&
            Int(v) ÷ side <= side - 16 && Int(v) % side <= side - 16, origins) &&
            all(v -> isinteger(v) && 0 <= v < count, ids) ||
            throw(ArgumentError("invalid compact stencil map"))
        bases, groups = Int32.(origins), Int32.(ids)
    end
    if protected > 0
        q = Float64.(left[1:protected, :])
        gram = q * transpose(q)
        for j in axes(gram, 1)
            gram[j, j] -= 1
        end
        sum(abs2, gram) <= 1e-12 || throw(ArgumentError("nonorthonormal protected modes"))
        for factor in (horizontal, vertical)
            all(v -> Float32(Float16(v)) == v, factor) ||
                throw(ArgumentError("expected binary16 factors"))
        end
    end
    return _CompactPlan(protected, horizontal, vertical, weights, UInt16.(offsets),
        left, right, Int.(rows) .+ 1, bank, bases, groups)
end

function _replace_compact(plan, values)
    width, side, channels = size(plan.horizontal)
    return _compact_plan(side, width, channels, size(plan.vertical, 2),
        size(plan.weights, 1), size(plan.right, 2), length(plan.rows), vec(values), plan.protected)
end

function _prepare_compact(config)
    _, words = _compact_dimensions(config)
    (; channels, side, grid, rank, sparse, modes, outputs, initial_reconstructor) = config
    data = if isnothing(initial_reconstructor)
        zeros_fit = zeros(Float32, words)
        if config.protected_modes > 0
            # An unloaded mixed plan represents the zero map with Q = [I; 0].
            first = 2 * channels * rank * grid * side + 2 * outputs * sparse
            for j in 1:config.protected_modes
                zeros_fit[first + (j - 1) * modes + j] = 1
            end
            zeros_fit[end - 1] = -1
            zeros_fit[end] = config.protected_modes
        end
        zeros_fit
    else
        length(initial_reconstructor) == words ||
            throw(DimensionMismatch("wrong compact calibration length"))
        collect(Float32, initial_reconstructor)
    end
    plan = _compact_plan(side, rank * grid, channels, grid, sparse, modes, outputs, data,
        config.protected_modes)
    work = _CompactWorkspace(zeros(Float32, grid, channels * side * rank),
        zeros(Float32, grid^2), zeros(Float32, modes), zeros(Float32, 32),
        zeros(Float32, outputs))
    return (; plan, workspace=work)
end

function _compact_project!(out, w, p, x)
    Base.require_one_based_indexing(out, x)
    length(x) == size(p.right, 1) && length(out) == length(p.rows) ||
        throw(DimensionMismatch("wrong compact vector length"))
    all(isfinite, x) || return DenseReconstructionNonFiniteInput
    side = size(p.horizontal, 2)
    h = p.protected
    h == 0 || all(v -> isfinite(Float16(v)), x) || return DenseReconstructionNonFiniteInput
    _compact_horizontal!(w, p, x, 1:side)
    _compact_residual!(w, p, x)
    return _compact_finish!(out, w, p, x)
end

function _compact_horizontal!(w, p, x, rows)
    width, side, channels = size(p.horizontal)
    h = p.protected
    for c in 1:channels
        start = (c - 1) * side + first(rows) - 1
        @inbounds for i in (start * width + 1):((start + length(rows)) * width)
            w.mid[i] = 0f0
        end
    end
    # Each contiguous width contains rank consecutive rows of the intermediate.
    @inbounds for c in 1:channels, row in rows, j in 1:side
        base = (c - 1) * side + row - 1
        v = x[base * side + j]
        value = iszero(h) ? v : Float32(Float16(v))
        @simd for i in 1:width
            k = base * width + i
            w.mid[k] = fma(value, p.horizontal[i, j, c], w.mid[k])
        end
    end
    iszero(h) || map!(v -> Float32(Float16(v)), w.mid, w.mid)
    return nothing
end

@inline function _compact_lane_sum!(lanes)
    @inbounds for stride in (16, 8, 4, 2, 1), j in 1:stride
        lanes[j] += lanes[j + stride]
    end
    return lanes[1]
end

function _compact_residual!(w, p, x)
    @inbounds for i in eachindex(w.low)
        total = 0f0
        for j in 1:length(x)
            total = fma(p.right[j, i], x[j], total)
        end
        w.low[i] = total
    end
    return nothing
end

# Keep each ordered FMA chain live until the residual is available.
@inline function _compact_sparse_lanes!(lanes, p, x, i)
    side = size(p.horizontal, 2)
    @inbounds begin
        fill!(lanes, 0f0)
        if !isempty(p.bank)
            origin = Int(p.bases[i]) + 1
            group = Int(p.groups[i]) + 1
            for j in 0:511
                column = origin + (j ÷ 256) * side^2 + (j ÷ 16 % 16) * side + j % 16
                lane = j % 32 + 1
                lanes[lane] = fma(p.bank[j + 1, group], x[column], lanes[lane])
            end
        end
        for j in axes(p.weights, 1)
            lane = mod1(j, 32)
            value = x[Int(p.indices[j, i]) + 1]
            lanes[lane] = fma(p.weights[j, i], value, lanes[lane])
        end
    end
    return nothing
end

function _compact_finish!(out, w, p, x, prefix=nothing)
    grid = size(p.vertical, 2)
    h = p.protected
    fill!(w.grid, 0f0)
    @inbounds for row in 1:grid, j in axes(w.mid, 2)
        @simd for i in 1:grid
            k = (row - 1) * grid + i
            w.grid[k] = fma(p.vertical[j, row], w.mid[i, j], w.grid[k])
        end
    end
    lanes = w.lanes
    @inbounds for i in eachindex(p.rows)
        if isnothing(prefix)
            _compact_sparse_lanes!(lanes, p, x, i)
        else
            copyto!(lanes, 1, prefix, 32 * (i - 1) + 1, 32)
        end
        for j in (h + 1):length(w.low)
            lane = mod1(j - h, 32)
            lanes[lane] = fma(p.left[j, i], w.low[j], lanes[lane])
        end
        w.result[i] = w.grid[p.rows[i]] + _compact_lane_sum!(lanes)
    end
    if h > 0
        @inbounds for j in 1:h
            dot = 0f0
            for i in eachindex(w.result)
                dot = fma(p.left[j, i], w.result[i], dot)
            end
            w.low[j] -= dot
        end
        @inbounds for i in eachindex(w.result)
            delta = 0f0
            for j in 1:h
                delta = fma(p.left[j, i], w.low[j], delta)
            end
            w.result[i] += delta
        end
    end
    all(isfinite, w.result) || return DenseReconstructionNonFiniteOutput
    copyto!(out, w.result)
    return nothing
end

"""
Select entries of the separable sum of V X Uᵀ over planes and ranks, then add sparse
products and L(Rx) in output units. CPU contractions use ordered FP32 FMA.
Optional shared filters, sparse terms and low-rank products accumulate in
that order in 32 lanes reduced at strides
16, 8, 4, 2 and 1 before the rounded grid addition. A nonfinite input or
result rejects the frame before CPU output publication. There is no history.
Protected mixed operation rounds the separable input and intermediate to
Float16. The correction restores the specified projections using the original
Float32 input. See `CompactReconstructorF32Configuration` for the fit layout.
CUDA capture requires pedantic math and uses cuBLAS contractions with their
own FP32 reduction order. The graph gates candidate output on frame status.
"""
@algorithm CompactReconstructorF32 begin
    label = "compact-reconstructor-f32"
    failure = DenseReconstructionFailure

    """
    Set C channels, side S, grid P, rank Q, sparse width K, modes M and N outputs.
    Pack row-major FP32 U[C,Q,P,S], V[P,C,S,Q], weights[N,K], input offsets[N,K],
    L[N,M], R[M,C S²] and grid offsets[N] in sequence. Both offset tables contain
    exact zero-based integers. Input planes are consecutive and row-major.
    For C=2, S≥16 and K=64 the initial fit may append shared filters [G,2,16,16],
    N zero-based first-plane window origins and N zero-based group IDs. This
    fixes the parameter length. Set stencil_groups to G for an external fit.
    Apply the filters before the sparse exceptions.
    For protected_modes D > 0, append [-1, D] after the maps. Supply binary16
    factors in Float32 storage. Use the first D left columns as B and right
    rows as H. Require 1 ≤ D ≤ min(32, M−1, N) and ‖BᵀB − I‖F ≤ 1e-6.
    Round only the separable input and intermediate to Float16.
    Add B(Hx − Bᵀy) to the result y formed with the remaining modes.
    Pass `nothing` for the initial fit to use a zero map until parameter replacement.
    """
    @configuration CompactReconstructorF32Configuration begin
        channels::Int => graph_rebuild
        side::Int => graph_rebuild
        grid::Int => graph_rebuild
        rank::Int => graph_rebuild
        sparse::Int => graph_rebuild
        modes::Int => graph_rebuild
        outputs::Int => graph_rebuild
        input_schema::String => graph_rebuild
        output_schema::String => graph_rebuild
        reconstructor_schema::String => graph_rebuild
        (stencil_groups::Int = 0) => graph_rebuild
        (protected_modes::Int = 0) => graph_rebuild
        initial_reconstructor::Union{Nothing,AbstractVector} => construction
    end

    ports(configuration) = (
        input(:ordered_input, Float32, (first(_compact_dimensions(configuration)),),
            configuration.input_schema; name="ordered-input"),
        output(:output, Float32, (configuration.outputs,), configuration.output_schema;
            metadata_from=:ordered_input),
        parameter(:reconstructor, Float32, (last(_compact_dimensions(configuration)),),
            configuration.reconstructor_schema; replace=_replace_compact),
    )
    prepare(configuration) = _prepare_compact(configuration)
    process!(plan, workspace) = _compact_project!(output, workspace, plan, ordered_input)
end
