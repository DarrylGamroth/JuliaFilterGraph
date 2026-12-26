"""
    NeighbourRegularizationPlan(widths, indices, weights, limits)

For raw increment y and adopted mirror u, limit the deviation of t = u + y
from a leave-one-out weighted neighbour mean. The output is still an
increment. Indices are zero based, grouped in actuator order. Weights are
nonnegative and sum to one per row. Limits have the same units as y.
"""
struct NeighbourRegularizationPlan{T<:AbstractFloat} <: AbstractAlgorithmPlan
    offsets::Vector{Int}
    indices::Vector{Int}
    weights::Vector{T}
    limits::Vector{T}

    function NeighbourRegularizationPlan(widths::AbstractVector{<:Integer},
            indices::AbstractVector{<:Integer}, weights::AbstractVector{T},
            limits::AbstractVector{T}) where {T<:AbstractFloat}
        Base.require_one_based_indexing(widths, indices, weights, limits)
        n = length(limits)
        n > 0 && length(widths) == n && length(indices) == length(weights) ||
            throw(DimensionMismatch("neighbour calibration"))
        all(x -> isfinite(x) && x >= 0, limits) &&
            all(x -> isfinite(x) && x >= 0, weights) ||
            throw(ArgumentError("invalid neighbour weight or limit"))
        offsets = [0]
        for i in eachindex(widths)
            stop = Base.checked_add(last(offsets), Int(widths[i]))
            last(offsets) < stop <= length(indices) || throw(ArgumentError("invalid width"))
            row = (last(offsets)+1):stop
            all(j -> 0 <= j < n && j != i-1, view(indices, row)) ||
                throw(ArgumentError("invalid neighbour"))
            abs(sum(view(weights, row)) - one(T)) <= 16eps(T) ||
                throw(ArgumentError("unnormalized neighbours"))
            push!(offsets, stop)
        end
        last(offsets) == length(weights) || throw(DimensionMismatch("unused neighbours"))
        return new{T}(offsets, Vector{Int}(indices), Vector{T}(weights), Vector{T}(limits))
    end
end

"""
    DifferentialPistonPlan(estimator, readout, lift)

Apply y + U(E x − L y) to a correction y and ordered measurements x.
E and L have one row per differential mode. Calibration must supply
a right inverse U of L in the same actuator order. No fitting or gain
is applied here.
"""
struct DifferentialPistonPlan{T<:AbstractFloat} <: AbstractAlgorithmPlan
    estimator::Matrix{T}
    readout::Matrix{T}
    lift::Matrix{T}

    function DifferentialPistonPlan(E::AbstractMatrix{T}, L::AbstractMatrix{T},
            U::AbstractMatrix{T}) where {T<:AbstractFloat}
        Base.require_one_based_indexing(E, L, U)
        m, n = size(L)
        0 < m <= n && size(E, 1) == m && size(E, 2) > 0 && size(U) == (n, m) ||
            throw(DimensionMismatch("piston calibration"))
        all(a -> all(isfinite, a), (E, L, U)) ||
            throw(ArgumentError("nonfinite piston calibration"))
        return new{T}(Matrix{T}(E), Matrix{T}(L), Matrix{T}(U))
    end
end

"""Per-owner correction scratch. The public output is copied only after validation."""
struct PistonCorrectionWorkspace{T<:AbstractFloat}
    candidate::Vector{T}
    delta::Vector{T}
end
PistonCorrectionWorkspace(p::NeighbourRegularizationPlan{T}) where {T} =
    PistonCorrectionWorkspace(zeros(T, length(p.limits)), T[])
PistonCorrectionWorkspace(p::DifferentialPistonPlan{T}) where {T} =
    PistonCorrectionWorkspace(zeros(T, size(p.lift, 1)), zeros(T, size(p.lift, 2)))
commit!(w::PistonCorrectionWorkspace) = w
discard!(w::PistonCorrectionWorkspace) = w
reset!(w::PistonCorrectionWorkspace) = w

function _correction_storage(out, w, y, x, n, k, m, coefficients)
    Base.require_one_based_indexing(out, y, x)
    length(out) == length(w.candidate) == length(y) == n &&
        length(x) == k && length(w.delta) == m ||
        throw(DimensionMismatch("correction storage"))
    dest = (out, w.candidate, w.delta)
    for (i, a) in pairs(dest)
        (Base.mightalias(a, y) || Base.mightalias(a, x)) &&
            throw(ArgumentError("aliased correction input"))
        for b in coefficients
            Base.mightalias(a, b) && throw(ArgumentError("aliased correction input"))
        end
        for j in 1:(i-1)
            Base.mightalias(a, dest[j]) && throw(ArgumentError("aliased scratch"))
        end
    end
    return all(isfinite, y) && all(isfinite, x)
end

@inline function _limit_increment(y, d, bound)
    return y - (d - clamp(d, -bound, bound))
end

function process!(out::AbstractVector{T}, w::PistonCorrectionWorkspace{T},
        p::NeighbourRegularizationPlan{T}, y::AbstractVector{T},
        adopted::AbstractVector{T}) where {T}
    n = length(p.limits)
    _correction_storage(out, w, y, adopted, n, n, 0, (p.weights, p.limits)) ||
        return DenseReconstructionNonFiniteInput
    for i in 1:n
        μ = zero(T)
        for j in (p.offsets[i]+1):p.offsets[i+1]
            k = p.indices[j]+1
            μ = fma(p.weights[j], adopted[k]+y[k], μ)
        end
        d = (adopted[i]+y[i]) - μ
        v = _limit_increment(y[i], d, p.limits[i])
        isfinite(v) || return DenseReconstructionNonFiniteOutput
        w.candidate[i] = v
    end
    copyto!(out, w.candidate)
    return nothing
end

function process!(out::AbstractVector{T}, w::PistonCorrectionWorkspace{T},
        p::DifferentialPistonPlan{T}, y::AbstractVector{T}, x::AbstractVector{T}) where {T}
    n, m = size(p.lift)
    _correction_storage(out, w, y, x, n, size(p.estimator, 2), m,
        (p.estimator, p.readout, p.lift)) || return DenseReconstructionNonFiniteInput
    for i in 1:m
        target = measured = zero(T)
        for j in eachindex(x)
            target = fma(p.estimator[i,j], x[j], target)
        end
        for j in eachindex(y)
            measured = fma(p.readout[i,j], y[j], measured)
        end
        w.delta[i] = target - measured
    end
    copyto!(w.candidate, y)
    for j in 1:m
        @simd for i in 1:n
            w.candidate[i] = fma(p.lift[i,j], w.delta[j], w.candidate[i])
        end
    end
    all(isfinite, w.candidate) || return DenseReconstructionNonFiniteOutput
    copyto!(out, w.candidate)
    return nothing
end

function _neighbour_plan(widths, indices, data)
    n = length(indices)
    return NeighbourRegularizationPlan(widths, indices, data[1:n], data[n+1:end])
end
_replace_neighbours(p, values) = _neighbour_plan(diff(p.offsets), p.indices, vec(values))

"""Limit a proposed mirror target using calibrated strong neighbours, returning an increment."""
@algorithm NeighbourRegularizationF32 begin
    label = "neighbour-regularization-f32"
    failure = DenseReconstructionFailure
    """One gather width per actuator. Pack weights followed by deviation limits."""
    @configuration NeighbourRegularizationF32Configuration begin
        widths::Vector{Int} => graph_rebuild
        indices::Vector{Int} => graph_rebuild
        increment_schema::String => graph_rebuild
        adopted_schema::String => graph_rebuild
        calibration_schema::String => graph_rebuild
        initial_calibration::Vector{Float32} => construction
    end
    ports(configuration) = (
        input(:increment, Float32, (length(configuration.widths),), configuration.increment_schema),
        input(:adopted, Float32, (length(configuration.widths),), configuration.adopted_schema),
        output(:output, Float32, (length(configuration.widths),), configuration.increment_schema;
            metadata_from=:increment),
        parameter(:calibration, Float32, (length(configuration.indices)+length(configuration.widths),),
            configuration.calibration_schema; replace=_replace_neighbours),
    )
    prepare(configuration) = begin
        plan = _neighbour_plan(configuration.widths, configuration.indices,
            configuration.initial_calibration)
        (plan=plan, workspace=PistonCorrectionWorkspace(plan))
    end
    process!(plan, workspace) = process!(output, workspace, plan, increment, adopted)
end

function _piston_count(n, k, m)
    0 < m <= n && k > 0 || throw(ArgumentError("invalid piston dimensions"))
    return Base.checked_mul(m, Base.checked_add(k, Base.checked_mul(2, n)))
end

function _piston_plan(n, k, m, data)
    length(data) == _piston_count(n, k, m) || throw(DimensionMismatch("piston coefficients"))
    a, b = m*k, m*(k+n)
    return DifferentialPistonPlan(reshape(data[1:a], m, k), reshape(data[a+1:b], m, n),
        reshape(data[b+1:end], n, m))
end
_replace_piston(p, values) = _piston_plan(size(p.lift, 1), size(p.estimator, 2),
    size(p.lift, 2), vec(values))

"""Replace the measured differential components of a mirror increment."""
@algorithm DifferentialPistonF32 begin
    label = "differential-piston-f32"
    failure = DenseReconstructionFailure
    """Pack column-major estimator, readout and lift consecutively as one calibration."""
    @configuration DifferentialPistonF32Configuration begin
        actuators::Int => graph_rebuild
        measurements::Int => graph_rebuild
        modes::Int => graph_rebuild
        increment_schema::String => graph_rebuild
        measurement_schema::String => graph_rebuild
        calibration_schema::String => graph_rebuild
        initial_calibration::Vector{Float32} => construction
    end
    ports(configuration) = (
        input(:increment, Float32, (configuration.actuators,), configuration.increment_schema),
        input(:measurements, Float32, (configuration.measurements,), configuration.measurement_schema),
        output(:output, Float32, (configuration.actuators,), configuration.increment_schema;
            metadata_from=:increment),
        parameter(:calibration, Float32,
            (_piston_count(configuration.actuators, configuration.measurements, configuration.modes),),
            configuration.calibration_schema; replace=_replace_piston),
    )
    prepare(configuration) = begin
        plan = _piston_plan(configuration.actuators, configuration.measurements,
            configuration.modes, configuration.initial_calibration)
        (plan=plan, workspace=PistonCorrectionWorkspace(plan))
    end
    process!(plan, workspace) = process!(output, workspace, plan, increment, measurements)
end

# Reproduce the two-level tracking reduction, including zero-padded warps.
# This differs from the ordered FMA dot used by differential replacement.
function _tracking_sum!(v)
    @inbounds for base in 0:32:224
        for d in (16, 8, 4, 2, 1), lane in 1:d
            v[base+lane] += v[base+lane+d]
        end
        v[base ÷ 32 + 1] = v[base+1]
    end
    fill!(view(v, 9:32), 0f0)
    @inbounds for d in (16, 8, 4, 2, 1), lane in 1:d
        v[lane] += v[lane+d]
    end
    return v[1]
end

"""
    tracking_projections!(out, work, plan, x, y, u)

Project the measurements, candidate increment and adopted demand with a
differential piston calibration. Write E*x, L*y and L*u in the three
columns of `out`, one row per mode. Use disjoint FP32 workspace of length
`512 + length(out)`. Each input has at most 65536 coordinates. Return
`nothing` on success. On nonfinite input or result keep `out` unchanged.
"""
function tracking_projections!(out::AbstractMatrix{Float32}, work::AbstractVector{Float32},
        p::DifferentialPistonPlan{Float32}, x::AbstractVector{Float32},
        y::AbstractVector{Float32}, u::AbstractVector{Float32})
    Base.require_one_based_indexing(out, work, x, y, u)
    m, n = size(p.readout)
    k = size(p.estimator, 2)
    max(k, n) <= 256^2 && length(x) == k && length(y) == length(u) == n &&
        size(out) == (m, 3) && length(work) == 512 + length(out) ||
        throw(DimensionMismatch("tracking projections"))
    for a in (x, y, u, p.estimator, p.readout, p.lift)
        (Base.mightalias(out, a) || Base.mightalias(work, a)) &&
            throw(ArgumentError("aliased projection storage"))
    end
    Base.mightalias(work, out) && throw(ArgumentError("aliased projection output"))
    get_zero_subnormals() && throw(ArgumentError("gradual underflow required"))
    all(isfinite, x) && all(isfinite, y) && all(isfinite, u) ||
        return DenseReconstructionNonFiniteInput
    terms, parts = view(work, 1:256), view(work, 257:512)
    for (group, (a, v)) in enumerate(((p.estimator, x), (p.readout, y), (p.readout, u)))
        for mode in 1:m
            fill!(parts, 0f0)
            for block in 1:cld(length(v), 256)
                offset = (block - 1)*256
                fill!(terms, 0f0)
                @inbounds for i in 1:min(256, length(v) - offset)
                    terms[i] = a[mode, offset+i]*v[offset+i]
                end
                parts[block] = _tracking_sum!(terms)
            end
            value = _tracking_sum!(parts)
            isfinite(value) || return DenseReconstructionNonFiniteOutput
            work[512 + (group-1)*m + mode] = value
        end
    end
    copyto!(out, 1, work, 513, length(out))
    return nothing
end
