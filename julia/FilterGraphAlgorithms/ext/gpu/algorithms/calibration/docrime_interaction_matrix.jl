const DocrimeInteractionMatrix = Union{
    DocrimeOpenLoopInteractionMatrixF32,DocrimeClosedLoopInteractionMatrixF32,
}

@kernel function _docrime_interaction_check_range!(status, count, failure)
    index = @index(Global, Linear)
    if index == 1 && @inbounds(iszero(status[1]) && count[1] > UInt64(typemax(Int)))
        @inbounds status[1] = failure
    end
end

@kernel function _docrime_interaction_normalize!(covariance, status, input, count)
    index = @index(Global, Linear)
    if @inbounds iszero(status[1])
        @inbounds n = count[1]
        value = n < 2 ? 0.0f0 : @inbounds(input[index] * inv(Float32(n - 1)))
        @inbounds covariance[index] = value
    end
end

_docrime_pair_width(device) = 1
@inline _docrime_pair(::Val{1}, symmetric, largest, partner) = (symmetric, largest, partner)

# Each lane visits columns in increasing order. Combine lane winners before
# the row reduction in _docrime_conditioning. Ties use the lowest index.
@kernel function _docrime_pairs!(pairs, status, normalized, original, width::Val{W}) where {W}
    index = @index(Global, Linear)
    row = cld(index, W)
    lane = mod1(index, W)
    if @inbounds iszero(status[1])
        symmetric = true
        largest = 0.0f0
        partner = 0
        a = @inbounds normalized[row, row]
        @inbounds for column in (row + lane):W:size(normalized, 2)
            symmetric &= original[row, column] == original[column, row]
            b = normalized[column, column]
            if a > 0 && b > 0
                value = (abs(normalized[row, column]) / sqrt(a)) / sqrt(b)
                if value > largest
                    largest, partner = value, column
                end
            end
        end
        pair = _docrime_pair(width, symmetric, largest, partner)
        if lane == 1
            @inbounds pairs[row] = pair
        end
    end
end

@inline _docrime_extrema(::Val{1}, low, high, first) = (low, high, first)

@inline function _docrime_conditioning(
    pairs, normalized, count, criteria, failures, lane, width::Val{W},
) where {W}
    T = eltype(normalized)
    zero_value = zero(T)
    rows = size(normalized, 1)
    minimum_variance = T(Inf)
    maximum_variance = T(-Inf)
    insufficient = rows + 1
    symmetric = true
    maximum_correlation = zero_value
    maximum_row = 0
    @inbounds for row in lane:W:rows
        valid, correlation, _ = pairs[row]
        symmetric &= valid
        variance = normalized[row, row]
        minimum_variance = min(minimum_variance, variance)
        maximum_variance = max(maximum_variance, variance)
        if variance < criteria.minimum_corrector_variance
            insufficient = min(insufficient, row)
        end
        if correlation > maximum_correlation
            maximum_correlation, maximum_row = correlation, row
        end
    end
    minimum_variance, maximum_variance, insufficient =
        _docrime_extrema(width, minimum_variance, maximum_variance, insufficient)
    symmetric, maximum_correlation, maximum_row =
        _docrime_pair(width, symmetric, maximum_correlation, maximum_row)
    symmetric || return failures[1]
    if count < 2
        return DocrimeInteractionMatrixDiagnostics(
            DocrimeInteractionMatrixInsufficientSamples, Int(count),
            zero_value, zero_value, zero_value, zero_value, 0, 0)
    end
    _docrime_count_representable(count - one(count)) || return failures[2]

    if insufficient <= rows
        return DocrimeInteractionMatrixDiagnostics(
            DocrimeInteractionMatrixInsufficientCorrectorVariance, Int(count),
            minimum_variance, maximum_variance, zero_value, zero_value, insufficient, 0)
    end

    isfinite(maximum_correlation) || return failures[4]
    if maximum_correlation > criteria.maximum_absolute_corrector_correlation
        maximum_column = @inbounds pairs[maximum_row][3]
        return DocrimeInteractionMatrixDiagnostics(
            DocrimeInteractionMatrixExcessiveCorrectorCorrelation, Int(count),
            minimum_variance, maximum_variance, maximum_correlation, zero_value,
            maximum_row, maximum_column)
    end

    return DocrimeInteractionMatrixDiagnostics(
        DocrimeInteractionMatrixValid, Int(count), minimum_variance, maximum_variance,
        maximum_correlation, one(T), 0, 0)
end

@inline function _docrime_pivot(report, coefficient, row, criteria, failure)
    isfinite(coefficient) || return failure
    if coefficient <= 0
        code = DocrimeInteractionMatrixNonPositiveDefinite
        minimum_pivot = 0f0
    else
        ratio = coefficient / report.maximum_corrector_variance
        isfinite(ratio) || return failure
        minimum_pivot = min(report.minimum_factorization_pivot_ratio, ratio)
        code = ratio < criteria.minimum_factorization_pivot_ratio ?
            DocrimeInteractionMatrixInsufficientFactorizationPivot : DocrimeInteractionMatrixValid
    end
    return DocrimeInteractionMatrixDiagnostics(code, report.sample_count,
        report.minimum_corrector_variance, report.maximum_corrector_variance,
        report.maximum_absolute_corrector_correlation, minimum_pivot,
        code === DocrimeInteractionMatrixValid ? 0 : row, 0)
end

const DOCRIME_PANEL = 16

# Zero keeps the unblocked factorization on other backends.
_docrime_panel_width(device) = 0

# Append the completed panel's terms to every remaining lower-triangle
# dot product in order. Subtract from covariance only once, at the pivot.
@kernel function _docrime_update!(factor, diagnostics, status, base, width::Val{W}) where {W}
    index = @index(Global, Linear)
    n = size(factor, 1)
    row = base + (index - 1) % (n - base + 1)
    column = base + (index - 1) ÷ (n - base + 1)
    @inbounds if row >= column && iszero(status[1]) &&
            diagnostics[1].status === DocrimeInteractionMatrixValid
        total = base == DOCRIME_PANEL + 1 ? 0.0f0 : factor[row, column]
        for k in (base - DOCRIME_PANEL):(base - 1)
            total += _docrime_multiply(width, factor[row, k], factor[column, k])
        end
        factor[row, column] = total
    end
end

# The entire warp participates in the reduction before its first lane
# commits the disposition. Other backends use a single lane.
@kernel function _docrime_summary!(
    diagnostics, status, covariance, pairs, count, criteria, failures, width::Val{W},
) where {W}
    lane = @index(Local, Linear)
    @inbounds if iszero(status[1])
        result = _docrime_conditioning(
            pairs, covariance, count[1], criteria, failures, Int(lane), width,
        )
        if lane == 1
            if result isa Int32
                status[1] = result
            else
                diagnostics[1] = result
            end
        end
    end
end

# The pivot owner keeps the running diagnostics until the panel ends.
# All active lanes see the same zero diagonal if a pivot fails.
@kernel function _docrime_factor!(
    diagnostics, status, factor, covariance, criteria, failure, base, last_column,
    panel::Val{LocalPanel}, width::Val{W},
) where {LocalPanel,W}
    lane = @index(Local, Linear)
    tile = @localmem Float32 (
        LocalPanel ? VALIDATION_WORKGROUP_SIZE : 1, LocalPanel ? DOCRIME_PANEL : 1,
    )
    inputs = @localmem Float32 (
        LocalPanel ? VALIDATION_WORKGROUP_SIZE : 1, LocalPanel ? DOCRIME_PANEL : 1,
    )
    valid = @inbounds iszero(status[1])
    if valid
        report = @inbounds diagnostics[1]
    end
    active = valid && report.status === DocrimeInteractionMatrixValid
    if active && LocalPanel
        row = base + Int(lane) - 1
        @inbounds for column in base:last_column
            if column <= row <= size(factor, 1)
                j = column - base + 1
                inputs[lane, j] = covariance[row, column]
                tile[lane, j] = base == 1 ? 0.0f0 : factor[row, column]
            end
        end
    end
    @synchronize
    for column in base:last_column
        if active
            @inbounds for row in (column + Int(lane) - 1):VALIDATION_WORKGROUP_SIZE:size(factor, 1)
                i, j = row - base + 1, column - base + 1
                if LocalPanel
                    total = tile[i, j]
                    for k in 1:(j - 1)
                        total += _docrime_multiply(width, tile[i, k], tile[j, k])
                    end
                    coefficient = inputs[i, j] - total
                else
                    total = base == 1 ? 0.0f0 : factor[row, column]
                    for k in base:(column - 1)
                        total += _docrime_multiply(width, factor[row, k], factor[column, k])
                    end
                    coefficient = covariance[row, column] - total
                end
                if row == column
                    pivot = _docrime_pivot(
                        report, coefficient, column, criteria, failure,
                    )
                    if pivot isa Int32
                        status[1] = pivot
                        coefficient = 0.0f0
                    else
                        report = pivot
                        coefficient = pivot.status === DocrimeInteractionMatrixValid ?
                            sqrt(coefficient) : 0.0f0
                    end
                end
                if LocalPanel
                    tile[i, j] = coefficient
                    row == column && (factor[row, column] = coefficient)
                else
                    factor[row, column] = coefficient
                end
            end
        end
        @synchronize
        if active
            # A valid diagonal is strictly positive. Zero broadcasts a failed
            # pivot before any lane divides or uses the next column.
            j = column - base + 1
            diagonal = @inbounds LocalPanel ? tile[j, j] : factor[column, column]
            active = !iszero(diagonal)
            if active
                @inbounds for row in (column + Int(lane)):VALIDATION_WORKGROUP_SIZE:size(factor, 1)
                    if LocalPanel
                        value = tile[row - base + 1, j] / diagonal
                        tile[row - base + 1, j] = value
                        factor[row, column] = value
                    else
                        factor[row, column] /= diagonal
                    end
                end
            end
        end
        @synchronize
    end
    if lane == 1 && valid
        @inbounds diagnostics[1] = report
    end
end

const DOCRIME_ROW_CAPACITY = 512
_docrime_solve_width(device, columns) = 1
@inline _docrime_term(::Val{1}, term, source) = term
@inline _docrime_barrier(::Val{1}) = nothing
@inline _docrime_multiply(::Val{1}, a, b) = a * b

# Each lane advances one equation through the solved prefix. Broadcast
# each new quotient within the panel before advancing to the next one.
# Width one uses the same ordering on scalar backends.
@inline function _docrime_forward!(
    solution, factor, cross, measurement, normalization, response_scale, lane, width::Val{W},
) where {W}
    n = size(factor, 1)
    @inbounds for base in 1:W:n
        row = base + lane - 1
        value = 0.0f0
        if row <= n
            value = cross[measurement, row] * normalization * response_scale
            for block in 1:W:(base - 1)
                for offset in 0:(W - 1)
                    column = block + offset
                    value -= _docrime_multiply(width, factor[row, column], solution[column])
                end
            end
        end
        diagonal = row <= n ? factor[row, row] : 1.0f0
        for source in 1:min(W, n - base + 1)
            column = base + source - 1
            coefficient = lane > source && row <= n ? factor[row, column] : 0.0f0
            if source == lane
                value /= diagonal
            end
            x = _docrime_term(width, value, Int32(source))
            if lane > source && row <= n
                value -= _docrime_multiply(width, coefficient, x)
            end
        end
        row <= n && (solution[row] = value)
        _docrime_barrier(width)
    end
    return nothing
end

@inline function _docrime_product(solution, factor, row, column)
    @inbounds return column <= size(factor, 1) ? factor[column, row] * solution[column] : 0.0f0
end

@inline function _docrime_subtract(value, term, width::Val{W}) where {W}
    for source in Int32(1):Int32(W)
        value -= _docrime_term(width, term, source)
    end
    return value
end

# Back substitution depends on the next coordinate. Load four groups of
# products together, then subtract in coordinate order. Keep scalar loads
# for width one and let inactive lanes contribute zero in the last group.
@inline function _docrime_backward(solution, factor, row, value, lane, width::Val{W}) where {W}
    n = size(factor, 1)
    diagonal = @inbounds factor[row, row]
    stride = W == 1 ? 1 : 4W
    @inbounds for base in (row + 1):stride:n
        column = base + lane - 1
        if W == 1
            value -= factor[column, row] * solution[column]
        else
            a = _docrime_product(solution, factor, row, column)
            b = _docrime_product(solution, factor, row, column + W)
            c = _docrime_product(solution, factor, row, column + 2W)
            d = _docrime_product(solution, factor, row, column + 3W)
            value = _docrime_subtract(value, a, width)
            base + W <= n && (value = _docrime_subtract(value, b, width))
            base + 2W <= n && (value = _docrime_subtract(value, c, width))
            base + 3W <= n && (value = _docrime_subtract(value, d, width))
        end
    end
    return value / diagonal
end

@kernel function _docrime_interaction_solve!(
    staged, status, diagnostics, factor, cross, response_scale, width::Val{W},
) where {W}
    index = @index(Global, Linear)
    scratch = @localmem Float32 (DOCRIME_ROW_CAPACITY,)
    measurement = cld(index, W)
    lane = mod1(index, W)
    if @inbounds iszero(status[1])
        @inbounds report = diagnostics[1]
        columns = size(staged, 2)
        if report.status === DocrimeInteractionMatrixValid
            # A warp shares a contiguous solution row. The scalar path
            # works directly in its own row of the staging matrix.
            solution = W == 1 ? view(staged, measurement, :) : scratch
            normalization = inv(Float32(report.sample_count - 1))
            _docrime_forward!(
                solution, factor, cross, measurement, normalization, response_scale, lane, width,
            )
            @inbounds for row in columns:-1:1
                value = lane == 1 ? solution[row] : 0.0f0
                x = _docrime_backward(solution, factor, row, value, lane, width)
                lane == 1 && (solution[row] = x)
                _docrime_barrier(width)
            end
            if W > 1
                @inbounds for column in lane:W:columns
                    staged[measurement, column] = solution[column]
                end
            end
        elseif lane == 1
            @inbounds for column in 1:columns
                staged[measurement, column] = 0.0f0
            end
        end
    end
end

@kernel function _publish_docrime_interaction_diagnostics!(
    result, coordinates, sample_count, variance, correlation, pivot, status, diagnostics,
)
    index = @index(Global, Linear)
    if index == 1 && @inbounds(iszero(status[1]))
        @inbounds begin
            report = diagnostics[1]
            result[1] = UInt8(report.status)
            coordinates[1], coordinates[2] = FilterGraphAlgorithms._docrime_status_coordinates(report)
            sample_count[1] = UInt64(report.sample_count)
            variance[1] = report.minimum_corrector_variance
            variance[2] = report.maximum_corrector_variance
            correlation[1] = report.maximum_absolute_corrector_correlation
            pivot[1] = report.minimum_factorization_pivot_ratio
        end
    end
end

capture_support(::Type{<:DocrimeInteractionMatrix}, ::DeviceType) = SupportsCapture()

function prepare_capture(
    ::CompleteTransition, device::DeviceType,
    prepared::PreparedAlgorithm{<:DocrimeInteractionMatrix},
    outputs::Tuple, inputs::Tuple, status, node::Int32, workgroups=nothing,
)
    backend = _calibration_bind(device, prepared, outputs, inputs, status)
    cross, corrector, count = inputs
    matrix = first(outputs)
    staged = similar(matrix)
    covariance = similar(corrector)
    factor = similar(corrector)
    pairs = similar(status, Tuple{Bool,Float32,Int}, size(corrector, 1))
    diagnostics = similar(status, DocrimeInteractionMatrixDiagnostics{Float32}, 1)
    plan = prepared.plan.calibration_plan
    failures = _calibration_failures(node, DocrimeInteractionMatrixNonFiniteCrossCovariance,
        DocrimeInteractionMatrixNonFiniteCorrectorCovariance,
        DocrimeInteractionMatrixNonSymmetricCorrectorCovariance,
        DocrimeInteractionMatrixSampleCountNotRepresentable,
        DocrimeInteractionMatrixSampleCountOutOfRange,
        DocrimeInteractionMatrixNonFiniteNormalization, DocrimeInteractionMatrixNonFiniteCorrelation,
        DocrimeInteractionMatrixNonFiniteFactorization, DocrimeInteractionMatrixNonFiniteSolve)
    cross_failure, corrector_failure, symmetry_failure, inexact_failure, range_failure,
        normalization_failure, correlation_failure, factor_failure, solve_failure = map(first, failures)
    conditioning_codes = (symmetry_failure, inexact_failure, normalization_failure,
        correlation_failure)
    validate = _validate_projection_values!(backend, VALIDATION_WORKGROUP_SIZE)
    publish = _identity_projection!(backend, PROJECTION_WORKGROUP_SIZE)
    check_range! = _docrime_interaction_check_range!(backend, 1)
    normalize! = _docrime_interaction_normalize!(backend, PROJECTION_WORKGROUP_SIZE)
    pair_width = _docrime_pair_width(device)
    scan! = _docrime_pairs!(backend, PROJECTION_WORKGROUP_SIZE)
    panel_width = _docrime_panel_width(device)
    update! = _docrime_update!(backend, VALIDATION_WORKGROUP_SIZE)
    summary! = _docrime_summary!(backend, pair_width)
    factor! = _docrime_factor!(backend, VALIDATION_WORKGROUP_SIZE)
    width = _docrime_solve_width(device, size(staged, 2))
    solve! = _docrime_interaction_solve!(backend, width == 1 ? PROJECTION_WORKGROUP_SIZE : width)
    diagnostics! = _publish_docrime_interaction_diagnostics!(backend, 1)
    enqueue = function ()
        check_range!(status, count, range_failure; ndrange=1)
        _calibration_validate!(validate, status, cross, cross_failure)
        _calibration_validate!(validate, status, corrector, corrector_failure)
        normalize!(covariance, status, corrector, count; ndrange=length(corrector))
        scan!(pairs, status, covariance, corrector, Val(pair_width);
            ndrange=pair_width * length(pairs))
        summary!(diagnostics, status, covariance, pairs, count, plan.criteria,
            conditioning_codes, Val(pair_width); ndrange=pair_width)
        n = size(factor, 1)
        step = iszero(panel_width) ? n : panel_width
        for base in 1:step:n
            stop = min(base + step - 1, n)
            if base > 1
                update!(factor, diagnostics, status, base, Val(pair_width);
                    ndrange=(n - base + 1)^2)
            end
            small = panel_width == DOCRIME_PANEL && n - base + 1 <= VALIDATION_WORKGROUP_SIZE
            factor!(diagnostics, status, factor, covariance, plan.criteria,
                factor_failure, base, stop, Val(small), Val(pair_width);
                ndrange=VALIDATION_WORKGROUP_SIZE)
        end
        solve!(staged, status, diagnostics, factor, cross, plan.response_scale, Val(width);
            ndrange=width * size(staged, 1))
        _calibration_validate!(validate, status, staged, solve_failure)
        _calibration_publish!(publish, status, matrix, staged)
        diagnostics!(Base.tail(outputs)..., status, diagnostics; ndrange=1)
        return nothing
    end
    return CalibrationTransition(enqueue, () -> nothing, failures)
end
