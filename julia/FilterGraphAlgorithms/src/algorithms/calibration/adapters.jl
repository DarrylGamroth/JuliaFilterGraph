"""Translate calibration products and numerical outcomes to the graph contract."""
module CalibrationAdapters

import AdaptiveOpticsCalibration: DOCRIME, Diagnostics, InteractionMatrices
import ..FilterGraphAlgorithms as FGA
import ..FilterGraphAlgorithms: DocrimeInteractionMatrixFailure, DocrimeInteractionMatrixStatus,
    InteractionMatrixStabilityStatus

function DocrimeInteractionMatrixFailure(failure::DOCRIME.InteractionMatrixFailure)
    failure === DOCRIME.NonFiniteCrossCovariance &&
        return FGA.DocrimeInteractionMatrixNonFiniteCrossCovariance
    failure === DOCRIME.NonFiniteCorrectorCovariance &&
        return FGA.DocrimeInteractionMatrixNonFiniteCorrectorCovariance
    failure === DOCRIME.NonSymmetricCorrectorCovariance &&
        return FGA.DocrimeInteractionMatrixNonSymmetricCorrectorCovariance
    failure === DOCRIME.SampleCountNotRepresentable &&
        return FGA.DocrimeInteractionMatrixSampleCountNotRepresentable
    failure === DOCRIME.SampleCountOutOfRange &&
        return FGA.DocrimeInteractionMatrixSampleCountOutOfRange
    failure === DOCRIME.NonFiniteNormalization &&
        return FGA.DocrimeInteractionMatrixNonFiniteNormalization
    failure === DOCRIME.NonFiniteCorrelation &&
        return FGA.DocrimeInteractionMatrixNonFiniteCorrelation
    failure === DOCRIME.NonFiniteFactorization &&
        return FGA.DocrimeInteractionMatrixNonFiniteFactorization
    failure === DOCRIME.NonFiniteSolve &&
        return FGA.DocrimeInteractionMatrixNonFiniteSolve
    throw(ArgumentError("unsupported AdaptiveOpticsCalibration DO-CRIME failure"))
end

function DocrimeInteractionMatrixStatus(status::DOCRIME.InteractionMatrixStatus)
    status === DOCRIME.Valid && return FGA.DocrimeInteractionMatrixValid
    status === DOCRIME.InsufficientSamples &&
        return FGA.DocrimeInteractionMatrixInsufficientSamples
    status === DOCRIME.InsufficientCorrectorVariance &&
        return FGA.DocrimeInteractionMatrixInsufficientCorrectorVariance
    status === DOCRIME.ExcessiveCorrectorCorrelation &&
        return FGA.DocrimeInteractionMatrixExcessiveCorrectorCorrelation
    status === DOCRIME.NonPositiveDefinite &&
        return FGA.DocrimeInteractionMatrixNonPositiveDefinite
    status === DOCRIME.InsufficientFactorizationPivot &&
        return FGA.DocrimeInteractionMatrixInsufficientFactorizationPivot
    throw(ArgumentError("unsupported AdaptiveOpticsCalibration DO-CRIME status"))
end

function update_diagnostics!(
    workspace::FGA.DocrimeInteractionMatrixWorkspace{T},
) where {T}
    diagnostics = workspace.calibration_workspace.diagnostics
    workspace.calibration_product.diagnostics = diagnostics
    workspace.diagnostics = FGA.DocrimeInteractionMatrixDiagnostics{T}(
        DocrimeInteractionMatrixStatus(diagnostics.status),
        diagnostics.sample_count,
        diagnostics.minimum_corrector_variance,
        diagnostics.maximum_corrector_variance,
        diagnostics.maximum_absolute_corrector_correlation,
        diagnostics.minimum_factorization_pivot_ratio,
        diagnostics.first_corrector_coordinate,
        diagnostics.second_corrector_coordinate,
    )
    return nothing
end

function InteractionMatrixStabilityStatus(
    status::Diagnostics.StabilityStatus,
)
    if status === Diagnostics.Stable
        return FGA.InteractionMatrixStabilityValid
    elseif status === Diagnostics.InsufficientColumnNorm
        return FGA.InteractionMatrixStabilityInsufficientColumnNorm
    elseif status ===
           Diagnostics.ExcessiveRelativeColumnDifference
        return FGA.InteractionMatrixStabilityExcessiveRelativeColumnDifference
    elseif status ===
           Diagnostics.ExcessiveRelativeFrobeniusDifference
        return FGA.InteractionMatrixStabilityExcessiveRelativeFrobeniusDifference
    end
    throw(ArgumentError("unexpected Calibration stability status"))
end

@inline function process_result(
    status::InteractionMatrices.StructuredInteractionMatrixStatus,
)
    if status === InteractionMatrices.StructuredValid
        return nothing
    elseif status === InteractionMatrices.StructuredNonFiniteResponse
        return FGA.StructuredNonFiniteResponse
    elseif status === InteractionMatrices.StructuredNonFiniteCalculation
        return FGA.StructuredNonFiniteCalculation
    end
    throw(
        ArgumentError(
            "AdaptiveOpticsCalibration direct structured-estimation status is unsupported by the FGA integration contract: $status",
        ),
    )
end

function FGA.reset!(workspace::FGA.DocrimeInteractionMatrixWorkspace{T}) where {T}
    product = workspace.calibration_product
    calibration_workspace = workspace.calibration_workspace
    fill!(product.matrix, zero(T))
    product.diagnostics = DOCRIME.InteractionMatrixDiagnostics{T}(
        DOCRIME.InsufficientSamples,
        0,
        zero(T),
        zero(T),
        zero(T),
        zero(T),
        0,
        0,
    )
    fill!(calibration_workspace.corrector_covariance, zero(T))
    fill!(calibration_workspace.factor, zero(T))
    fill!(calibration_workspace.staged_interaction_matrix, zero(T))
    fill!(calibration_workspace.solve_scratch, zero(T))
    calibration_workspace.diagnostics = product.diagnostics
    workspace.diagnostics = FGA._initial_docrime_diagnostics(T)
    return workspace
end

@inline function aliases_workspace(
    array::AbstractArray,
    workspace::FGA.DocrimeInteractionMatrixWorkspace,
)
    product = workspace.calibration_product
    calibration_workspace = workspace.calibration_workspace
    return Base.mightalias(array, product.matrix) ||
           Base.mightalias(array, calibration_workspace.corrector_covariance) ||
           Base.mightalias(array, calibration_workspace.factor) ||
           Base.mightalias(array, calibration_workspace.staged_interaction_matrix) ||
           Base.mightalias(array, calibration_workspace.solve_scratch)
end

function validate_workspace(
    workspace::FGA.DocrimeInteractionMatrixWorkspace,
    plan,
)
    product = workspace.calibration_product
    calibration_workspace = workspace.calibration_workspace
    correctors = plan.corrector_coordinate_count
    expected = (plan.measurement_count, correctors)
    size(product.matrix) == expected &&
        size(calibration_workspace.corrector_covariance) ==
        (correctors, correctors) &&
        size(calibration_workspace.factor) == (correctors, correctors) &&
        size(calibration_workspace.staged_interaction_matrix) == expected &&
        length(calibration_workspace.solve_scratch) == correctors || throw(
        DimensionMismatch("DO-CRIME interaction-matrix Workspace extent is invalid"),
    )
    return nothing
end

end
