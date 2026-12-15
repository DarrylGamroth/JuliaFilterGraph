# One warp per row, with the same strided FP64 FMAs and 16 → 1 tree
# as the portable projection. Validate after rounding at the FP32 port.
@kernel function _warp_feedback!(output, status, matrix, input, failure)
    lane = @index(Local, Linear)
    row = @index(Group, Linear)
    active = CUDA.sync_threads_and(lane != 1 || _candidate_active(status, failure))
    if active
        value = 0.0
        column = Int(lane)
        # Load four independent pairs before the dependent FMAs, retaining
        # the lane's original column order and separately handling the tail.
        while column + 96 <= length(input)
            Base.Cartesian.@nexprs 4 k -> w_k = @inbounds matrix[column + 32 * (k - 1), row]
            Base.Cartesian.@nexprs 4 k -> x_k = @inbounds input[column + 32 * (k - 1)]
            Base.Cartesian.@nexprs 4 k -> value = fma(Float64(w_k), Float64(x_k), value)
            column += 128
        end
        while column <= length(input)
            @inbounds value = fma(Float64(matrix[column, row]), Float64(input[column]), value)
            column += 32
        end
        for delta in (16, 8, 4, 2, 1)
            value += CUDA.shfl_down_sync(CUDA.FULL_MASK, value, delta)
        end
        if lane == 1
            rounded = Float32(value)
            @inbounds output[row] = rounded
            _check_candidate!(status, failure, rounded)
        end
    end
end

function _enqueue_dense_vector_reconstruction!(
        projection::KAProjection{L,M,Val{32},Val{Float64}},
        c::DenseVectorReconstruction{_FiniteInput}) where {L,M}
    # Graph-proven inputs allow a failed row to stop other candidate rows.
    # Direct adapters retain a complete projection before validation.
    failure = _candidate_failure_code(c.frame_status, c.output_failure,
        c.input, c.output, projection.matrix)
    isnothing(failure) && return _enqueue_validated_projection!(projection, c)
    launch! = _warp_feedback!(KernelAbstractions.get_backend(c.output), 32)
    launch!(c.output, c.frame_status, projection.matrix, c.input, failure;
        ndrange=32 * length(c.output))
    return nothing
end

# Keep the same adapter and validation bindings when a fused kernel wins.
struct TileFeedback{K}
    kernel::K
end

function _enqueue_dense_vector_reconstruction!(
    projection::TileFeedback, captured::DenseVectorReconstruction,
)
    projection.kernel(captured.output, captured.input, captured.reconstructor,
        captured.frame_status, captured.input_failure, captured.output_failure;
        blocks=length(captured.output))
    return nothing
end

function _feedback_adapter(c, kernel, x, w, y, status)
    project = if isnothing(kernel)
        KAProjection(c.reconstruct.launch!, w, Val(32), Val(Float64))
    else
        TileFeedback(kernel)
    end
    return DenseVectorReconstruction(c.validate_input!, project, c.validate_output!,
        y, status, w, x, c.input_failure, c.output_failure)
end

function _finalize_reconstruction(
    ::CUDA.CuDevice, ::FilterGraphAlgorithms._WideVectorProjection, c,
)
    # Two-axis products have a different rounding contract. cuTile is opt-in.
    length(c.input) == 2 && return c
    ext = Base.get_extension(FilterGraphAlgorithms, :FilterGraphAlgorithmsCuTileExt)
    isnothing(ext) && return c
    return ext.tune_feedback(c, _feedback_adapter)
end
