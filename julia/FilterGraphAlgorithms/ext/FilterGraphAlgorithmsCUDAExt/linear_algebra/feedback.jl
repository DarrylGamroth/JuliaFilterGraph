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
