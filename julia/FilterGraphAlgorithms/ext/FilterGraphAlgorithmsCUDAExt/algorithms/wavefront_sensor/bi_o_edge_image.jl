# A single block votes on all pixels before lane one can change the status.
@kernel function _cuda_validate_bi_o_edge_image!(
    status, frame_signature, signature, mismatch_failure, image, rows, columns, input_failure,
)
    lane = @index(Local, Linear)
    @uniform active = @inbounds iszero(status[1])
    @uniform matches = @inbounds frame_signature[1] == signature
    valid = !active || !matches || _finite_bi_o_edge_lane(image, rows, columns, lane)
    finite = CUDA.sync_threads_and(valid)
    if lane == 1 && active && (!matches || !finite)
        @inbounds status[1] = matches ? input_failure : mismatch_failure
    end
end

_bi_o_edge_validation(::CUDA.CuDevice, backend) =
    _cuda_validate_bi_o_edge_image!(backend, BI_O_EDGE_IMAGE_NORMALIZATION_LANES)
