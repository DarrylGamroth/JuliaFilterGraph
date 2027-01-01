# Reduce eight warp totals per pupil. All 256 lanes participate, even
# when a partial pupil tile supplies no pixel to a lane.
@kernel function _cuda_pupil_flux!(out, raw, origins, region_size, status, divisor)
    lane = @index(Local, Linear)
    pupil = @index(Group, Linear)
    sums = @localmem UInt64 (8,)
    total = _pupil_partial(raw, origins, region_size, status, pupil, lane, 256, divisor)
    for stride in (16, 8, 4, 2, 1)
        total += CUDA.shfl_down_sync(CUDA.FULL_MASK, total, stride)
    end
    if (lane - 1) % 32 == 0
        @inbounds sums[(lane - 1) ÷ 32 + 1] = total
    end
    @synchronize
    if lane <= 32
        total = lane <= 8 ? (@inbounds sums[lane]) : zero(UInt64)
        for stride in (4, 2, 1)
            total += CUDA.shfl_down_sync(CUDA.FULL_MASK, total, stride)
        end
        if lane == 1 && iszero(@inbounds status[1])
            @inbounds out[pupil] = Float64(total)
        end
    end
end

_pupil_flux_kernel(::CUDA.CuDevice, backend) = (_cuda_pupil_flux!(backend, 256), 256)
