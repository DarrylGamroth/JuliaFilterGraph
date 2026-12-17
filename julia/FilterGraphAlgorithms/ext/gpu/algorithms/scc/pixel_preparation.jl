@kernel function _select_and_chop_pixels!(difference, validity, pair_status, history,
        history_validity, pixels, pixel_validity, image, indices, flags, status)
    i = @index(Global, Linear)
    @inbounds if iszero(status[1])
        current = image[indices[i]]
        valid = isfinite(current)
        isnothing(pixels) || (pixels[i] = current)
        isnothing(pixel_validity) || (pixel_validity[i] = valid)
        _store_chopped_pixel!(i, difference, validity, pair_status, history,
            history_validity, current, valid, flags)
    end
end

# The earlier nodes still participate in metadata and publication. Only the
# graph owner can prove that their intermediate values have no other reader.
struct FusedSccPixelPreparation end
enqueue!(::FusedSccPixelPreparation) = nothing
preflight(::FusedSccPixelPreparation) = nothing
complete!(::FusedSccPixelPreparation, ::Int32) = nothing
reset!(adapter::FusedSccPixelPreparation) = adapter

function _fuse_scc_pixel_preparation(selection::CapturedKernel, validity::CapturedKernel,
        chop::CapturedChoppedImage, keep_pixels=true, keep_validity=true)
    pixels, image, indices, selection_status = selection.arguments
    pixel_validity, validity_input, validity_status = validity.arguments
    difference, valid_pairs, pair_status, history, history_validity,
        chop_input, chop_validity, flags, status = chop.kernel.arguments
    pixels === validity_input === chop_input && pixel_validity === chop_validity &&
        selection_status === validity_status === status || return nothing
    selection.extent == validity.extent == chop.kernel.extent || return nothing

    # Each lane may read and write in a different order after fusion. Keep all
    # written buffers disjoint from each other and from the image gather.
    written = (pixels, pixel_validity, difference, valid_pairs, pair_status, history, history_validity)
    read_only = indices isa FullRaster ? (image, flags, status) : (image, indices, flags, status)
    for (i, output) in pairs(written)
        any(input -> _capture_arrays_overlap(output, input), read_only) && return nothing
        any(j -> _capture_arrays_overlap(output, written[j]), 1:(i-1)) && return nothing
    end

    backend = KernelAbstractions.get_backend(pixels)
    fused = CapturedKernel(_select_and_chop_pixels!(backend, 256),
        (difference, valid_pairs, pair_status, history, history_validity,
            keep_pixels ? pixels : nothing, keep_validity ? pixel_validity : nothing,
            image, indices, flags, status), selection.extent)
    return CapturedChoppedImage(fused, chop.flags, chop.plan, chop.workspace)
end

# The producer owns pair status, so only priming and complete can be written.
# History advances even when the residual subsequently rejects the pair.
@kernel function _start_valid_count!(count, extent)
    @inbounds count[1] = extent
end

@kernel function _chopped_residual!(values, validity, pair, history, known,
        image, indices, flags, status, reference, count)
    i = @index(Global, Linear)
    @inbounds if iszero(status[1])
        sample = image[indices[i]]
        delta, valid = _store_chopped_pixel!(i, nothing, nothing, pair, history, known,
            sample, isfinite(sample), flags)
        if !iszero(flags[1])
            residual = valid ? delta - reference[i] : 0f0
            valid &= isfinite(residual)
            validity[i] = valid
            values[i] = valid ? residual : 0f0
            if !valid
                KernelAbstractions.@atomic count[1] += Int32(-1)
            end
        end
    end
end

_initialize_valid_count!(start!, count, n) = start!(count, n; ndrange=1)

struct FusedSccResidual{R,S,K}
    residual::R
    start!::S
    pixels::K
end

function _fuse_chopped_residual(chop::CapturedChoppedImage, r::SccPixelResidual)
    r.selected_indices isa Base.OneTo || return nothing
    difference, validity, pair, history, known, pixels, pixel_validity,
        image, indices, flags, status = chop.kernel.arguments
    isnothing(pixels) && isnothing(pixel_validity) || return nothing
    r.difference === difference && r.difference_validity === validity &&
        r.pair_status === pair && r.frame_status === status || return nothing
    written = (r.selected_residuals, r.selected_validity, r.valid_count, pair, history, known)
    inputs = (image, flags, status, r.reference_image)
    for (i, output) in pairs(written)
        any(input -> _capture_arrays_overlap(output, input), inputs) && return nothing
        indices isa FullRaster || !_capture_arrays_overlap(output, indices) || return nothing
        any(j -> _capture_arrays_overlap(output, written[j]), 1:(i-1)) && return nothing
    end
    backend = KernelAbstractions.get_backend(image)
    kernel = CapturedKernel(_chopped_residual!(backend, 256),
        (r.selected_residuals, r.selected_validity, pair, history, known, image,
            indices, flags, status, r.reference_image, r.valid_count), chop.kernel.extent)
    skipped = CapturedChoppedImage(FusedSccPixelPreparation(), flags, chop.plan, chop.workspace)
    return skipped, FusedSccResidual(r, _start_valid_count!(backend, 1), kernel)
end

preflight(::FusedSccResidual) = nothing
reset!(adapter::FusedSccResidual) = adapter
complete!(a::FusedSccResidual, status::Int32) = complete!(a.residual, status)

function enqueue!(adapter::FusedSccResidual)
    r = adapter.residual
    n = Int32(length(r.selected_indices))
    _initialize_valid_count!(adapter.start!, r.valid_count, n)
    enqueue!(adapter.pixels)
    r.finish!(r.valid_fraction, r.valid_count, r.frame_status, n, r.minimum_valid_count,
        r.insufficient_failure, r.pair_status, r.incomplete_failure; ndrange=1)
    return nothing
end

# When the graph owner records separate chopped transitions, embed the
# admitted bits in the kernel arguments. Keep the same history and status.
function _chopped_kernel(kernel::CapturedKernel, source, flags)
    count(arg -> arg === source, kernel.arguments) == 1 ||
        throw(ArgumentError("chopped kernel does not have a unique flag input"))
    arguments = map(arg -> arg === source ? flags : arg, kernel.arguments)
    return CapturedKernel(kernel.kernel, arguments, kernel.extent)
end

_chopped_variant(adapter, source, flags) = adapter

function _chopped_variant(adapter::CapturedChoppedImage, source, flags)
    adapter.kernel isa FusedSccPixelPreparation && return adapter
    kernel = _chopped_kernel(adapter.kernel, source, flags)
    return CapturedChoppedImage(kernel, source, adapter.plan, adapter.workspace)
end

function _chopped_variant(adapter::FusedSccResidual, source, flags)
    pixels = _chopped_kernel(adapter.pixels, source, flags)
    return FusedSccResidual(adapter.residual, adapter.start!, pixels)
end
