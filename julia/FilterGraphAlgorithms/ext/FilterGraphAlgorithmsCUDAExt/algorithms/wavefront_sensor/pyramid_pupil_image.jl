# CUDA retains its pupil-major storage layout and native warp reduction.
# Detector indexing, certificates and state adoption are shared.
include("pyramid_pupil_mean.jl")

# Qualified internal representation: logical (4,N), dense parent (N,4).
# Only the unexported pupil→reconstructor edge opts into this layout.
const _PupilMajorPixels = PermutedDimsArray{Float32,2,(2,1),(2,1),<:CUDA.CuArray}

_can_write_pupil_order(::CUDA.CuArray{Float32,2}, ::CUDA.CuArray{Float32,1}) = true

_with_ordered_pupil_pixels(mean::_PupilMean{true}, ordered) =
    _PupilMean{true}(mean.kernel!, mean.mapping, ordered)
