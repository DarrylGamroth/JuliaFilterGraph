# Reuse the resident fixtures with the portable kernels and the private
# test device. Executing the closure directly exercises CPU kernel dispatch.
import FilterGraphAlgorithms: capture_support, prepare_capture
const DeviceType = TestDevice
include(joinpath(GPU_SOURCE, "captured_ports.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "image", "crop_normalization.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "wavefront_sensor", "ml_llowfs.jl"))
include("gpu/device_detector_measurements.jl")
include("gpu/resident_statistics_llowfs_chop.jl")

synchronize_llowfs() = KernelAbstractions.synchronize(BACKEND)
test_resident_llowfs(TEST_DEVICE, copy, synchronize_llowfs, identity)
test_resident_llowfs_normalization(TEST_DEVICE, copy, synchronize_llowfs, identity)
test_resident_llowfs_dense(TEST_DEVICE, copy, synchronize_llowfs, identity)
