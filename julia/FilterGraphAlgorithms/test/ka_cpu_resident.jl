# Reuse the resident fixtures with the portable kernels and the private
# test device. Executing the closure directly exercises CPU kernel dispatch.
import FilterGraphAlgorithms: capture_support, prepare_capture
const DeviceType = TestDevice
include(joinpath(GPU_SOURCE, "captured_ports.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "image", "crop_normalization.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "wavefront_sensor", "ml_llowfs.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "wavefront_sensor", "curvature_paired_signal.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "wavefront_sensor", "shack_hartmann_weighted_centroid.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "scc", "pixel_residual.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "scc", "spatial_carrier_demodulation.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "scc", "reconstruction.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "scc", "weighted_regularized_reconstruction.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "scc", "weighted_regularized_block.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "control", "frame_delay_eager.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "control", "closed_loop_integrator.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "control", "biquad_cascade.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "vector", "vector_linear_combination.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "vector", "vector_offset.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "deformable_mirror", "vdm_shape_offset.jl"))
# Mirror the device vote with a portable workgroup reduction. In particular,
# every lane must finish reading aliased inputs before any lane can publish.
struct _BlockAny end
@inline function (::_BlockAny)(failed)
    lane = KernelInterface.get_local_id().x
    votes = KernelInterface.localmemory(Bool, (VALIDATION_WORKGROUP_SIZE,))
    @inbounds votes[lane] = failed
    KernelInterface.barrier()
    rejected = false
    @inbounds for i in eachindex(votes)
        rejected |= votes[i]
    end
    KernelInterface.barrier()
    return rejected
end

include(joinpath(GPU_SOURCE, "preparation.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "scc", "composition.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "calibration", "preparation.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "image", "detector_measurements.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "image", "pixel_calibration_f32.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "statistics", "array_statistics.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "control", "complete_transition.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "control", "modal_lqg.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "vector", "exposure_mean.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "control", "pseudo_open_loop_reconstruction.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "control", "corrector_allocation.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "deformable_mirror", "pdm_command_power_limit.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "deformable_mirror", "inter_actuator_stroke_limit.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "deformable_mirror", "pdm_stroke_optimization.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "vector", "physical_offset_reference.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "optical_gain", "correction.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "optical_gain", "dither.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "optical_gain", "estimator.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "optical_gain", "update.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "scc", "correction.jl"))
include(joinpath(GPU_SOURCE, "progressive.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "image", "progressive_readout.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "wavefront_sensor", "incremental_dense_reconstruction.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "wavefront_sensor", "shack_hartmann_progressive.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "wavefront_sensor", "pyramid_progressive.jl"))
include(joinpath(GPU_SOURCE, "algorithms", "scc", "chopped_detector.jl"))

include("gpu/frame_delay_eager.jl")
include("gpu/device_detector_measurements.jl")
include("gpu/resident_statistics_llowfs_chop.jl")
include("gpu/control_algorithms.jl")
include("gpu/modal_lqg.jl")
include("gpu/exposure_mean.jl")
include("gpu/gpi2_controls.jl")
include("gpu/gpi2_vectors.jl")
include("gpu/calibration_capture.jl")
include("gpu/scc_capture.jl")
include("gpu/progressive_device.jl")

synchronize_cpu() = KernelAbstractions.synchronize(BACKEND)

@testset "Resident adapters on KA.CPU" begin
    run_frame_delay_eager_tests(TEST_DEVICE, copy)
    test_resident_detector_measurements(TEST_DEVICE, copy, synchronize_cpu, identity)
    test_resident_statistics(TEST_DEVICE, copy, synchronize_cpu, identity)
    test_resident_llowfs(TEST_DEVICE, copy, synchronize_cpu, identity)
    test_resident_llowfs_normalization(TEST_DEVICE, copy, synchronize_cpu, identity)
    test_resident_llowfs_dense(TEST_DEVICE, copy, synchronize_cpu, identity)
    test_resident_detector_chop(TEST_DEVICE, copy, synchronize_cpu)
    run_exposure_mean_device_tests(TEST_DEVICE, copy)
    run_modal_lqg_device_tests(TEST_DEVICE, copy, zeros, synchronize_cpu, identity)
    # The CPU SPIR-V target lacks UInt128. Native tests exercise the power limiter.
    run_control_algorithm_tests(TEST_DEVICE, copy, zeros, synchronize_cpu; supports_uint128=false)
    run_gpi2_control_tests(TEST_DEVICE, copy, zeros, synchronize_cpu)
    run_gpi2_vector_capture_tests(TEST_DEVICE, copy, zeros, synchronize_cpu)
    CalibrationCaptureTests.run_calibration_capture_tests(TEST_DEVICE, copy, synchronize_cpu, identity)
    _check_scc_capture(TEST_DEVICE, copy, zeros, fill, synchronize_cpu)
    ProgressiveDeviceTests.run_progressive_device_tests(TEST_DEVICE, copy; separate_memory=false)
end

include("ka_cpu_sensing.jl")
