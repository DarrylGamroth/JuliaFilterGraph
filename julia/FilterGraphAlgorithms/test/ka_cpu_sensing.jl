# The native backend selects these adapter specializations. Request the
# portable ordered centroid, with no vendor approximation or graph capture.
_require_cog_workgroup(::TestDevice) = nothing
function prepare_capture(::CompleteTransition, device::TestDevice,
        p::PreparedAlgorithm{CenterOfGravityF32}, outputs::Tuple, inputs::Tuple, status, ::Int32)
    return _prepare_center_of_gravity(device, p, outputs, inputs, status; ordered=true)
end

function prepare_capture(::CompleteTransition, device::TestDevice,
        p::PreparedAlgorithm{<:Union{PixelSelectionF32,PixelValidityF32}},
        outputs::Tuple, inputs::Tuple, status, ::Int32)
    return _prepare_pixel_capture(device, p, outputs, inputs, status)
end

function prepare_capture(::CompleteTransition, device::TestDevice,
        p::PreparedAlgorithm{ChoppedImageDifferenceF32}, outputs::Tuple, inputs::Tuple, status, ::Int32)
    return _prepare_chopped_capture(device, p, outputs, inputs, status)
end

function prepare_capture(::CompleteTransition, device::TestDevice,
        p::PreparedAlgorithm{ValidityGatedClosedLoopIntegratorF32},
        outputs::Tuple, inputs::Tuple, status, node::Int32)
    return _prepare_composition_integrator(device, p, outputs, inputs, status, node)
end

include("gpu/device_catalog_regression.jl")
include("gpu/curvature_paired_signal_capture.jl")
@testset "Portable sensing and controller adapters" begin
    DeviceCatalogRegression.run_catalog_regression_tests(
        TEST_DEVICE, copy, synchronize_cpu, identity)
    run_curvature_paired_signal_capture_tests(
        TEST_DEVICE, copy, fill, zeros, synchronize_cpu)
end

@testset "SCC residual handles missing and invalid pairs" begin
    cpu = prepare_algorithm(SccPixelResidualF32, SccPixelResidualF32Configuration(
        pixel_count=3, mask=Bool[true, false, true],
        initial_reference_image=Float32[1, 10, -1], minimum_valid_fraction=0.5f0))
    valid = Bool[true, false, true]
    complete = UInt8[UInt8(ChoppedImageComplete)]
    DeviceCatalogRegression.check_catalog_adapter(TEST_DEVICE, copy, synchronize_cpu, identity,
        SccPixelResidualF32, cpu, (
            (Float32[5, 6, 7], valid, complete),
            (Float32[NaN, 0, 7], valid, complete),
            (Float32[3, 2, 1], Bool[false, false, false], complete),
            (Float32[5, 6, 7], valid, UInt8[UInt8(ChoppedImagePriming)]),
            (Float32[6, 7, 8], valid, complete)))
end
