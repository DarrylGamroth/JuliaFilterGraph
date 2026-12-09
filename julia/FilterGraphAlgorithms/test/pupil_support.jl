module PupilSupportTests

using FilterGraphAlgorithms
using Test

import FilterGraphAlgorithms: _configured_pupil_support_count

function pyramid_configuration(dimensions, support)
    return PyramidImageF32Configuration(
        image_size=(6, 6), pupil_size=dimensions, pupil_origins=[Int[0, 0] for _ in 1:4],
        i4q_support=support, initial_reference_signal=nothing, initial_optical_gain=nothing,
        normalization_policy="mean-valid-flux", incidence_flux=0f0,
    )
end

function bi_o_edge_configuration(dimensions, support)
    return BiOEdgeImageF32Configuration(
        image_size=(6, 6), pupil_size=dimensions, pupil_origins=[Int[0, 0] for _ in 1:4],
        bi_o_edge_support=support, initial_reference_signal=nothing, initial_optical_gain=nothing,
        normalization_policy="mean-valid-flux", incidence_flux=0f0,
        initial_calibration_signature=UInt64(0),
    )
end

function zernike_configuration(dimensions, support)
    return ZernikePupilSignalF32Configuration(
        image_size=dimensions, zernike_pupil_support=support, initial_reference_pupil_image=nothing,
        normalization_policy="mean-valid-flux", incidence_flux=0f0,
        initial_calibration_signature=UInt64(0),
    )
end

function count_allocation(values)
    dimensions = (256, 256)
    _configured_pupil_support_count(values, dimensions, :i4q_support)
    return @allocated _configured_pupil_support_count(values, dimensions, :i4q_support)
end

@testset "pupil support offsets and ownership" begin
    dimensions = (2, 3)
    origins = ntuple(_ -> (0, 0), 4)
    dense = Bool[false true true; true false false]
    strided = view(fill(false, 4, 6), 1:2:4, 1:2:6)
    strided .= dense
    reference_signal = zeros(Float32, 3, 2)
    gain = ones(Float32, 3, 2)
    reference_image = zeros(Float32, dimensions)
    for mask in (copy(dense), BitMatrix(dense), strided)
        plans = (
            PyramidImagePlan(
                dimensions, dimensions, origins, mask, reference_signal, gain, PyramidImageMeanValidFlux,
            ),
            BiOEdgeImagePlan(
                dimensions, dimensions, origins, mask, reference_signal, gain,
                BiOEdgeImageMeanValidFlux, UInt64(0),
            ),
            ZernikePupilSignalPlan(
                dimensions, mask, reference_image, ZernikePupilSignalMeanValidFlux, UInt64(0),
            ),
        )
        fill!(mask, false)
        for plan in plans
            @test plan.selected_offsets == [1, 2, 4]
            @test plan.support == dense
        end
    end
end

@testset "configured pupil support and port sizes" begin
    dimensions = (2, 3)
    differential_ports = ("signal", "reference-signal", "optical-gain")
    for (declaration, configuration, names, empty_error) in (
        (PyramidImageF32, pyramid_configuration, differential_ports,
            ArgumentError("pyramid I4Q support must be nonempty")),
        (BiOEdgeImageF32, bi_o_edge_configuration, differential_ports,
            ArgumentError("Bi-O-edge pupil support must be nonempty")),
        (ZernikePupilSignalF32, zernike_configuration, ("signal",),
            ArgumentError("Zernike pupil support must be nonempty")),
    )
        for configured in (nothing, Bool[false, true, true, false, true, false])
            prepared = prepare_algorithm(declaration, configuration(dimensions, configured))
            expected = isnothing(configured) ? (0:5) : [1, 2, 4]
            for name in names
                shape = declaration === ZernikePupilSignalF32 ? (length(expected),) : (length(expected), 2)
                @test algorithm_format(prepared, name).shape == shape
            end
            @test prepared.plan.selected_offsets == expected
            if !isnothing(configured)
                fill!(configured, false)
                @test count(prepared.plan.support) == length(expected)
            end
        end

        @test_throws DimensionMismatch prepare_algorithm(declaration, configuration(dimensions, Bool[true]))
        @test_throws empty_error prepare_algorithm(declaration, configuration(dimensions, fill(false, 6)))
        @test_throws ArgumentError prepare_algorithm(declaration, configuration((-2, -3), nothing))
        @test_throws OverflowError prepare_algorithm(declaration, configuration((typemax(Int), 2), nothing))
    end

    @test _configured_pupil_support_count(fill(false, 6), dimensions, :i4q_support) == 0
    @test count_allocation(nothing) == 0
    @test count_allocation(Bool[isodd(pixel) for pixel in 1:256^2]) == 0
end

end
