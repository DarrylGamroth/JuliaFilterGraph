using Test
using FilterGraphAlgorithms

# Julia coverage instrumentation can change allocation counts. The full
# package test suite, including allocation contracts, runs without coverage.
# Collect coverage from the scientific and integration fixtures listed here.
const TEST_FILES = (
    FilterGraphAlgorithms=(
        "catalog.jl",
        "interface.jl",
        "preparation_validation.jl",
        "ka_cpu.jl",
        "exposure_mean.jl",
        "welch_psd.jl",
        "frame_delay.jl",
        "dense_vector_reconstruction.jl",
        "incremental_dense_reconstruction.jl",
        "detector_block_order.jl",
        "detector_readout.jl",
        "process_result.jl",
        "optical_gain_estimator.jl",
        "docrime_interaction_matrix.jl",
        "ml_llowfs.jl",
        "pyramid_pupil_reconstruction.jl",
        "pyramid_row_reconstruction.jl",
        "pyramid_readout_reconstruction.jl",
        "shack_hartmann_row_reconstruction.jl",
        "shack_hartmann_readout_reconstruction.jl",
        "leaky_integrator_properties.jl",
        "lowpass_design.jl",
        "pixel_validity.jl",
        "chopped_image_difference.jl",
        "scc_reconstructor_preparation.jl",
        "thin_plate_vdm_completion.jl",
        "pdm_command.jl",
        "physical_mirror_port_schemas.jl",
    ),
    FilterGraphs=(
        "captured_properties.jl",
        "captured_validation.jl",
        "gpu_progressive_fallback.jl",
        "cpu_loans.jl",
        "chopped_pixel_controller.jl",
        "cred2_fits_replay.jl",
        "external_aliases.jl",
        "pdm_command_units.jl",
        "multirate_exposure.jl",
        "scheduled_inputs.jl",
        "physical_offset_reference.jl",
        "stateful_example.jl",
    ),
    FilterGraphPipeWire=(
        "captured_properties.jl",
        "captured_worker.jl",
        "data/support/native_callback.jl",
        "composition.jl",
        "application/graph_document.jl",
        "application/diagnostic_outputs.jl",
        "../../../test/diagnostic_publisher_live.jl",
        "source_channels.jl",
        "parameter_ports.jl",
        "preparation.jl",
        "command_endpoint.jl",
        "scheduled_inputs.jl",
    ),
)

package = only(ARGS)
test_directory = joinpath(@__DIR__, "..", "..", "julia", package, "test")
@testset "$package CPU coverage fixtures" begin
    for file in getproperty(TEST_FILES, Symbol(package))
        include(joinpath(test_directory, file))
    end
end
