using CUDA, FilterGraphAlgorithms, FilterGraphs, Test
import FilterGraphAlgorithms: process!, reset!
import FilterGraphs: gpu_progressive_counters, output_metadata

CUDA.functional() || error("CUDA hardware is required for progressive dense reconstruction tests")
CUDA.allowscalar(false)

const PROGRESSIVE_DENSE_EXPOSURE_GRAPH = """
filter.graph = {
    nodes = [{ type=ndarray name=reconstruct label=incremental-dense-reconstructor-f32
        config={measurement_count=4 measurement_block_capacity=2
            blocks_per_sample=2 reconstructed_count=4 initial_reconstructor=null
            measurements_schema=org.example.ao.measurement-block/1
            column_indices_schema=org.example.ao.reconstructor-column-indices/1
            measurement_count_schema=org.example.ao.measurement-block-count/1
            reconstructed_schema=$CONTROLLER_RESIDUAL_ERROR_V1
            reconstructor_schema=$PWFS_RECONSTRUCTOR_V1} }]
    inputs=["reconstruct:measurements" "reconstruct:columns" "reconstruct:count"
        "reconstruct:reconstructor"]
    outputs=["reconstruct:reconstructed"]
}
"""

exposure_block(measurements, columns, count=2) =
    (; measurements=Float32[measurements...], columns=UInt32[columns...], count=UInt32[count])

@testset "CUDA progressive dense exposure admission" begin
    mktemp() do path, io
        write(io, PROGRESSIVE_DENSE_EXPOSURE_GRAPH)
        flush(io)
        algorithms = (IncrementalDenseReconstructorF32,)
        cpu = prepare_graph(path; algorithms)
        gpu = prepare_gpu_progressive_graph(path, CUDA.device(); algorithms)
        try
            matrix = reshape(Float32.(1:16), 4, 4)
            for graph in (cpu, gpu)
                replace_parameters!(graph, :reconstructor => matrix)
                reset!(graph)
            end
            expected = Float32[28, 32, 36, 40]
            cpu_output = (reconstructed=fill(-1f0, 4),)
            gpu_output = (reconstructed=fill(-1f0, 4),)
            executor = only(gpu.graph.nodes).prepared.workspace.executor
            counters() = gpu_progressive_counters(gpu)[:reconstruct]

            domain = ntuple(_ -> UInt8(5), 16)
            acquisition = SampleAcquisitionIdentity(domain, 3, 81)
            other_acquisition = SampleAcquisitionIdentity(domain, 4, 81)
            initial = SampleMetadata(100; acquisition_identity=acquisition,
                timestamp_nanoseconds=700, trigger_state=SAMPLE_TRIGGER_HIGH,
                chopped_image_kind=ChoppedImageFringed, exposure_duration_nanoseconds=90,
                exposure_start=SampleExposureStart(600; clock=SAMPLE_CLOCK_MODEL),
                reference_timestamp=SampleReferenceTimestamp(590; clock=SAMPLE_CLOCK_TAI,
                    duration_nanoseconds=10))
            terminal = SampleMetadata(initial; offset=2,
                timestamp_nanoseconds=789, terminal=true)
            first = exposure_block((1, 1), (0, 1))
            second = exposure_block((1, 1), (2, 3))

            function check(block, sample; publish=false, discontinuity=false)
                cpu_previous = copy(cpu_output.reconstructed)
                gpu_previous = copy(gpu_output.reconstructed)
                metadata = (measurements=sample, columns=nothing, count=nothing)
                retained = output_metadata(cpu)
                cpu_result = process!(cpu_output, cpu, block, metadata)
                gpu_result = process!(gpu_output, gpu, block, metadata)
                @test cpu_result === (reconstructed=publish,)
                @test gpu_result === cpu_result
                @test output_metadata(gpu) === output_metadata(cpu)
                if publish
                    @test cpu_output.reconstructed == expected
                    @test gpu_output == cpu_output
                    @test output_metadata(cpu).reconstructed ===
                        SampleMetadata(sample; offset=0, terminal=true, discontinuity)
                else
                    @test cpu_output.reconstructed == cpu_previous
                    @test gpu_output.reconstructed == gpu_previous
                    @test output_metadata(cpu) === retained
                end
            end

            @testset "publication sequence advances within one acquisition" begin
                before = counters()
                check(first, initial)
                @test executor.pending
                check(exposure_block((NaN, NaN), (9, 9), 0),
                    SampleMetadata(initial; sequence=101, offset=1))
                @test executor.pending
                check(second, SampleMetadata(terminal; sequence=102); publish=true)
                after = counters()
                @test after.block_submissions == before.block_submissions + 2
                @test after.terminal_waits == before.terminal_waits + 1
                @test after.fallback_frames == before.fallback_frames
            end

            @testset "unchanged publication sequence cannot join different acquisitions" begin
                check(first, initial)
                check(second, SampleMetadata(terminal; acquisition_identity=other_acquisition))
                @test !executor.pending
                check(first, SampleMetadata(initial; acquisition_identity=other_acquisition))
                check(second, SampleMetadata(terminal; acquisition_identity=other_acquisition);
                    publish=true, discontinuity=true)
            end

            @testset "offset zero supersedes pending work" begin
                check(exposure_block((9, 8), (0, 1)), initial)
                @test executor.pending
                check(first, SampleMetadata(initial; acquisition_identity=other_acquisition))
                check(second, SampleMetadata(terminal; acquisition_identity=other_acquisition);
                    publish=true, discontinuity=true)
            end

            @testset "sequence-only admission" begin
                start = SampleMetadata(initial; acquisition_identity=nothing)
                finish = SampleMetadata(terminal; acquisition_identity=nothing)
                check(first, start)
                check(second, finish; publish=true)
                check(first, start)
                check(second, SampleMetadata(finish; sequence=101))
                @test !executor.pending
                check(first, SampleMetadata(start; sequence=101))
                check(second, SampleMetadata(finish; sequence=101);
                    publish=true, discontinuity=true)
            end

            @testset "corrupted and discontinuous continuations" begin
                for interruption in (SampleMetadata(terminal; corrupted=true),
                                     SampleMetadata(terminal; discontinuity=true))
                    check(first, initial)
                    check(second, interruption)
                    @test !executor.pending
                    check(first, initial)
                    check(second, terminal; publish=true, discontinuity=true)
                end
            end

            @testset "reset drains partial work and permits replay of the same acquisition" begin
                check(exposure_block((9, 8), (0, 1)), initial)
                @test executor.pending
                previous = output_metadata(cpu)
                reset!(gpu)
                reset!(cpu)
                @test !executor.pending
                @test output_metadata(gpu) === output_metadata(cpu) === previous
                check(first, initial)
                finish = SampleMetadata(terminal; sequence=101)
                check(second, finish; publish=true)

                check(exposure_block((9, 8), (0, 1)), initial)
                @test executor.pending
                reset!(gpu)
                reset!(cpu)
                check(second, finish)
                @test !executor.pending
                check(first, initial)
                check(second, finish; publish=true, discontinuity=true)
            end

            @testset "serial fallback replays submitted blocks across publication changes" begin
                before = counters()
                check(exposure_block((1, NaN), (0, 9), 1), initial)
                check(exposure_block((1, NaN), (1, 9), 1),
                    SampleMetadata(initial; sequence=101, offset=1))
                check(exposure_block((1, NaN), (2, 9), 1),
                    SampleMetadata(initial; sequence=102, offset=2))
                @test !executor.pending
                check(exposure_block((1, NaN), (3, 9), 1),
                    SampleMetadata(terminal; sequence=103, offset=3); publish=true)
                after = counters()
                @test after.block_submissions == before.block_submissions + 2
                @test after.terminal_waits == before.terminal_waits
                @test after.fallback_frames == before.fallback_frames + 1
            end
        finally
            close(gpu)
        end
    end
end
