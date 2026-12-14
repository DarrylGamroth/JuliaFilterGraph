module GpuOwnerTests

using FilterGraphAlgorithms, FilterGraphs, Test
using ..FilterGraphsTests: progressive_dense_graph_text, check_format_queries
import FilterGraphs as FG

# Exercise the real graph owners. Only the device submission and completion
# hooks are synchronous test doubles. No device is needed for these tests.
struct HostDevice end

mutable struct ReadoutBackend{M}
    block_count::Int
    metadata_sources::M
    host_outputs::@NamedTuple{reconstructed::Vector{Float32}}
    submitted::Vector{Int}
    drains::Int
    status::Int32
    faulted::Bool
end

function FG._prepare_gpu_readout_backend(graph, ::HostDevice, lanes, ports, calibration, feedback)
    readout = FG._gpu_readout_plan(graph.nodes[1].prepared.plan)
    return ReadoutBackend(readout.block_count, ports.metadata_sources,
        (reconstructed=zeros(Float32, 3),), Int[], 0, Int32(0), false)
end
FG._submit_gpu_readout!(b::ReadoutBackend, input, ordinal) = push!(b.submitted, ordinal)
FG._finish_gpu_readout!(b::ReadoutBackend) = b.status
FG._drain_gpu_readout!(b::ReadoutBackend) = (b.drains += 1)
FG._reset_gpu_readout!(b::ReadoutBackend) = empty!(b.submitted)
FG._gpu_readout_failure(::ReadoutBackend, code) =
    iszero(code) ? nothing : IncrementalDenseReconstructionNonFiniteOutput

block(value) = (var"readout-block"=value,)
example(name) = joinpath(@__DIR__, "data", "examples", name, "readout.conf")

@testset "readout publishes complete frames and recovers after loss" begin
    for (name, wfs, missing) in (
        ("pyramid", PyramidReadoutMeasurementBlockF32,
            PyramidReadoutMetadataMissing),
        ("shack-hartmann", ShackHartmannReadoutMeasurementBlockF32,
            ShackHartmannReadoutMeasurementBlockMetadataMissing),
    )
        algorithms = (wfs, IncrementalDenseReconstructorF32)
        path = example(name)
        @test_throws ArgumentError prepare_gpu_readout_graph(path, HostDevice(); algorithms, lanes=33)
        @test_throws FG.GraphConfigurationError prepare_gpu_readout_graph(path, nothing; algorithms)
        owner = prepare_gpu_readout_graph(path, HostDevice(); algorithms)
        backend = owner.backend
        check_format_queries(owner, owner.graph.input_formats, owner.graph.output_formats,
            owner.graph.parameter_formats)
        count = backend.block_count
        x = block(ones(Float32, only(owner.input_formats).shape))
        y = (reconstructed=fill(71f0, 3),)
        sample(seq, i) = block(SampleMetadata(seq, i; terminal=i == count - 1))
        function frame!(seq)
            for i in 0:(count - 2)
                @test FG.process!(y, owner, x, sample(seq, i)) == (reconstructed=false,)
            end
            return FG.process!(y, owner, x, sample(seq, count - 1))
        end
        try
            @test FG.process!(y, owner, x) === missing
            @test FG.rejection_context(owner).node == :measure
            @test FG.process!(y, owner, x, block(SampleMetadata(1, typemax(UInt32)))) ==
                (reconstructed=false,)
            @test isempty(backend.submitted)
            @test FG.process!(y, owner, x, sample(2, 0)) == (reconstructed=false,)
            # Missing ordinal 1 invalidates the whole acquisition.
            drains = backend.drains
            @test FG.process!(y, owner, x, sample(2, count - 1)) == (reconstructed=false,)
            @test backend.drains == drains + 1
            @test backend.submitted == [1]
            @test y.reconstructed == fill(71f0, 3)
            backend.host_outputs.reconstructed .= 17f0
            @test frame!(3) == (reconstructed=true,)
            @test backend.submitted == [1; 1:count]
            @test y.reconstructed == fill(17f0, 3)
            prior = FG.output_metadata(owner)
            @test prior.reconstructed == SampleMetadata(3, 0; terminal=true, discontinuity=true)
            backend.status = Int32(2 << 8) + Int32(IncrementalDenseReconstructionNonFiniteOutput)
            backend.host_outputs.reconstructed .= 18f0
            @test frame!(4) === IncrementalDenseReconstructionNonFiniteOutput
            rejection = FG.rejection_context(owner)
            @test rejection.node == :reconstruct
            @test rejection.inputs == sample(4, count - 1)
            @test FG.output_metadata(owner) == prior
            @test y.reconstructed == fill(17f0, 3)
            backend.status = 0
            @test frame!(5) == (reconstructed=true,)
            @test isnothing(FG.rejection_context(owner))
            @test FG.output_metadata(owner).reconstructed.discontinuity
            @test y.reconstructed == fill(18f0, 3)
            @test frame!(6) == (reconstructed=true,)
            @test !FG.output_metadata(owner).reconstructed.discontinuity
            saved = FG.output_metadata(owner)
            @test FG.reset!(owner) === owner
            @test isempty(backend.submitted)
            @test FG.output_metadata(owner) == saved
        finally
            close(owner)
        end
        @test_throws ArgumentError FG.output_metadata(owner)
    end
end

@testset "raw readout requires contiguous row blocks and aligned offsets" begin
    algorithms = (PyramidReadoutMeasurementBlockF32, IncrementalDenseReconstructorF32)
    calibration = FilterGraphAlgorithms.PixelCalibrationPlan(ones(Float32, 8, 4), zeros(Float32, 8, 4))
    path = example("pyramid")
    @test_throws FG.GraphConfigurationError prepare_gpu_readout_graph(
        path, HostDevice(); algorithms, calibration)
    text = replace(read(path, String), "region_lines = 4" => "region_lines = 8",
        "block_lines = 1" => "block_lines = 2", "[0 0] [7 0]" => "[0 0]",
        "[1 0] [-1 0]" => "[1 0]", "[0 1] [0 1]" => "[0 1]")
    mktemp() do file, io
        write(io, text)
        flush(io)
        owner = prepare_gpu_readout_graph(file, HostDevice(); algorithms, calibration)
        try
            @test only(owner.input_formats).shape == (2, 4)
            @test only(owner.input_formats).element_type === UInt16
            x = block(ones(UInt16, 2, 4))
            y = (reconstructed=zeros(Float32, 3),)
            @test FG.process!(y, owner, x, block(SampleMetadata(1, 1))) === PyramidReadoutOffsetOverflow
            for i in 0:3
                metadata = block(SampleMetadata(2, 2i; terminal=i == 3))
                @test FG.process!(y, owner, x, metadata) == (reconstructed=i == 3,)
            end
            @test owner.backend.submitted == collect(1:4)
        finally
            close(owner)
        end
    end
end
# Retain submitted packets until terminal completion. Replaying the prefix
# must consume the copied measurements, even after the producer reuses them.
mutable struct DenseBackend
    context::@NamedTuple{device::HostDevice}
    lanes::Int
    matrix::Matrix{Float32}
    measurement_limit::Float32
    pending::Vector{Tuple{Float32,UInt32}}
    faulted::Bool
    drains::Int
end

function FG._prepare_gpu_dense_executor(prepared, device::HostDevice, lanes)
    matrix = prepared.plan.matrix
    return DenseBackend((; device), lanes, matrix, FG._gpu_dense_measurement_limit(matrix),
        Tuple{Float32,UInt32}[], false, 0)
end
FG._drain_gpu_dense!(b::DenseBackend) = (b.drains += 1)
FG._clear_gpu_dense!(b::DenseBackend) = empty!(b.pending)
FG._gpu_dense_counters(b::DenseBackend) = (; b.measurement_limit)
function FG._submit_gpu_dense_block!(b::DenseBackend, values, columns, count)
    for i in 1:count
        push!(b.pending, (values[i], columns[i]))
    end
    return true
end
function FG._replay_gpu_dense!(out, b::DenseBackend, matrix)
    fill!(out, 0f0)
    for (value, column) in b.pending
        out .+= matrix[:, Int(column) + 1] .* value
    end
end
FG._finish_gpu_dense!(out, b::DenseBackend) = FG._replay_gpu_dense!(out, b, b.matrix)

@testset "progressive dense submission, rejection, replacement and fallback" begin
    @test FG._gpu_dense_measurement_limit(zeros(Float32, 2, 2)) == floatmax(Float32)
    mktemp() do path, io
        write(io, progressive_dense_graph_text(2, 2, 1))
        flush(io)
        algorithms = (IncrementalDenseReconstructorF32,)
        @test_throws FG.GraphConfigurationError prepare_gpu_progressive_graph(path, nothing; algorithms)
        owner = prepare_gpu_progressive_graph(path, HostDevice(); algorithms)
        check_format_queries(owner, owner.graph.input_formats, owner.graph.output_formats,
            owner.graph.parameter_formats)
        y = (reconstructed=fill(9f0, 2),)
        packet(value, column, n=1) = (measurements=Float32[value],
            columns=UInt32[column], count=UInt32[n])
        function submit(seq, input; terminal=false)
            meta = SampleMetadata(seq, Int(terminal); terminal)
            return FG.process!(y, owner, input, (measurements=meta, columns=nothing, count=nothing))
        end
        try
            matrix = Float32[1 2; 3 4]
            @test FG.replace_parameters!(owner, :reconstructor => matrix) === owner
            @test FG.process!(y, owner, packet(2, 0)) === IncrementalDenseReconstructionMetadataMissing
            @test y.reconstructed == fill(9f0, 2)
            @test FG.reset!(owner) === owner
            @test isnothing(FG.rejection_context(owner))
            first = packet(2, 0)
            @test submit(1, first) == (reconstructed=false,)
            first.measurements[1] = 20f0
            @test submit(1, packet(3, 1); terminal=true) == (reconstructed=true,)
            @test y.reconstructed == Float32[8, 18]
            prior = FG.output_metadata(owner)
            for (i, (bad, reason)) in enumerate((
                (packet(1, 0, 2), IncrementalDenseReconstructionCountOutOfRange),
                (packet(1, 2), IncrementalDenseReconstructionColumnOutOfRange),
                (packet(1, 0), IncrementalDenseReconstructionDuplicateColumn),
                (packet(Inf, 1), IncrementalDenseReconstructionNonFiniteInput),
                (packet(1, 1, 0), IncrementalDenseReconstructionIncompleteSample),
            ))
                @test submit(i + 1, packet(2, 0)) == (reconstructed=false,)
                @test submit(i + 1, bad; terminal=true) === reason
                @test FG.rejection_context(owner).node === :reconstruct
                @test FG.output_metadata(owner) == prior
                @test y.reconstructed == Float32[8, 18]
            end
            @test FG.reset!(owner) === owner
            # The second measurement exceeds the conservative bound. Reuse
            # the first packet, then either publish the finite sum or reject.
            matrix[2, 2] = floatmax(Float32) / 8
            FG.replace_parameters!(owner, :reconstructor => matrix)
            for (seq, value, result) in (
                (7, 3, (reconstructed=true,)),
                (8, 9, IncrementalDenseReconstructionNonFiniteOutput),
                (9, 3, (reconstructed=true,)),
            )
                @test submit(seq, packet(2, 0)) == (reconstructed=false,)
                @test submit(seq, packet(value, 1); terminal=true) == result
                @test y.reconstructed == Float32[8, 3 * matrix[2, 2]]
            end
            @test FG.gpu_progressive_counters(owner)[:reconstruct].fallback_frames == 3
            @test isnothing(FG.rejection_context(owner))
        finally
            close(owner)
        end
    end
end

end
