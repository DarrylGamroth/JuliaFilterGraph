module ReadoutPipeWireTests

using CUDA, FilterGraphAlgorithms, FilterGraphs, FilterGraphPipeWire, PipeWireAO, Test
const PW = FilterGraphPipeWire
const packages = joinpath(@__DIR__, "..", "..", "julia")
include(joinpath(packages, "FilterGraphPipeWire", "test", "data", "support", "native_callback.jl"))

function deliver!(owner, input, output, seq, offset; present=true, duration=10)
    terminal = offset + 1 == owner.graph.backend.block_count
    header = BufferHeader(terminal ? SPA.META_HEADER_FLAG_MARKER : 0, offset,
        seq, 0, 10seq + offset)
    source = native_callback_buffer(input; header, present, acquisition_sequence=UInt64(seq),
        exposure_duration_nanoseconds=UInt64(duration))
    target = native_callback_buffer(output)
    GC.@preserve input output source target begin
        ib = NdArrayFilterBuffers{false}(Ptr{Cvoid}(pointer(source)), UInt32(1))
        ob = NdArrayFilterBuffers{true}(Ptr{Cvoid}(pointer(target)), UInt32(1))
        PW._process_graph_buffers!(owner, nothing, ib, ob)
    end
    return iszero(native_callback_metadata_valid(target)) ? nothing : native_callback_header(target)
end

@testset "FIFO readout retires partial detector frames" begin
    for (name, wfs) in (("pyramid", PyramidReadoutMeasurementBlockF32),
            ("shack-hartmann", ShackHartmannReadoutMeasurementBlockF32))
        file = joinpath(packages, "FilterGraphs", "test", "data", "examples", name, "readout.conf")
        graph = prepare_gpu_readout_graph(file, CUDA.device();
            algorithms=(wfs, IncrementalDenseReconstructorF32))
        @test_throws ArgumentError PipeWireNode(graph; connect=false, fifo_inputs=false)
        node = PipeWireNode(graph; rate=500//1, connect=false)
        try
            owner = node.owner
            PW._prepare_owner(owner)
            input = ones(Float32, prod(only(graph.input_formats).shape))
            output = fill(77f0, prod(only(graph.output_formats).shape))
            last = graph.backend.block_count - 1
            send(seq, offset; kwargs...) = deliver!(owner, input, output, seq, offset; kwargs...)
            @test isnothing(send(1, 0))
            PW._deactivate_owner(owner)
            @test !graph.backend.pending
            PW._prepare_owner(owner)
            @test all(i -> isnothing(send(1, i)), 1:last)
            @test isnothing(send(2, 0))
            @test isnothing(send(2, 1; present=false))
            @test all(i -> isnothing(send(2, i)), 1:last)
            @test isnothing(send(3, 0))
            @test isnothing(send(3, 1; duration=11))
            @test all(==(77f0), output)
            if name == "pyramid"
                fill!(input, NaN32)
                @test all(i -> isnothing(send(4, i)), 0:last)
                @test all(==(77f0), output)
                fill!(input, 1f0)
            end
            @test all(i -> isnothing(send(5, i)), 0:(last-1))
            header = send(5, last)
            @test header.sequence == 50 + last
            @test iszero(header.offset)
            @test !iszero(header.flags & SPA.META_HEADER_FLAG_DISCONT)
            @test !iszero(header.flags & SPA.META_HEADER_FLAG_MARKER)
            @test all(isfinite, output)
            @test !graph.backend.pending
        finally
            close(node)
            close(graph)
        end
    end
end
end
