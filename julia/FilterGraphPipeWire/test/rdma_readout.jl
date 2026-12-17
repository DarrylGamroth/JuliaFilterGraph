# The backend accepts only opaque device inputs. Any host fallback fails dispatch.
struct LoanDevice end
mutable struct LoanBackend{M}
    block_count::Int
    metadata_sources::M
    submitted::Vector{Int}
    published::Vector{UInt64}
    status::Int32
    faulted::Bool
end

function FilterGraphs._prepare_gpu_readout_backend(graph, ::LoanDevice, lanes, ports,
        calibration, feedback)
    plan = FilterGraphs._gpu_readout_plan(first(graph.nodes).prepared.plan)
    return LoanBackend(plan.block_count, ports.metadata_sources, Int[], UInt64[], Int32(0), false)
end
FilterGraphs._supports_device_frame(::LoanBackend) = true
FilterGraphs._drain_gpu_readout!(::LoanBackend) = nothing
function FilterGraphs._submit_gpu_readout!(backend::LoanBackend,
        input::FilterGraphs._DeviceInput, ordinal)
    @test input.stream == 7 && !iszero(input.address)
    push!(backend.submitted, ordinal)
end
FilterGraphs._finish_gpu_readout!(backend::LoanBackend, frame::FilterGraphs._DeviceFrame) =
    backend.status
FilterGraphs._gpu_readout_failure(::LoanBackend, code) =
    iszero(code) ? nothing : FilterGraphAlgorithms.IncrementalDenseReconstructionNonFiniteOutput
function FilterGraphs._publish_device_readout!(backend::LoanBackend, frame)
    @test frame.stream == 7
    push!(backend.published, frame.outputs.reconstructed)
end

@testset "FIFO device readout only publishes accepted terminal blocks" begin
    for (name, wfs) in (("pyramid", PyramidReadoutMeasurementBlockF32),
            ("shack-hartmann", ShackHartmannReadoutMeasurementBlockF32))
        path = joinpath(@__DIR__, "data",
            "examples", name, "readout.conf")
        graph = prepare_gpu_readout_graph(path, LoanDevice();
            algorithms=(wfs, IncrementalDenseReconstructorF32))
        backend = graph.backend
        raw = ones(Float32, prod(only(graph.input_formats).shape))
        target = zeros(Float32, 3)
        pool = RDMAPool(repeat([sizeof(raw), sizeof(target)], 2))
        node = PipeWireNode(graph; device_rdma=pool, rate=1000//1, connect=false)
        try
            FilterGraphPipeWire._prepare_owner(node.owner)
            for seq in 1:3
                backend.status = seq == 2 ? Int32(2 << 8 | 1) : Int32(0)
                for i in 1:backend.block_count
                    seq == 1 && i == 2 && continue
                    terminal = i == backend.block_count
                    flags = terminal ? SPA.META_HEADER_FLAG_MARKER : UInt32(0)
                    header = BufferHeader(flags, UInt32(i - 1), Int64(seq), Int64(0), UInt64(seq))
                    input = native_callback_buffer(raw; header)
                    output = native_callback_buffer(target)
                    GC.@preserve input output raw target begin
                        node.filter.callbacks.on_process(UInt64(7),
                            NdArrayFilterBuffers{false}(Ptr{Cvoid}(pointer(input)), UInt32(1)),
                            NdArrayFilterBuffers{true}(Ptr{Cvoid}(pointer(output)), UInt32(1)))
                    end
                    @test iszero(native_callback_flags(output)) == (terminal && seq == 3)
                end
            end
            @test backend.published == [UInt64(pointer(target))]
            @test backend.submitted == [1; 1:backend.block_count; 1:backend.block_count]
        finally
            close(node)
            close(pool)
            close(graph)
        end
    end
end
