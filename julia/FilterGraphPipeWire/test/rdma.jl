module RDMATests

using FilterGraphs, FilterGraphAlgorithms, FilterGraphPipeWire, PipeWireAO, Test, Libdl
const PW = PipeWireAO.LibPipeWire
include(joinpath(@__DIR__, "data", "support", "native_callback.jl"))

@testset "RDMA device-only handoff" begin
    # Require the CPU-only PipeWireAO test double before making any driver call.
    lib = dlopen(PW.libpipewire_ao)
    dlsym(lib, :test_flushes)
    pool = RDMAPool([64, 64])
    fds = [export_dmabuf(pool, i) for i in 1:2]
    try
        chunks = [PW.spa_chunk(4, size, 4, 0, 0) for size in (8, 0)]
        planes = [PW.spa_data(PW.SPA_DATA_DmaBuf, 3, fds[i], 4, 60, C_NULL,
            pointer(chunks, i)) for i in 1:2]
        buffers = [PW.spa_buffer(0, 1, C_NULL, pointer(planes, i)) for i in 1:2]
        native = [PW.pw_buffer(pointer(buffers, i), C_NULL, 0, 0, 0) for i in 1:2]
        GC.@preserve chunks planes buffers native begin
            inputs = (pixels=FilterBuffer(pointer(native, 1), C_NULL),)
            outputs = (command=FilterBuffer(pointer(native, 2), C_NULL),)
            format = AlgorithmFormat(Float32, (2,), "test.vector/1")
            accept = Ref(false)
            calls = Ref(0)
            plan = RDMAExecution((pixels=format,), (command=format,)) do stream, src, dst
                @test !iszero(stream)
                calls[] += 1
                @test src.pixels != dst.command
                @test src.pixels % 4096 == 8
                calls[] == 1 && error("injected")
                return accept[]
            end
            @test_throws PipeWireError plan(pool, inputs, outputs; peer_complete=false)
            @test calls[] == 0
            @test_throws ErrorException plan(pool, inputs, outputs; peer_complete=true)
            @test chunks[2].size == 0
            @test !plan(pool, inputs, outputs; peer_complete=true)
            @test chunks[2].size == 0
            accept[] = true
            @test plan(pool, inputs, outputs; peer_complete=true)
            @test chunks[2].size == 8

            # Use a real pool stream from the CPU provider to exercise the
            # device callback and delayed copy without a hardware context.
            direct = RDMAPool(fill(64, 4))
            accepted = Ref(false)
            executor = RDMAExecution((pixels=format,), (command=format,)) do stream, src, dst
                accepted[] || return false
                PipeWireAO.unsafe_rdma_copy!(stream, dst.command, src.pixels, 8)
                return true
            end
            node = PipeWireNode(executor; pool=direct, rate=1000//1, connect=false)
            try
                @test_throws PipeWireError close(direct)
                raw = Float32[-0.5, 1.25]
                response = zeros(Float32, 2)
                header = BufferHeader(UInt32(0), UInt32(0), Int64(1000), Int64(0), UInt64(1))
                source = native_callback_buffer(raw; header)
                target = native_callback_buffer(response)
                filter = node.filter
                GC.@preserve filter raw response source target begin
                    for publish in (false, true)
                        chunks[2] = PW.spa_chunk(4, 0, 4, 0, 0)
                        accepted[] = publish
                        result = with_rdma_frame(pool, values(inputs), values(outputs),
                                (8, 8), (4, 4); peer_complete=true) do stream, _, _
                            status = PipeWireAO._device_process(
                                Ptr{typeof(filter)}(pointer_from_objref(filter)), stream,
                                pointer(source), UInt32(1), pointer(target), UInt32(1))
                            @test status == 0
                            @test all(iszero, response)
                            return iszero(native_callback_flags(target))
                        end
                        @test result == publish
                    end
                    @test response == raw
                    @test native_callback_header(target) == header
                end
            finally
                close(node)
                close(direct)
            end
        end
    finally
        foreach(fd -> close(Base.fdio(fd, true)), fds)
        close(pool)
        dlclose(lib)
    end
    @test !isopen(pool)

    graph = FilterGraphs.prepare_graph(joinpath(@__DIR__, "data", "pixel-calibration-row.conf");
        algorithms=(PixelCalibrationRowU16F32,))
    FilterGraphs.replace_parameters!(graph, :flat => fill(3f0, 4, 3), :background => fill(2f0, 4, 3))
    staged = RDMAPool(fill(64, 4))
    try
        node = PipeWireNode(graph; rate=1000//1, parameter_ports=false, connect=false,
            staged_rdma=staged)
        try
            @test_throws PipeWireError close(staged)
            @test isopen(staged)
            @test PipeWireAO._ndarray_filter_prepare(node.filter) == 0
            raw = UInt16[3, 4, 5, 6, 7, 8]
            calibrated = zeros(Float32, 6)
            header = BufferHeader(UInt32(0), UInt32(0), Int64(1000), Int64(0), UInt64(1))
            source = native_callback_buffer(raw; header)
            target = native_callback_buffer(calibrated)
            GC.@preserve raw calibrated source target begin
                @test PipeWireAO._ndarray_filter_process(node.filter, pointer(source),
                    UInt32(1), pointer(target), UInt32(1)) == 0
            end
            @test calibrated == 3f0 .* (Float32.(raw) .- 2f0)
            @test PipeWireAO._ndarray_filter_deactivate(node.filter) == 0
        finally
            close(node)
        end
    finally
        close(staged)
    end
    @test !isopen(staged)
end
end
