module RDMATests

using FilterGraphAlgorithms, FilterGraphPipeWire, PipeWireAO, Test, Libdl
const PW = PipeWireAO.LibPipeWire

@testset "RDMA device-only handoff" begin
    # Require the CPU-only PipeWireAO test double before making any driver call.
    lib = dlopen(PW.libpipewire_ao)
    dlsym(lib, :test_flushes)
    pool = RDMAPool([64, 64])
    fds = [export_dmabuf(pool, i) for i in 1:2]
    try
        chunks = [PW.spa_chunk(4, size, 4, 0) for size in (8, 0)]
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
            plan = RDMAExecution((pixels=format,), (command=format,)) do src, dst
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
        end
    finally
        foreach(fd -> close(Base.fdio(fd, true)), fds)
        close(pool)
        dlclose(lib)
    end
    @test !isopen(pool)
end
end
