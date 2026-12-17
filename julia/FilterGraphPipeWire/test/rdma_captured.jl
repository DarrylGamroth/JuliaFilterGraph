using Libdl

FilterGraphs._supports_device_frame(::PipeWireTestCapturedContext) = true
const device_arrays = Dict{UInt64,Vector{Float32}}()
function FilterGraphs._execute_captured_frame!(
        graph::PreparedCapturedGraph{PipeWireTestCapturedContext}, inputs,
        frame::FilterGraphs._DeviceFrame)
    @test !iszero(frame.stream)
    return FilterGraphs._execute_captured_frame!(graph,
        map(address -> device_arrays[address], inputs),
        map(address -> device_arrays[address], frame.outputs))
end

@testset "Captured direct device outputs" begin
    lib = dlopen(PipeWireAO.LibPipeWire.libpipewire_ao)
    dlsym(lib, :test_flushes)
    captured = prepared_captured_pipewire_graph(; readback=())
    pool = RDMAPool(fill(12, 6))
    node = PipeWireNode(captured; device_rdma=pool, rate=(1000, 1), connect=false)
    try
        @test node.owner.staged_inputs === node.owner.staged_outputs === nothing
        FilterGraphPipeWire._prepare_owner(node.owner)
        raw, a, b = Float32[1, 2, 3], zeros(Float32, 3), zeros(Float32, 3)
        for array in (raw, a, b)
            device_arrays[UInt64(pointer(array))] = array
        end
        for (i, value) in enumerate((1f0, 0f0, 3f0))
            raw[1] = value
            header = BufferHeader(UInt32(0), UInt32(0), Int64(i), Int64(0), UInt64(i))
            input = native_callback_buffer(raw; header)
            output = vcat(native_callback_buffer(a), native_callback_buffer(b))
            GC.@preserve input output begin
                node.filter.callbacks.on_process(UInt64(7),
                    NdArrayFilterBuffers{false}(Ptr{Cvoid}(pointer(input)), UInt32(1)),
                    NdArrayFilterBuffers{true}(Ptr{Cvoid}(pointer(output)), UInt32(2)))
            end
            @test all(k -> iszero(native_callback_flags(output, k)) == (value > 0), 1:2)
            if value > 0
                @test a == raw && b == -raw
                @test native_callback_header(output).sequence == UInt64(i)
            end
        end
    finally
        empty!(device_arrays)
        close(node)
        close(pool)
        dlclose(lib)
    end
end
