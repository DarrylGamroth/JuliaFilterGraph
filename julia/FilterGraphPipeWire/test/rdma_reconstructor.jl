module ReconstructorLoanTests
using Test, FilterGraphAlgorithms, FilterGraphPipeWire, FilterGraphs, PipeWireAO
import FilterGraphs as FG
import FilterGraphAlgorithms as FGA
include("data/support/progressive_fixtures.jl")

struct TestDevice
    buffers::Dict{UInt64,Array}
end
FG._activate_captured_context(::TestDevice) = nothing
FG._restore_captured_context!(::TestDevice, ::Nothing) = nothing
FG._synchronize_captured_graph!(::TestDevice) = nothing
FG._supports_device_frame(::TestDevice) = true
function FG._device_reconstructor_storage(device::TestDevice, prepared, input, outputs)
    allocate(f) = zeros(f.element_type, f.shape)
    return device, deepcopy(prepared), allocate(input), map(allocate, outputs)
end
function FG._load_device_block!(device::TestDevice, owner, block)
    copyto!(owner.input, device.buffers[block.address])
end
function FG._store_device_command!(device::TestDevice, owner, frame)
    for name in keys(frame.outputs)
        copyto!(device.buffers[frame.outputs[name]], owner.outputs[name])
    end
end

@testset "Standalone reconstructor device ports agree with checked CPU transitions" begin
    for (declaration, config, geometry, layout, count) in (
            (PyramidRowReconstructorF32, PyramidRowReconstructorF32Configuration,
                PYRAMID, :row, 24),
            (PyramidReadoutReconstructorF32, PyramidReadoutReconstructorF32Configuration,
                PYRAMID, :readout, 24),
            (ShackHartmannRowReconstructorF32, ShackHartmannRowReconstructorF32Configuration,
                SHACK_HARTMANN, :row, 16),
            (ShackHartmannReadoutReconstructorF32, ShackHartmannReadoutReconstructorF32Configuration,
                SHACK_HARTMANN, :readout, 16))
        source = layout == :row ? ROW : READOUT
        key = layout == :row ? :row_block : :readout_block
        matrix = Float32[0.125 * (mod(i, 7) - 3) for i in 1:count]
        prepared = prepare_algorithm(declaration, config(; source..., geometry...,
            RECONSTRUCTED..., initial_reconstructor=matrix))
        device = TestDevice(Dict{UInt64,Array}())
        blocks = detector_blocks(reshape(Float32.(1:16), 4, 4), layout)
        reference = outputs_for(prepared)
        sizes = [sizeof(first(blocks)), map(sizeof, reference)...]
        pool = RDMAPool(repeat(sizes, 2))
        node = PipeWireNode(prepared; device, device_rdma=pool, rate=100//1, connect=false)
        try
            FilterGraphPipeWire._prepare_owner(node.owner)
            buffer = parentmodule(@__MODULE__).native_callback_buffer
            for seq in 1:3, (i, block) in pairs(blocks)
                seq == 2 && i == 2 && continue
                terminal = i == length(blocks)
                sample = SampleMetadata(seq, i - 1; terminal)
                result = FGA.process!(reference..., prepared, block, metadata(key, sample))
                flags = terminal ? SPA.META_HEADER_FLAG_MARKER : UInt32(0)
                header = BufferHeader(flags, UInt32(i - 1), Int64(0), Int64(0), UInt64(seq))
                input = vec(block)
                received = map(y -> fill(NaN32, length(y)), reference)
                for array in (input, received...)
                    device.buffers[UInt64(pointer(array))] = array
                end
                src = buffer(input; header)
                dst = vcat(map(buffer, received)...)
                GC.@preserve src dst begin
                    node.filter.callbacks.on_process(UInt64(7),
                        NdArrayFilterBuffers{false}(Ptr{Cvoid}(pointer(src)), UInt32(1)),
                        NdArrayFilterBuffers{true}(Ptr{Cvoid}(pointer(dst)), UInt32(length(dst))))
                end
                for k in eachindex(received)
                    @test iszero(parentmodule(@__MODULE__).native_callback_flags(dst, k)) ==
                        result.complete
                    @test result.complete ? received[k] == vec(reference[k]) : all(isnan, received[k])
                end
            end
        finally
            close(node)
            close(pool)
        end
    end
end
end
