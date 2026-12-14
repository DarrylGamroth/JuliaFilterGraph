import CUDA
using FilterGraphAlgorithms, FilterGraphs, KernelAbstractions, Test

CUDA.functional() || error("CUDA hardware is required for native readout tests")
CUDA.allowscalar(false)

const ReadoutCUDA = Base.get_extension(FilterGraphs, :FilterGraphsCUDAExt)

# Supply the per-ordinal packet and status written by WFS so this test can
# control the failure order at the start of the native reconstruction graph.
function capture_readout_packets(counts, codes; coefficient=2f0)
    measurement = ReadoutCUDA.CUDADenseMeasurement
    packets = [CUDA.CuArray([measurement(0f0, UInt32(count)), measurement(3f0, UInt32(0))])
        for count in counts]
    statuses = [CUDA.fill(Int32(code), 1) for code in codes]
    storage = (; packets, statuses, counts, calibration=true)
    committed_gain = CUDA.fill(11f0, 1)
    candidate_gain = CUDA.fill(7f0, 1)
    candidate = CUDA.fill(19f0, 1)
    matrix = CUDA.fill(coefficient, 1, 1)
    failures = CUDA.zeros(Int32, 1)
    kernels = ReadoutCUDA._cuda_readout_kernels(candidate)
    wfs = ReadoutCUDA.CUDAPyramidReadout(nothing, storage, nothing, nothing, nothing,
        nothing, committed_gain, candidate_gain, CUDA.zeros(Float32, 1), kernels)
    status = CUDA.zeros(Int32, 1)
    clear! = ReadoutCUDA._clear_captured_frame_status!(KernelAbstractions.get_backend(status), 1)
    frame = (; value=status, clear!)
    enqueue(ordinal) = ReadoutCUDA._enqueue_cuda_readout_reconstruction!(
        wfs, candidate, matrix, frame, failures, ordinal, 32)
    stream = CUDA.CuStream(; flags=CUDA.STREAM_NON_BLOCKING)
    graphs, executables = CUDA.stream!(stream) do
        foreach(enqueue, eachindex(packets))
        CUDA.synchronize(stream)
        captured = map(eachindex(packets)) do ordinal
            ReadoutCUDA._capture_cuda_graph(() -> enqueue(ordinal))
        end
        fill!(status, Int32(0x401))
        fill!(candidate, 19f0)
        fill!(committed_gain, 11f0)
        return captured, CUDA.instantiate.(captured)
    end
    roots = (graphs, wfs, matrix, failures, frame)
    function submit!(ordinal)
        GC.@preserve roots begin
            CUDA.launch(executables[ordinal], stream)
            CUDA.synchronize(stream)
        end
        return (status=only(Array(status)), value=only(Array(candidate)),
            gain=only(Array(committed_gain)))
    end
    return submit!
end

@testset "CUDA first readout packet initializes reconstruction status" begin
    submit! = capture_readout_packets((1, 1, 1, 0), (0, 3, 0, 4))
    @test submit!(1) == (status=0, value=6f0, gain=11f0)
    @test submit!(2) == (status=0x103, value=6f0, gain=11f0)
    @test submit!(3) == (status=0x103, value=6f0, gain=11f0)
    @test submit!(4) == (status=0x103, value=6f0, gain=11f0)

    # The empty nonterminal slot has no WFS status to consume. The terminal
    # slot still reads its WFS status and may adopt the new pyramid gain.
    submit! = capture_readout_packets((0, 1, 0, 0), (5, 0, 6, 0))
    @test submit!(1) == (status=0, value=0f0, gain=11f0)
    @test submit!(2) == (status=0, value=6f0, gain=11f0)
    @test submit!(3) == (status=0, value=6f0, gain=11f0)
    @test submit!(4) == (status=0, value=6f0, gain=7f0)

    submit! = capture_readout_packets((1, 0), (0, 4))
    @test submit!(1) == (status=0, value=6f0, gain=11f0)
    @test submit!(2) == (status=0x104, value=6f0, gain=11f0)

    submit! = capture_readout_packets((1, 0), (0, 4); coefficient=floatmax(Float32))
    failed = (Int32(2) << 8) | Int32(IncrementalDenseReconstructionNonFiniteOutput)
    @test submit!(1) == (status=failed, value=Inf32, gain=11f0)
    @test submit!(2) == (status=failed, value=Inf32, gain=11f0)

    # A terminal overflow must not advance the next frame's normalization.
    submit! = capture_readout_packets((1,), (0,); coefficient=floatmax(Float32))
    @test submit!(1) == (status=failed, value=Inf32, gain=11f0)

    # A one-block frame starts from its own WFS error, discarding stale status.
    submit! = capture_readout_packets((1,), (2,))
    @test submit!(1) == (status=0x102, value=19f0, gain=11f0)
end
