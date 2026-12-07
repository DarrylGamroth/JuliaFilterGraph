module GpuProgressiveFallbackTests

using FilterGraphAlgorithms, FilterGraphs, Test

# A zero measurement limit takes the real host fallback before any packet is submitted.
struct EmptyDenseQueue
    measurement_limit::Float32
end
FilterGraphs._clear_gpu_dense!(::EmptyDenseQueue) = nothing
FilterGraphs._replay_gpu_dense!(candidate, ::EmptyDenseQueue, matrix) = fill!(candidate, 0f0)

@testset "progressive fallback keeps the exposure across header sequences" begin
    plan = DenseReconstructorPlan(Float32[1 2; 3 4])
    source = FilterGraphAlgorithms.IncrementalDenseReconstructionWorkspace(plan)
    state = FilterGraphs.GpuDenseWorkspace(source, EmptyDenseQueue(0f0), false, UInt64(0))
    prepared = FilterGraphs.PreparedGpuDenseReconstructor(plan, state, nothing)
    output = fill(-1f0, 2)
    function block!(column, sample)
        metadata = FilterGraphAlgorithms._admitted_sample_metadata(sample)
        return FilterGraphAlgorithms._process_admitted!(
            output, prepared, Float32[1], UInt32[column], UInt32[1], metadata, metadata, metadata,
        )
    end

    exposure = SampleAcquisitionIdentity(ntuple(UInt8, 16), 1, 42)
    first = SampleMetadata(100; acquisition_identity=exposure)
    last = SampleMetadata(first; sequence=101, offset=1, terminal=true)
    @test block!(0, first) === AlgorithmProcessDeferred()
    @test output == Float32[-1, -1]
    @test block!(1, last) === AlgorithmProcessComplete(SampleMetadata(last; offset=0))
    @test output == Float32[3, 7]
    @test state.fallback_frames == 1
end

end
