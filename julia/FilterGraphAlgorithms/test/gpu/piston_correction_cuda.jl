module PistonCUDATests

using CUDA, KernelAbstractions, Test
import FilterGraphAlgorithms as FGA
include("../piston_correction.jl")

@testset "Captured corrections, failure and recovery" begin
    CUDA.allowscalar(false)
    y = CuArray(Float32[1, 2, -3])
    u = CuArray(Float32[3, 0, 1])
    x = CuArray(Float32[2, -1])
    status = CUDA.zeros(Int32, 1)
    tmp, out = similar(y), similar(y)
    function stage(p, dest, inputs, index)
        FGA.prepare_capture(FGA.CompleteTransition(), CUDA.device(), p, (dest,),
            inputs, status, Int32(index))
    end
    a = stage(PistonCorrectionTests.neighbours(), tmp, (y, u), 1)
    b = stage(PistonCorrectionTests.piston(), out, (tmp, x), 2)
    @test_throws ArgumentError stage(PistonCorrectionTests.piston(), tmp, (tmp, x), 2)
    launch() = (FGA.enqueue!(a); FGA.enqueue!(b))
    launch()
    CUDA.synchronize()
    graph = CUDA.capture(launch)
    exec = CUDA.instantiate(graph)
    for (input, failure) in ((NaN32, FGA.DenseReconstructionNonFiniteInput),
            (floatmax(Float32), FGA.DenseReconstructionNonFiniteOutput), (2f0, nothing))
        copyto!(x, Float32[input, -1])
        fill!(status, 0)
        CUDA.launch(exec, CUDA.stream())
        code = only(Array(status))
        @test isnothing(FGA.complete!(a, code))
        @test FGA.complete!(b, code) === failure
        if isnothing(failure)
            @test Array(tmp) == [1, 0.5, -1]
            @test Array(out) == [2, -6, -1]
        end
    end
end

end
