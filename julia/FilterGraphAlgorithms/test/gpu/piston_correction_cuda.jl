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

@testset "Independent tracking projections and conditional refresh" begin
    z = Base.get_extension(FGA, :FilterGraphAlgorithmsCUDAExt).ZonalTracking
    values(n) = Float32[(mod(17i,37) - 14)/13 for i in 0:(n-1)]
    for (n,k,m) in ((1,1,1), (257,513,3), (65536,256,1))
        e, l = reshape(values(k*m),m,k), reshape(values(n*m),m,n)
        plan = FGA.DifferentialPistonPlan(e, l, zeros(Float32,n,m))
        x, y = values(k), values(n)
        u = reverse(y)
        output = zeros(Float32,m,3)
        @test isnothing(FGA.tracking_projections!(
            output, zeros(Float32,512+3m), plan, x, y, u))
        r = (; estimator=CuArray(permutedims(e)), readout=CuArray(permutedims(l)),
            scratch=CUDA.zeros(Float32,cld(k,256)+2cld(n,256),m),
            estimate=CUDA.zeros(Float32,m), measured=CUDA.zeros(Float32,m),
            observed=CUDA.zeros(Float32,m))
        inputs = map(CuArray,(x,y,u))
        z.readouts!(r, inputs...)
        @test isequal(hcat(Array(r.estimate),Array(r.measured),Array(r.observed)),output)
        flag = CUDA.zeros(Int32,1)
        z.project!(r.measured, r.readout, inputs[3], r.scratch, flag)
        @test isequal(Array(r.measured),output[:,2])
        fill!(flag, Int32(1))
        z.project!(r.measured, r.readout, inputs[3], r.scratch, flag)
        @test isequal(Array(r.measured),output[:,3])
    end
end

end
