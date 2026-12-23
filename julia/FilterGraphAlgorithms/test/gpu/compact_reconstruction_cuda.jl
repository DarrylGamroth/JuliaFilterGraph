# Optional native graph regression. Run with CUDA and KernelAbstractions loaded.
module CompactCUDATests

using CUDA, KernelAbstractions, Test
import FilterGraphAlgorithms as FGA

function check_capture(sparse)
    # Each extra term adds x[1]. Exercise both the generic and eight-gather paths.
    extra = sparse - 1
    weights = vcat(3f0, ones(Float32, extra), -1f0, ones(Float32, extra))
    indices = vcat(3f0, zeros(Float32, extra + sparse))
    CUDA.allowscalar(false)
    config = FGA.CompactReconstructorF32Configuration(
        channels=1, side=2, grid=2, rank=1, sparse=sparse, modes=1, outputs=2,
        input_schema="org.example.input/1", output_schema="org.example.output/1",
        reconstructor_schema="org.example.fit/1",
        initial_reconstructor=vcat(Float32[1, 2, 0, 1, 0, 1, 2, 1], weights, indices,
            Float32[-2, 1, 1, 0, 1, 0, 2, 1]),
    )
    p = FGA.prepare_algorithm(FGA.CompactReconstructorF32, config)
    x = CuArray(Float32[1, 2, 3, 4])
    y = CUDA.zeros(Float32, 2)
    status = CUDA.zeros(Int32, 1)
    adapter = FGA.prepare_capture(FGA.CompleteTransition(), CUDA.device(), p,
        (y,), (x,), status, Int32(1))
    FGA.preflight(adapter)
    FGA.enqueue!(adapter)
    CUDA.synchronize()
    graph = CUDA.capture(() -> FGA.enqueue!(adapter))
    exec = CUDA.instantiate(graph)
    for (scale, expected) in ((1f0, nothing), (NaN32, FGA.DenseReconstructionNonFiniteInput),
                              (-2f0, nothing))
        copyto!(x, scale .* Float32[1, 2, 3, 4])
        fill!(status, Int32(0))
        CUDA.launch(exec, CUDA.stream())
        CUDA.synchronize()
        @test FGA.complete!(adapter, only(Array(status))) === expected
        if isnothing(expected)
            @test Array(y) == scale .* Float32[25 + extra, 7 + extra]
        end
    end
    fill!(x, floatmax(Float32))
    CUDA.launch(exec, CUDA.stream())
    CUDA.synchronize()
    @test FGA.complete!(adapter, only(Array(status))) === FGA.DenseReconstructionNonFiniteOutput
end

function check_stencil()
    start = 68 + 128 + 1 + 578 + 1
    fit = zeros(Float32, start + 1026)
    fit[69] = 2
    fit[start + 513] = 3
    fit[start + 1024] = -1
    fit[end-1:end] .= (18, 1)
    config = FGA.CompactReconstructorF32Configuration(
        channels=2, side=17, grid=1, rank=1, sparse=64, modes=1, outputs=1,
        input_schema="org.example.input/1", output_schema="org.example.output/1",
        reconstructor_schema="org.example.stencil/1", initial_reconstructor=fit)
    p = FGA.prepare_algorithm(FGA.CompactReconstructorF32, config)
    x = CuArray(Float32.(1:578))
    y = CUDA.zeros(Float32, 1)
    status = CUDA.zeros(Int32, 1)
    adapter = FGA.prepare_capture(FGA.CompleteTransition(), CUDA.device(), p,
        (y,), (x,), status, Int32(1))
    FGA.preflight(adapter)
    FGA.enqueue!(adapter)
    CUDA.synchronize()
    exec = CUDA.instantiate(CUDA.capture(() -> FGA.enqueue!(adapter)))
    for scale in (2f0, -1f0)
        copyto!(x, scale .* Float32.(1:578))
        CUDA.launch(exec, CUDA.stream())
        CUDA.synchronize()
        @test isnothing(FGA.complete!(adapter, only(Array(status))))
        @test only(Array(y)) == scale * (3 * 19 - 578 + 2)
    end
end

function check_protected()
    fit = zeros(Float32, 64 + 256 + 4 + 1024 + 2 + 512 + 4 + 2)
    fit[1] = fit[33] = 1
    fit[321:324] .= (1, 0, 0, 2)
    fit[325] = fit[838] = 1
    fit[(end - 1):end] .= (-1, 1)
    config = FGA.CompactReconstructorF32Configuration(
        channels=2, side=16, grid=1, rank=1, sparse=64, modes=2, outputs=2,
        stencil_groups=1, protected_modes=1,
        input_schema="org.example.input/1", output_schema="org.example.output/1",
        reconstructor_schema="org.example.mixed/1", initial_reconstructor=fit)
    p = FGA.prepare_algorithm(FGA.CompactReconstructorF32, config)
    input = zeros(Float32, 512)
    input[2] = 3
    x, y, status = CuArray(input), CUDA.zeros(Float32, 2), CUDA.zeros(Int32, 1)
    adapter = FGA.prepare_capture(FGA.CompleteTransition(), CUDA.device(), p,
        (y,), (x,), status, Int32(1))
    FGA.enqueue!(adapter)
    CUDA.synchronize()
    exec = CUDA.instantiate(CUDA.capture(() -> FGA.enqueue!(adapter)))
    for value in (1.0001f0, 65520f0, 2f0)
        input[1] = value
        copyto!(x, input)
        fill!(status, 0)
        CUDA.launch(exec, CUDA.stream())
        CUDA.synchronize()
        result = FGA.complete!(adapter, only(Array(status)))
        if value == 65520f0
            @test result === FGA.DenseReconstructionNonFiniteInput
        else
            @test isnothing(result)
            @test Array(y) == [value, 6f0 + Float32(Float16(value))]
        end
    end
end

function check_protected_tail(p)
    # The last protected row is alone in the final block and requires
    # a second pass through the same projection chunk.
    n = 8193
    m = p + 1
    left = 64 + 128 * n
    right = left + n * m
    fit = zeros(Float32, right + m * 512 + n + 512 + 2 * n + 2)
    fit[1] = fit[33] = 1
    for j in 1:p
        fit[left + (n - p + j - 1) * m + j] = 1
        fit[right + (j - 1) * 512 + j + 1] = 1
    end
    fit[(end - 1):end] .= (-1, p)
    config = FGA.CompactReconstructorF32Configuration(
        channels=2, side=16, grid=1, rank=1, sparse=64, modes=m, outputs=n,
        stencil_groups=1, protected_modes=p,
        input_schema="org.example.input/1", output_schema="org.example.output/1",
        reconstructor_schema="org.example.mixed/1", initial_reconstructor=fit)
    prepared = FGA.prepare_algorithm(FGA.CompactReconstructorF32, config)
    x, y, status = CUDA.zeros(Float32, 512), CUDA.zeros(Float32, n), CUDA.zeros(Int32, 1)
    adapter = FGA.prepare_capture(FGA.CompleteTransition(), CUDA.device(), prepared,
        (y,), (x,), status, Int32(1))
    FGA.enqueue!(adapter)
    CUDA.synchronize()
    exec = CUDA.instantiate(CUDA.capture(() -> FGA.enqueue!(adapter)))
    for scale in (1f0, -1f0)
        input = scale .* Float32.(1:512)
        copyto!(x, input)
        fill!(status, 0)
        CUDA.launch(exec, CUDA.stream())
        CUDA.synchronize()
        @test isnothing(FGA.complete!(adapter, only(Array(status))))
        result = Array(y)
        @test all(==(scale), result[1:(n - p)])
        @test result[(n - p + 1):end] == input[2:(p + 1)]
    end
end

@testset "Compact CUDA graph replay and rejection" begin
    previous = CUDA.CUDACore.math_mode()
    try
        CUDA.CUDACore.math_mode!(CUDA.PEDANTIC_MATH)
        check_capture(1)
        check_capture(256)
        check_stencil()
        check_protected()
        for p in (9, 31, 32)
            check_protected_tail(p)
        end
    finally
        CUDA.CUDACore.math_mode!(previous)
    end
end
end
