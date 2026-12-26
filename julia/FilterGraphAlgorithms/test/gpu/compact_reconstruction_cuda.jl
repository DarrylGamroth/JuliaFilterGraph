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

function check_stencil(interval=0)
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
    @test_throws ArgumentError FGA.prepare_progressive_compact(adapter, 17, [0];
        split_stencil=true)
    state = FGA.prepare_progressive_compact(adapter, 17, [0];
        split_stencil=true, overlap_residual=true, stencil_interval=interval)
    submit!() = FGA.process_compact_block!(state, FGA.SampleMetadata(1, 0; terminal=true))
    @test submit!()
    CUDA.synchronize()
    FGA.reset!(state)
    graph = CUDA.instantiate(CUDA.capture(submit!))
    for (value, reason) in ((NaN32, FGA.DenseReconstructionNonFiniteInput),
            (floatmax(Float32), FGA.DenseReconstructionNonFiniteOutput), (0f0, nothing))
        fill!(x, value)
        fill!(status, 0)
        CUDA.launch(graph, CUDA.stream())
        CUDA.synchronize()
        @test FGA.complete!(state, only(Array(status))) === reason
    end
    @test iszero(only(Array(y)))
    copyto!(x, Float32.(1:578))
    CUDA.launch(graph, CUDA.stream())
    CUDA.synchronize()
    @test only(Array(y)) == 3 * 19 - 578 + 2
end

function check_early_stencil()
    start = 128 + 9 * 130 + 2048
    fit = zeros(Float32, start + 512 + 18)
    fit[start + 1] = 3
    fit[129 + 8 * 64] = 2
    fit[129 + 17 * 64] = 2047
    config = FGA.CompactReconstructorF32Configuration(
        channels=2, side=32, grid=1, rank=1, sparse=64, modes=1, outputs=9,
        input_schema="org.example.input/1", output_schema="org.example.output/1",
        reconstructor_schema="org.example.stencil/1", initial_reconstructor=fit)
    prepared = FGA.prepare_algorithm(FGA.CompactReconstructorF32, config)
    x = CUDA.fill(NaN32, 2048)
    y = CUDA.zeros(Float32, 9)
    status = CUDA.zeros(Int32, 1)
    cap = FGA.prepare_capture(FGA.CompleteTransition(), CUDA.device(), prepared,
        (y,), (x,), status, Int32(1))
    s = FGA.prepare_progressive_compact(cap, 16, [0, 16]; batch_size=2,
        split_stencil=true, overlap_residual=true, stencil_interval=1)
    fill!(s.stencil.lanes, NaN32)
    for (i, value) in enumerate((2f0, 5f0))
        for start in (0, 1024)
            fill!(view(x, (start + 512 * (i - 1) + 1):(start + 512 * i)), value)
        end
        meta = FGA.SampleMetadata(1, (i - 1) * 16; terminal=i == 2)
        @test FGA.process_compact_block!(s, meta) === (i == 2)
        CUDA.synchronize()
        @test count(isfinite, Array(s.stencil.lanes)) == (i == 1 ? 256 : 288)
    end
    @test only(Array(status)) == 0
    @test Array(y) == vcat(fill(6f0, 8), 16f0)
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

function check_progressive(row_partials; batch_size=1, overlap_residual=false)
    fit = Float32[0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0]
    config = FGA.CompactReconstructorF32Configuration(
        channels=2, side=2, grid=1, rank=1, sparse=1, modes=1, outputs=1,
        input_schema="org.example.input/1", output_schema="org.example.output/1",
        reconstructor_schema="org.example.fit/1", initial_reconstructor=fit)
    p = FGA.prepare_algorithm(FGA.CompactReconstructorF32, config)
    x = CuArray(Float32.(1:8))
    y, status = CUDA.zeros(Float32, 1), CUDA.zeros(Int32, 1)
    c = FGA.prepare_capture(FGA.CompleteTransition(), CUDA.device(), p,
        (y,), (x,), status, Int32(1))
    @test_throws ArgumentError FGA.prepare_progressive_compact(c, 1, [1, 0];
        row_partials=true, overlap_residual=true)
    owner = FGA.prepare_progressive_compact(c, 1, [1, 0]; row_partials, batch_size,
        overlap_residual)
    start = FGA.SampleMetadata(0, 1)
    stop = FGA.SampleMetadata(0, 0; terminal=true)
    @test !FGA.process_compact_block!(owner, start)
    @test FGA.process_compact_block!(owner, stop)
    CUDA.synchronize()
    @test only(Array(y)) == 26
    FGA.reset!(owner)
    graphs = map((start, stop)) do meta
        CUDA.instantiate(CUDA.capture(() -> FGA.process_compact_block!(owner, meta)))
    end
    for scale in (1f0, NaN32, -2f0)
        fill!(status, 0)
        fill!(y, -42f0)
        # Unreleased first rows must never be used in early products.
        copyto!(x, Float32[NaN, NaN, 3, 4, NaN, NaN, 7, 8] .* scale)
        CUDA.launch(graphs[1], CUDA.stream())
        CUDA.synchronize()
        @test only(Array(y)) == -42 && iszero(only(Array(status)))
        copyto!(x, 1, Float32[1, 2] .* scale, 1, 2)
        copyto!(x, 5, Float32[5, 6] .* scale, 1, 2)
        CUDA.launch(graphs[2], CUDA.stream())
        CUDA.synchronize()
        result = FGA.complete!(owner, only(Array(status)))
        if isnan(scale)
            @test result === FGA.DenseReconstructionNonFiniteInput
        else
            @test isnothing(result)
            @test only(Array(y)) == 26 * scale
        end
    end
end

function check_disjoint_batch()
    # Two distinct plane factors, four rows and a nonzero residual.
    fit = vcat(Float32.(1:16), Float32[0, 0, 1], ones(Float32, 32), 0f0)
    config = FGA.CompactReconstructorF32Configuration(
        channels=2, side=4, grid=1, rank=1, sparse=1, modes=1, outputs=1,
        input_schema="org.example.input/1", output_schema="org.example.output/1",
        reconstructor_schema="org.example.fit/1", initial_reconstructor=fit)
    p = FGA.prepare_algorithm(FGA.CompactReconstructorF32, config)
    x = CuArray(Float32.(1:32))
    y, status = CUDA.zeros(Float32, 1), CUDA.zeros(Int32, 1)
    c = FGA.prepare_capture(FGA.CompleteTransition(), CUDA.device(), p,
        (y,), (x,), status, Int32(1))
    FGA.enqueue!(c)
    expected, mid = Array(y), Array(c.buffers.mid)
    for order in ([1, 2, 0, 3], [3, 1, 2, 0])
        state = FGA.prepare_progressive_compact(c, 1, order;
            batch_size=2, overlap_residual=true)
        function submit()
            for (i, offset) in enumerate(order)
                meta = FGA.SampleMetadata(1, offset; terminal=i == 4)
                FGA.process_compact_block!(state, meta)
            end
        end
        submit()
        CUDA.synchronize()
        FGA.reset!(state)
        exec = CUDA.instantiate(CUDA.capture(submit))
        fill!(c.buffers.mid, NaN32)
        fill!(y, NaN32)
        CUDA.launch(exec, CUDA.stream())
        CUDA.synchronize()
        @test iszero(only(Array(status)))
        @test Array(c.buffers.mid) == mid
        @test Array(y) == expected
    end
end

@testset "Compact CUDA graph replay and rejection" begin
    previous = CUDA.CUDACore.math_mode()
    try
        CUDA.CUDACore.math_mode!(CUDA.PEDANTIC_MATH)
        check_disjoint_batch()
        check_progressive(false)
        check_progressive(true)
        check_progressive(false; batch_size=2, overlap_residual=true)
        check_progressive(true; batch_size=2)
        check_capture(1)
        check_capture(256)
        check_stencil()
        check_stencil(1)
        check_early_stencil()
        check_protected()
        for p in (9, 31, 32)
            check_protected_tail(p)
        end
    finally
        CUDA.CUDACore.math_mode!(previous)
    end
end
end
