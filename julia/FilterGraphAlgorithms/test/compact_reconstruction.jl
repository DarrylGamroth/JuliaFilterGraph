module CompactReconstructionTests

using FilterGraphAlgorithms
import FilterGraphAlgorithms: process!
using Test

function fixture(; fit=nothing, side=2, sparse=1, modes=1)
    config = CompactReconstructorF32Configuration(;
        channels=1, side, grid=2, rank=1, sparse, modes, outputs=2,
        input_schema="org.example.input/1", output_schema="org.example.output/1",
        reconstructor_schema="org.example.fit/1", initial_reconstructor=fit,
    )
    return prepare_algorithm(CompactReconstructorF32, config)
end

allocation(y, p, x) = @allocated process!(y, p, x)

@testset "Selected separable, sparse and residual projection" begin
    # X = [1 2; 3 4], U = [1 2; 0 1], V = [0 1; 2 1].
    # V X Uᵀ = [11 4; 21 8]. Select flat coordinates 2 and 1.
    fit = Float32[1,2,0,1, 0,1,2,1, 3,-1, 3,0, -2,1, 1,0,1,0, 2,1]
    x = Float32[1,2,3,4]
    y = fill(42f0, 2)
    p = fixture()
    @test isnothing(process!(y, p, x))
    @test iszero(y)
    replace_parameter!(p, :reconstructor, fit)
    fill!(fit, 0)
    @test isnothing(process!(y, p, x))
    @test y == Float32[21 + 12 - 8, 4 - 1 + 4]
    @test allocation(y, p, x) == 0
    for (index, value) in ((1, NaN32), (11, 1.5f0), (12, -1f0), (20, 4f0))
        fit[index] = value
        @test_throws ArgumentError replace_parameter!(p, :reconstructor, fit)
        fit[index] = 0
    end
    for (value, status) in ((Inf32, DenseReconstructionNonFiniteInput),
                            (floatmax(Float32), DenseReconstructionNonFiniteOutput))
        @test process!(y, p, fill(value, 4)) === status
        @test y == [25, 7]
    end
    @test isnothing(process!(y, p, x))
    @test y == [25, 7]
    @test_throws ArgumentError fixture(side=typemax(Int))
    @test_throws ArgumentError fixture(sparse=0)
    @test_throws DimensionMismatch fixture(fit=ones(Float32, 3))
end

@testset "Channel, rank, grid and lane ordering against the expanded operator" begin
    # Small integers give an exact independent Float64 oracle.
    coefficients(dims...) = reshape(Float64.(mod.(1:prod(dims), 7) .- 3), dims)
    u = coefficients(2, 2, 3, 2)
    v = coefficients(3, 2, 2, 2)
    weights = coefficients(3, 33)
    indices = mod.(reshape(0:98, 3, 33), 8)
    left = coefficients(3, 35)
    right = coefficients(35, 8)
    rows = [8, 3, 1]
    pack(a) = vec(permutedims(a, reverse(1:ndims(a))))
    fit = Float32.(vcat(pack.((u, v, weights, indices, left, right))..., rows))
    config = CompactReconstructorF32Configuration(
        channels=2, side=2, grid=3, rank=2, sparse=33, modes=35, outputs=3,
        input_schema="org.example.input/1", output_schema="org.example.output/1",
        reconstructor_schema="org.example.fit/1", initial_reconstructor=fit,
    )
    p = prepare_algorithm(CompactReconstructorF32, config)
    x = Float32.(1:8)
    grid = zeros(3, 3)
    for c in 1:2, r in 1:2
        plane = transpose(reshape(Float64.(x), 2, 2, 2)[:, :, c])
        grid .+= v[:, c, :, r] * plane * transpose(u[c, r, :, :])
    end
    sparse = vec(sum(weights .* x[indices .+ 1]; dims=2))
    y = zeros(Float32, 3)
    @test isnothing(process!(y, p, x))
    @test y == pack(grid)[rows .+ 1] + sparse + left * (right * x)
end
@testset "Shared filters and sparse exceptions" begin
    start = 68 + 128 + 1 + 578 + 1
    fit = zeros(Float32, start + 1026)
    fit[69] = 2
    fit[start + 513] = 3
    fit[start + 1024] = -1
    fit[end-1:end] .= (18, 1)
    config = CompactReconstructorF32Configuration(
        channels=2, side=17, grid=1, rank=1, sparse=64, modes=1, outputs=1,
        input_schema="org.example.input/1", output_schema="org.example.output/1",
        reconstructor_schema="org.example.stencil/1", initial_reconstructor=fit)
    p = prepare_algorithm(CompactReconstructorF32, config)
    y = zeros(Float32, 1)
    x = Float32.(1:578)
    @test isnothing(process!(y, p, x))
    @test only(y) == 3 * 19 - 578 + 2
    @test_throws ArgumentError FilterGraphAlgorithms.prepare_progressive_compact(
        p, 17, [0]; stencil_interval=1)
    for interval in (0, 1)
        split = FilterGraphAlgorithms.prepare_progressive_compact(p, 17, [0];
            split_stencil=true, stencil_interval=interval)
        lastrow(id) = SampleMetadata(id, 0; terminal=true)
        actual = zeros(Float32, 1)
        submit(x, id) = FilterGraphAlgorithms.process_compact_block!(actual, split, x, lastrow(id))
        @test submit(x, 1) === true
        @test actual == y
        @test submit(fill(floatmax(Float32), 578), 2) ===
            FilterGraphAlgorithms.DenseReconstructionNonFiniteOutput
        @test submit(fill(NaN32, 578), 3) ===
            FilterGraphAlgorithms.DenseReconstructionNonFiniteInput
        @test actual == y
        FilterGraphAlgorithms.reset!(split)
        @test submit(zero(x), 1) === true
        @test iszero(only(actual))
    end
    @test_throws ArgumentError FilterGraphAlgorithms.prepare_progressive_compact(
        p, 17, [0]; split_stencil=true, row_partials=true)
    external = CompactReconstructorF32Configuration(
        channels=2, side=17, grid=1, rank=1, sparse=64, modes=1, outputs=1,
        input_schema="org.example.input/1", output_schema="org.example.output/1",
        reconstructor_schema="org.example.stencil/1", initial_reconstructor=nothing,
        stencil_groups=2)
    loaded = prepare_algorithm(CompactReconstructorF32, external)
    replace_parameter!(loaded, :reconstructor, fit)
    received = similar(y)
    @test isnothing(process!(received, loaded, x))
    @test received == y
    @test allocation(y, p, x) == 0
    for (i, v) in ((1025, 19), (1025, 34), (1026, 0.5), (1026, 2), (1, NaN))
        bad = copy(fit)
        bad[start + i] = v
        @test_throws ArgumentError replace_parameter!(p, :reconstructor, bad)
    end
    fit[end] = 0
    replace_parameter!(p, :reconstructor, fit)
    @test isnothing(process!(y, p, x))
    @test only(y) == 2
end

@testset "Early group, deferred exception and tail" begin
    start = 128 + 9 * 130 + 2048
    fit = zeros(Float32, start + 512 + 18)
    fit[start + 1] = 3
    fit[129 + 8 * 64] = 2
    fit[129 + 17 * 64] = 2047
    config = FilterGraphAlgorithms.CompactReconstructorF32Configuration(
        channels=2, side=32, grid=1, rank=1, sparse=64, modes=1, outputs=9,
        input_schema="org.example.input/1", output_schema="org.example.output/1",
        reconstructor_schema="org.example.stencil/1", initial_reconstructor=fit)
    prepared = FilterGraphAlgorithms.prepare_algorithm(FilterGraphAlgorithms.CompactReconstructorF32, config)
    @test_throws ArgumentError FilterGraphAlgorithms.prepare_progressive_compact(
        prepared, 16, [0, 16]; split_stencil=true, stencil_interval=3)
    s = FilterGraphAlgorithms.prepare_progressive_compact(prepared, 16, [0, 16];
        split_stencil=true, stencil_interval=1, batch_size=2)
    @test s.groups == [[0], [1]]
    y = fill(-1f0, 9)
    fill!(s.prefix, NaN32)
    for (i, value) in enumerate((2f0, 5f0))
        meta = SampleMetadata(1, (i - 1) * 16; terminal=i == 2)
        ok = FilterGraphAlgorithms.process_compact_block!(y, s, fill(value, 1024), meta)
        @test ok === (i == 2)
        if i == 1
            @test all(==(-1f0), y)
            @test count(isfinite, s.prefix) == 256
        end
    end
    @test y == vcat(fill(6f0, 8), 16f0)
end

@testset "Protected mixed precision and recovery" begin
    # One separable pixel, Q=e₁, Hx=x₁ and residual [0, 2x₂].
    fit = zeros(Float32, 64 + 256 + 4 + 1024 + 2 + 512 + 4 + 2)
    fit[1] = fit[33] = 1
    fit[321:324] .= (1, 0, 0, 2)
    fit[325] = fit[838] = 1
    fit[(end - 1):end] .= (-1, 1)
    config = CompactReconstructorF32Configuration(
        channels=2, side=16, grid=1, rank=1, sparse=64, modes=2, outputs=2,
        stencil_groups=1, protected_modes=1,
        input_schema="org.example.input/1", output_schema="org.example.output/1",
        reconstructor_schema="org.example.mixed/1", initial_reconstructor=nothing)
    p = prepare_algorithm(CompactReconstructorF32, config)
    replace_parameter!(p, :reconstructor, fit)
    @test_throws ArgumentError FilterGraphAlgorithms.prepare_progressive_compact(p, 8, [0, 8])
    x, y = zeros(Float32, 512), zeros(Float32, 2)
    x[1:2] .= (1.0001f0, 3f0)
    @test isnothing(process!(y, p, x))
    @test y == [x[1], 7f0]
    @test allocation(y, p, x) == 0
    for bad in (65520f0, Inf32, NaN32)
        x[1] = bad
        @test process!(y, p, x) === DenseReconstructionNonFiniteInput
        @test y == [1.0001f0, 7f0]
    end
    for (index, value) in ((length(fit), 2), (length(fit) - 1, 0), (1, 1.0001f0), (321, 2f0))
        invalid = copy(fit)
        invalid[index] = value
        @test_throws ArgumentError replace_parameter!(p, :reconstructor, invalid)
    end
    x[1] = 2
    @test isnothing(process!(y, p, x))
    @test y == [2, 8]
end

const FGA = FilterGraphAlgorithms

function allocation(out, s, block, meta)
    return @allocated FGA.process_compact_block!(out, s, block, meta)
end

@testset "Progressive FP32 exposure boundaries and recovery" begin
    fit = Float32[1, 2, 0, 1, 0, 1, 2, 1, 3, -1, 3, 0, -2, 1, 1, 0, 1, 0, 2, 1]
    for row_partials in (false, true), batch_size in (1, 2)
        p = fixture(; fit)
        @test_throws ArgumentError FGA.prepare_progressive_compact(p, 1, [0, 0])
        @test_throws ArgumentError FGA.prepare_progressive_compact(p, 0, [0])
        for invalid in (0, 3)
            @test_throws ArgumentError FGA.prepare_progressive_compact(p, 1, [1, 0];
                batch_size=invalid)
        end
        s = FGA.prepare_progressive_compact(p, 1, [1, 0]; row_partials, batch_size)
        replace_parameter!(p, :reconstructor, zero(fit))
        out = fill(-42f0, 2)
        hi, lo = Float32[3, 4], Float32[1, 2]
        submit(block, meta) = FGA.process_compact_block!(out, s, block, meta)
        first(id) = SampleMetadata(id, 1)
        lastrow(id) = SampleMetadata(id, 0; terminal=true)
        @test_throws ArgumentError submit(lo, lastrow(1))
        @test submit(hi, first(1)) === false
        @test_throws ArgumentError submit(hi, first(1))
        @test_throws ArgumentError submit(hi, first(1))
        @test submit(hi, first(2)) === false
        @test_throws ArgumentError submit(lo, lastrow(3))
        @test_throws ArgumentError submit(hi, SampleMetadata(3, 1; terminal=true))
        @test_throws DimensionMismatch submit(lo[1:1], first(4))
        @test submit(fill(Inf32, 2), first(5)) === DenseReconstructionNonFiniteInput
        @test submit(hi, first(6)) === false
        @test submit(fill(floatmax(Float32), 2), lastrow(6)) === DenseReconstructionNonFiniteOutput
        @test out == [-42, -42]
        @test submit(hi, first(7)) === false
        @test out == [-42, -42]
        @test submit(lo, lastrow(7)) === true
        @test out == [25, 7]
        @test allocation(out, s, hi, first(8)) == 0
        @test allocation(out, s, lo, lastrow(8)) == 0
        @test submit(hi, first(9)) === false
        @test_throws ArgumentError submit(lo, SampleMetadata(9, 0; terminal=true, corrupted=true))
        @test_throws ArgumentError submit(hi, SampleMetadata(10, 1; discontinuity=true))
        @test out == [25, 7]
        @test submit(hi, first(11)) === false
        FGA.discard!(s)
        @test_throws ArgumentError submit(hi, first(11))
        FGA.reset!(s)
        identity = FGA.SampleAcquisitionIdentity(ntuple(_ -> 0x01, 16), 1, 1)
        @test submit(hi, SampleMetadata(1, 1; acquisition_identity=identity)) === false
        @test submit(lo, SampleMetadata(2, 0; terminal=true, acquisition_identity=identity)) === true
        other = FGA.SampleAcquisitionIdentity(ntuple(_ -> 0x02, 16), 1, 2)
        next = FGA.SampleAcquisitionIdentity(identity.domain, 1, 2)
        @test submit(hi, SampleMetadata(3, 1; acquisition_identity=next)) === false
        @test_throws ArgumentError submit(lo,
            SampleMetadata(4, 0; terminal=true, acquisition_identity=other))
        @test out == [25, 7]
    end
end

@testset "Progressive residual against a 256-bit dot product" begin
    side = 40 # Cross a warp in both levels of the reduction.
    n = 2 * side^2
    x = Float32[sin(0.31 * i) for i in 1:n]
    right = Float32[cos(0.29 * i) for i in 1:n]
    fit = vcat(zeros(Float32, 4 * side + 2), 1f0, right, 0f0)
    config = CompactReconstructorF32Configuration(;
        channels=2, side, grid=1, rank=1, sparse=1, modes=1, outputs=1,
        input_schema="org.example.input/1", output_schema="org.example.output/1",
        reconstructor_schema="org.example.fit/1", initial_reconstructor=fit)
    p = prepare_algorithm(CompactReconstructorF32, config)
    reference, magnitude = setprecision(BigFloat, 256) do
        terms = BigFloat.(x) .* BigFloat.(right)
        sum(terms), sum(abs, terms)
    end
    # At most two multiply-adds, three row additions and two warp reductions.
    steps = cld(side, 32) + cld(2 * side, 32) + 10
    u = eps(Float32) / 2
    bound = steps * u / (1 - steps * u) * magnitude
    results = Float32[]
    for order in ([0, 10, 20, 30], [20, 10, 0, 30])
        s = FGA.prepare_progressive_compact(p, 10, order; row_partials=true)
        y = zeros(Float32, 1)
        for (i, offset) in enumerate(order)
            sub = vec(reshape(x, side, side, 2)[:, (offset + 1):(offset + 10), :])
            meta = SampleMetadata(7, offset; terminal=i == 4)
            @test FGA.process_compact_block!(y, s, sub, meta) === (i == 4)
        end
        @test abs(only(y) - reference) <= bound
        push!(results, only(y))
    end
    @test results[1] === results[2]
end

end
