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

end
