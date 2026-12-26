module LocalFilterBankTests

using FilterGraphAlgorithms
using FilterGraphAlgorithms: process!
using Test

function fixture()
    config = LocalFilterBankF32Configuration(; input_count=4, widths=[2, 1],
        ranks=[2, 1], indices=[2, 0, 2], input_schema="example.x/1",
        output_schema="example.y/1", coefficient_schema="example.bank/1",
        initial_coefficients=nothing)
    return prepare_algorithm(LocalFilterBankF32, config)
end

allocations(y, p, x) = @allocated process!(y, p, x)

@testset "Local filter geometry, replacement and recovery" begin
    p = fixture()
    x = Float32[4, 1, 2, 3]
    y = ones(Float32, 3)
    @test isnothing(process!(y, p, x))
    @test iszero(y)
    weights = Float32[1, 2, 3, 4, -2]
    replace_parameter!(p, :coefficients, weights)
    fill!(weights, 0)
    @test isnothing(process!(y, p, x))
    @test y == [14, 20, -4]
    @test allocations(y, p, x) == 0
    @test_throws ArgumentError replace_parameter!(p, :coefficients, fill(NaN32, 5))
    @test process!(y, p, Float32[4, 1, 2, NaN]) === LocalFilterNonFiniteInput
    @test process!(y, p, fill(floatmax(Float32), 4)) === LocalFilterNonFiniteOutput
    @test y == [14, 20, -4]
    @test isnothing(process!(y, p, x))
    @test y == [14, 20, -4]
    @test_throws DimensionMismatch LocalFilterBankPlan(2, [2], [2], [1, 0], [0.0])
    @test_throws ArgumentError LocalFilterBankPlan(1, [1], [1], [1], [0.0])
    @test_throws ArgumentError LocalFilterBankPlan(1, [1], [0], [0], Float64[])
    @test_throws OverflowError LocalFilterBankPlan(1, [typemax(Int)], [2], Int[], Float64[])
    plan = LocalFilterBankPlan(1, [1], [1], [0], [1.0])
    work = LocalFilterBankWorkspace(plan)
    @test_throws ArgumentError process!(work.candidate, work, plan, [1.0])
end

@testset "SIMD gathers and unaligned blocks" begin
    p = LocalFilterBankPlan(3, [1, 2], [1, 8], [2, 1, 0], Float32.(1:17))
    w = LocalFilterBankWorkspace(p)
    y = fill(0f0, 9)
    x = view(Float32[1, 0, 2, 0, 3], 1:2:5)
    @test isnothing(@inferred LocalFilterBankFailure process!(y, w, p, x))
    @test y == vcat(3, 2 .* (2:9) .+ (10:17))
    p.indices[3] = 3
    @test_throws BoundsError process!(y, w, p, x)
    p.indices[3] = 0
    pop!(p.coefficients)
    @test_throws DimensionMismatch process!(y, w, p, x)
    @test y == vcat(3, 2 .* (2:9) .+ (10:17))
end

@testset "Independent SIMD lanes and general scalar types" begin
    setprecision(BigFloat, 256) do
        for T in (Float32, Float64, BigFloat), r in (1, 4, 7, 8, 12, 16, 124)
            δ = T(2)^(-13)
            x = T[1, 1-δ]
            weights = vcat(fill(-one(T), r), [one(T)+i*δ for i in 1:r])
            p = LocalFilterBankPlan(2, [2], [r], [0, 1], weights)
            w = LocalFilterBankWorkspace(p)
            y = zeros(T, r)
            @test isnothing(process!(y, w, p, x))
            @test y == [T(BigFloat(z)*BigFloat(x[2])-1) for z in weights[r+1:end]]
            @test y[1] == -δ^2
        end
    end
end
end
