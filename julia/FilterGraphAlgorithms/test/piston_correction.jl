module PistonCorrectionTests

using FilterGraphAlgorithms
using FilterGraphAlgorithms: process!
using Test

function neighbours()
    c = NeighbourRegularizationF32Configuration(widths=[1, 2, 1], indices=[1, 0, 2, 1],
        increment_schema="example.increment/1", adopted_schema="example.adopted/1",
        calibration_schema="example.neighbours/1",
        initial_calibration=Float32[1, 0.25, 0.75, 1, 2, 1, 2])
    return prepare_algorithm(NeighbourRegularizationF32, c)
end

function piston()
    c = DifferentialPistonF32Configuration(actuators=3, measurements=2, modes=2,
        increment_schema="example.increment/1", measurement_schema="example.measurements/1",
        calibration_schema="example.piston/1",
        initial_calibration=Float32[2, -1, 1, 3, 1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 1, 0])
    return prepare_algorithm(DifferentialPistonF32, c)
end

allocations(out, p, y, x) = @allocated process!(out, p, y, x)

@testset "Neighbour and differential piston declarations" begin
    y = Float32[1, 2, -3]
    u = Float32[3, 0, 1]
    x = Float32[2, -1]
    tmp, out = similar(y), similar(y)
    a, b = neighbours(), piston()
    @test isnothing(process!(tmp, a, y, u))
    @test tmp == [1, 0.5, -1]
    @test isnothing(process!(out, b, tmp, x))
    @test out == [2, -6, -1]
    @test allocations(tmp, a, y, u) == 0
    @test allocations(out, b, tmp, x) == 0
    huge = floatmax(Float32)
    @test process!(tmp, a, y, Float32[huge, -huge, 0]) === DenseReconstructionNonFiniteOutput
    @test process!(out, b, tmp, Float32[huge, NaN]) === DenseReconstructionNonFiniteInput
    @test process!(out, b, tmp, Float32[huge, 0]) === DenseReconstructionNonFiniteOutput
    @test tmp == [1, 0.5, -1] && out == [2, -6, -1]
    @test_throws ArgumentError process!(y, a, y, u)
    @test_throws ArgumentError process!(b.workspace.candidate, b, tmp, x)
    @test_throws ArgumentError replace_parameter!(a, :calibration, zeros(Float32, 7))
    @test_throws ArgumentError replace_parameter!(b, :calibration, fill(NaN32, 16))
    @test isnothing(process!(out, b, tmp, x))
    @test out == [2, -6, -1]
    replace_parameter!(a, :calibration, Float32[1, 0.25, 0.75, 1, 8, 8, 8])
    @test isnothing(process!(tmp, a, y, u)) && tmp == y
    replace_parameter!(b, :calibration, zeros(Float32, 16))
    @test isnothing(process!(out, b, tmp, x)) && out == y
    @test_throws ArgumentError NeighbourRegularizationPlan([1, 1], [0, 0], ones(2), zeros(2))
    @test_throws ArgumentError NeighbourRegularizationPlan([1, 1], [1, 0], ones(2), [0., -1.])
    @test_throws DimensionMismatch DifferentialPistonPlan(ones(1, 1), ones(2, 1), ones(1, 2))
end

@testset "Ordered reference, boundary and cancellation" begin
    setprecision(BigFloat, 256) do
        for T in (Float32, Float64, BigFloat)
            a = NeighbourRegularizationPlan([1, 1], [1, 0], ones(T, 2), T[2, 2])
            b = DifferentialPistonPlan(T[1 2], T[0.5 -0.5], reshape(T[1, -1], 2, 1))
            v = zeros(T, 2)
            y = T[1, -1]
            @test isnothing(process!(v, PistonCorrectionWorkspace(a), a, y, zeros(T, 2)))
            @test v == y
            @test isnothing(process!(v, PistonCorrectionWorkspace(a), a, y, T[1, -1]))
            @test v == -y
            x = T[2, -1]
            @test isnothing(process!(v, PistonCorrectionWorkspace(b), b, y, x))
            @test iszero(v)
        end
    end
end

@testset "Tracking readouts preserve the binary reduction and previous output" begin
    plan = DifferentialPistonPlan(ones(Float32,1,3), Float32[1 0], reshape(Float32[1,0],2,1))
    x = Float32[2^24, 1, -2^24]
    y, u = Float32[2,3], Float32[-5,4]
    out, work = zeros(Float32,1,3), zeros(Float32,515)
    project! = FilterGraphAlgorithms.tracking_projections!
    @test isnothing(project!(out, work, plan, x, y, u))
    @test out == Float32[1 2 -5]
    @test_throws DimensionMismatch project!(out, work, plan, x[1:2], y, u)
    @test_throws ArgumentError project!(out, work, plan, view(work,1:3), y, u)
    x[1] = Inf32
    @test project!(out, work, plan, x, y, u) == FilterGraphAlgorithms.DenseReconstructionNonFiniteInput
    fill!(x, floatmax(Float32))
    @test project!(out, work, plan, x, y, u) == FilterGraphAlgorithms.DenseReconstructionNonFiniteOutput
    @test out == Float32[1 2 -5]
end

end
