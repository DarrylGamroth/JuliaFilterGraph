module ReconstructorOperatorTests

using FilterGraphAlgorithms, LinearAlgebra, SparseArrays, Test
const FGA = FilterGraphAlgorithms

function prepared(A; rows=3, columns=3, storage="fp32")
    config = DenseVectorReconstructorF32Configuration(input_count=columns, output_count=rows,
        initial_reconstructor=A, coefficient_storage=storage, input_schema="test.input/1",
        output_schema="test.output/1", reconstructor_schema="test.reconstructor/1")
    return prepare_algorithm(DenseVectorReconstructorF32, config)
end

@testset "owned calibrated operators and matrix replacement" begin
    x = Float32[-0.0, -nextfloat(0f0), 3]
    y = zeros(Float32, 3)
    q = prepared(nothing)
    scalar = prepared(-2f0 * I)
    @test scalar.plan.matrix.scale === -2f0
    @test FGA.process!(y, scalar, x) === nothing
    @test isequal(y, -2f0 .* x)
    @test_throws DimensionMismatch prepared(I; columns=4)
    @test_throws ArgumentError prepared(Inf32 * I)

    gains = Float32[2, -0.25, -3]
    diagonal = Diagonal(copy(gains))
    replace_parameter!(q, :reconstructor, diagonal)
    diagonal.diag .= 0
    @test q.plan.matrix isa Diagonal
    @test FGA.process!(y, q, x) === nothing
    @test isequal(y, gains .* x)
    @test_throws ArgumentError FGA.process!(q.plan.matrix.diag, q, x)
    @test_throws ArgumentError replace_parameter!(q, :reconstructor, Diagonal(Float32[Inf, 0, 1]))
    @test q.plan.matrix.diag == gains

    A = sparse(1:3, [3, 1, 3], ones(Float32, 3), 3, 3)
    replace_parameter!(q, :reconstructor, A)
    A.nzval .= 0
    @test q.plan.matrix.columns == [3, 1, 3]
    @test FGA.process!(y, q, x) === nothing
    @test isequal(y, x[[3, 1, 3]])
    x[2] = NaN
    @test FGA.process!(y, q, x) === DenseReconstructionNonFiniteInput
    @test isequal(y, Float32[3, -0.0, 3])

    replace_parameter!(q, :reconstructor, fill(2f0, 3, 3))
    @test q.plan.matrix isa Matrix{Float32}
    @test FGA.process!(y, q, ones(Float32, 3)) === nothing
    @test y == fill(6f0, 3)
end

@testset "recognize exact wire coefficients on every binding" begin
    q = prepared([2, 0, 0, 0, 2, 0, 0, 0, 2]; storage="structured-fp32")
    @test q.plan.matrix.scale === 2f0
    replace_parameter!(q, :reconstructor, Matrix(Diagonal(Float32[-0.0, 2, 0])))
    @test q.plan.matrix isa Diagonal
    y = ones(Float32, 3)
    x = Float32[1, floatmax(Float32), -1]
    @test FGA.process!(y, q, x) === DenseReconstructionNonFiniteOutput
    @test isequal(y, Float32[-0.0, Inf, -0.0])
    replace_parameter!(q, :reconstructor, Float32[0 0 1; 1 0 0; 1 0 0])
    @test q.plan.matrix.columns == [3, 1, 1]
    A = Float32[1 -0.0 0; 0 1 0; 0 0 1]
    replace_parameter!(q, :reconstructor, A)
    @test q.plan.matrix isa Matrix
    @test isequal(q.plan.matrix, A)
    for A in (Float32[1 1 0; 0 1 0; 0 0 1], Float32[0 1 0; 0 0 0; 0 0 1])
        replace_parameter!(q, :reconstructor, sparse(A))
        @test q.plan.matrix isa Matrix
        @test q.plan.matrix == A
    end
    @test_throws ArgumentError replace_parameter!(q, :reconstructor, sparse(1:3, 1:3, Float32[1, NaN, 2]))
    rectangular = prepared(Float32[0, 1, 0, 0, 1, 0]; rows=2, storage="structured-fp32")
    @test size(rectangular.plan.matrix) == (2, 3)
    @test rectangular.plan.matrix.columns == [2, 2]
    @test prepared(spdiagm(Float32[1, 0, -2])).plan.matrix isa Diagonal
end

@testset "a compact calibration does not require a dense cold copy" begin
    n = 512
    q = prepared(nothing; rows=n, columns=n, storage="structured-fp32")
    @test q.plan.matrix.scale === 0f0
    A = Matrix(Diagonal(ones(Float32, n)))
    A[1, 1] = -2f0
    replace_parameter!(q, :reconstructor, A)
    @test q.plan.matrix isa Diagonal
    @test (@allocated replace_parameter!(q, :reconstructor, A)) < sizeof(A) ÷ 4
    A[1, 1] = 12f0
    @test first(q.plan.matrix.diag) == -2f0
end

end
