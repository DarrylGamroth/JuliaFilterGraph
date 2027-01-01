module DenseVectorReconstructionTests

using FilterGraphAlgorithms
using LinearAlgebra: mul!
using Test

import FilterGraphAlgorithms: process!

@testset "fixed-order sums and wide projections" begin
    lanes = fill(NaN, 4)
    big = 2.0^54
    @test FilterGraphAlgorithms._map_sum!(identity, lanes, [big, 1, -big, 0, 1]) == 1
    @test FilterGraphAlgorithms._map_sum!(abs2, lanes, [2.0, 3.0]) == 13
    @test FilterGraphAlgorithms._map_sum!(identity, lanes, Float64[]) == 0
    @test_throws ArgumentError FilterGraphAlgorithms._sum_lanes!(zeros(3))

    for n in (1, 2, 31, 32, 33, 256, 257)
        x = [i % 13 - 6 for i in 0:(n - 1)]
        matrix = [(r * n + i) % 17 - 8 for r in 0:2, i in 0:(n - 1)]
        result = fill(NaN32, 3)
        FilterGraphAlgorithms._wide_project!(result, Float32.(matrix), Float32.(x))
        @test result == matrix * x
    end
end

const INPUT_SCHEMA = "org.example.ao.ordered-input/1"
const OUTPUT_SCHEMA = "org.example.ao.reconstructed-output/1"
const RECONSTRUCTOR_SCHEMA = "org.example.ao.dense-reconstructor/1"

function prepared_fixture(; reconstructor=Float32[1, 10, 100, -1, -10, -100], coefficient_storage="fp32", input_count=3, output_count=2)
    return prepare_algorithm(
        DenseVectorReconstructorF32,
        DenseVectorReconstructorF32Configuration(
            input_count=input_count,
            output_count=output_count,
            initial_reconstructor=reconstructor,
            coefficient_storage=coefficient_storage,
            input_schema=INPUT_SCHEMA,
            output_schema=OUTPUT_SCHEMA,
            reconstructor_schema=RECONSTRUCTOR_SCHEMA,
        ),
    )
end

function process_allocation_bytes(output, prepared, input)
    return @allocated process!(output, prepared, input)
end

@testset "Tip-tilt projects both axes before rounding the actuator command" begin
    prepared = prepare_algorithm(DenseVectorReconstructorF32,
        DenseVectorReconstructorF32Configuration(
            input_count=2, output_count=2, initial_reconstructor=nothing,
            input_schema=TIP_TILT_OPD_COEFFICIENTS_M_V1,
            output_schema=REQUESTED_PDM_COMMAND_OPD_M_V1,
            reconstructor_schema=TIP_TILT_TO_ACTUATORS_V1,
        ))
    matrix = Float32[-0.1 -0.6; 2 -2]
    replace_parameter!(prepared, :reconstructor, matrix)
    output = zeros(Float32, 2)
    input = ones(Float32, 2)
    for sign in (1f0, -1f0)
        fill!(input, sign * floatmax(Float32))
        @test isnothing(process!(output, prepared, input))
        @test output == Float32.(BigFloat.(matrix) * BigFloat.(input))
        @test sign * ldexp(0.3f0, 128) - first(output) == sign * Inf32
    end
    @test process!(output, prepared, Float32[floatmax(Float32), 0]) === DenseReconstructionNonFiniteOutput
    @test process!(output, prepared, Float32[floatmax(Float32), NaN]) === DenseReconstructionNonFiniteInput
    @test isnothing(process!(output, prepared, Float32[1, 0]))
    @test output == matrix[:, 1]
    @test process_allocation_bytes(output, prepared, input) == 0
end

@testset "Centroid residuals and native mirror feedback accumulate in Float64" begin
    for (columns, src, dst) in (
        (2, CENTER_OF_GRAVITY_OFFSET_V1, CONTROLLER_RESIDUAL_ERROR_V1),
        (69, NATIVE_PDM_CONSTRAINT_FEEDBACK_V1, CONTROLLER_CONSTRAINT_FEEDBACK_V1),
    )
        function prepare(input_schema, output_schema)
            return prepare_algorithm(DenseVectorReconstructorF32,
                DenseVectorReconstructorF32Configuration(;
                    input_count=columns, output_count=2, initial_reconstructor=nothing,
                    input_schema, output_schema, reconstructor_schema=RECONSTRUCTOR_SCHEMA,
                ))
        end
        prepared = prepare(src, dst)
        matrix = zeros(Float32, 2, columns)
        matrix[1, 1] = 2
        matrix[1, end] = -2
        if columns > 2
            # The first pair at stride 16 cancels before the unit is added.
            matrix[2, [1, 2, 17]] .= (2.0f0^60, 1f0, -2.0f0^60)
        end
        replace_parameter!(prepared, :reconstructor, matrix)
        input = ones(Float32, columns)
        output = zeros(Float32, 2)
        @test isnothing(process!(output, prepared, input))
        @test output == Float32.(BigFloat.(matrix) * BigFloat.(input))
        @test process_allocation_bytes(output, prepared, input) == 0
        fill!(input, 0f0)
        input[1] = input[end] = floatmax(Float32)
        if columns > 2
            input[17] = floatmax(Float32)
        end
        @test isnothing(process!(output, prepared, input))
        @test iszero(output)
        input[end] = 0
        @test process!(output, prepared, input) === DenseReconstructionNonFiniteOutput
        input[end] = Inf32
        @test process!(output, prepared, input) === DenseReconstructionNonFiniteInput
        for other in (prepare(src, src), prepare(dst, dst))
            replace_parameter!(other, :reconstructor, matrix)
            @test other.plan.matrix isa Matrix{Float32}
        end
    end
end

@testset "dense vector reconstruction declares explicit ordered-vector formats" begin
    prepared = prepared_fixture()

    @test algorithm_label(DenseVectorReconstructorF32) ==
          "dense-vector-reconstructor-f32"
    @test FilterGraphAlgorithms.algorithm_failure_type(DenseVectorReconstructorF32) ===
          DenseReconstructionFailure
    @test algorithm_operation(DenseVectorReconstructorF32) isa DenseF32Operation
    @test capture_support(DenseVectorReconstructorF32, nothing) isa NoCapture
    fields = algorithm_configuration(DenseVectorReconstructorF32)
    @test map(field -> field.name, fields) == (
        :input_count,
        :output_count,
        :initial_reconstructor,
        :input_schema,
        :output_schema,
        :reconstructor_schema,
        :coefficient_storage,
    )
    @test all(
        field -> field.update isa GraphRebuildConfiguration,
        (fields[1], fields[2], fields[4], fields[5], fields[6], fields[7]),
    )
    @test fields[3].update isa ConstructionConfiguration

    ports = algorithm_ports(DenseVectorReconstructorF32)
    @test map(port -> port.name, ports) == (
        Symbol("ordered-input"),
        :output,
        :reconstructor,
    )
    @test ports[2].metadata_source === Symbol("ordered-input")
    @test ports[3].role isa FilterGraphAlgorithms.SparseParameter
    formats = algorithm_formats(prepared)
    @test getproperty.(formats, :shape) == ((3,), (2,), (2, 3))
    @test getproperty.(formats, :schema) == (
        INPUT_SCHEMA,
        OUTPUT_SCHEMA,
        RECONSTRUCTOR_SCHEMA,
    )
    @test prepared.plan.matrix == Float32[1 10 100; -1 -10 -100]
end

@testset "dense vector reconstruction preserves declared order and replacement atomicity" begin
    prepared = prepared_fixture()
    input = Float32[2, 3, 4]
    output = zeros(Float32, 2)

    @test process!(output, prepared, input) === nothing
    @test output == Float32[432, -432]

    replacement = Float32[2 3 5; -2 4 1]
    @test replace_parameter!(prepared, "reconstructor", replacement) === prepared
    @test process!(output, prepared, input) === nothing
    @test output == Float32[33, 12]

    accepted_plan = prepared.plan
    accepted_output = copy(output)
    @test_throws DimensionMismatch replace_parameter!(
        prepared,
        :reconstructor,
        zeros(Float32, 2, 2),
    )
    @test prepared.plan === accepted_plan
    @test_throws ArgumentError replace_parameter!(
        prepared,
        :reconstructor,
        Float32[1 NaN 0; 0 1 0],
    )
    @test prepared.plan === accepted_plan
    @test process!(output, prepared, input) === nothing
    @test output == accepted_output
end

@testset "dense vector reconstruction keeps FP16 storage across parameter replacement" begin
    prepared = prepared_fixture(; coefficient_storage="fp16", reconstructor=nothing)
    @test prepared.plan.matrix.coefficients isa Matrix{Float16}
    input = Float32[2, 3, 4]
    output = zeros(Float32, 2)
    @test process!(output, prepared, input) === nothing
    @test all(iszero, output)

    replacement = Float32[2 3 5; -2 4 1]
    @test replace_parameter!(prepared, "reconstructor", replacement) === prepared
    @test prepared.plan.matrix.coefficients isa Matrix{Float16}
    @test process!(output, prepared, input) === nothing
    @test output == Float32[33, 12]
    @test process_allocation_bytes(output, prepared, input) == 0
    @test_throws ArgumentError prepared_fixture(; coefficient_storage="bf16")
end

@testset "dense vector reconstruction rejects nonfinite input atomically" begin
    prepared = prepared_fixture()
    input = Float32[2, NaN, 4]
    output = fill(71.0f0, 2)

    @test process!(output, prepared, input) === DenseReconstructionNonFiniteInput
    @test output == fill(71.0f0, 2)
end

@testset "dense validity checks cover the full input and output" begin
    n = 65
    prepared = prepared_fixture(; input_count=n, output_count=1, reconstructor=ones(Float32, n))
    storage = ones(Float32, 2n)
    for input in (ones(Float32, n), view(storage, 2n:-2:2))
        output = Float32[71]
        for (i, value) in ((1, NaN32), (n ÷ 2, Inf32), (n, -Inf32))
            input[i] = value
            @test process!(output, prepared, input) === DenseReconstructionNonFiniteInput
            @test only(output) == 71f0
            input[i] = 1f0
        end
        @test process!(output, prepared, input) === nothing
        @test only(output) == Float32(n)
    end

    coefficients = ones(Float32, n)
    coefficients[end] = floatmax(Float32)
    projection = prepared_fixture(; input_count=1, output_count=n, reconstructor=coefficients)
    output = zeros(Float32, n)
    @test process!(output, projection, Float32[2]) === DenseReconstructionNonFiniteOutput
    @test all(==(2f0), @view output[1:end-1])
    @test last(output) == Inf32
end

@testset "dense vector reconstruction accepts views with zero warmed host allocations" begin
    prepared = prepared_fixture()
    input_storage = Float32[2, 0, 3, 0, 4, 0]
    output_storage = fill(71.0f0, 4)
    input = @view input_storage[1:2:5]
    output = @view output_storage[1:2:3]

    @test process!(output, prepared, input) === nothing
    @test output == Float32[432, -432]
    @test output_storage[2:2:4] == fill(71.0f0, 2)
    @test process_allocation_bytes(output, prepared, input) == 0
    @test @inferred(Union{Nothing,DenseReconstructionFailure}, process!(output, prepared, input)) ===
          nothing

    @test_throws ArgumentError process!(
        @view(input_storage[1:2]),
        prepared,
        @view(input_storage[1:3]),
    )
    @test_throws DimensionMismatch process!(output, prepared, zeros(Float32, 2))
end

@testset "packed rows follow calibration replacement and preserve failures" begin
    rows, columns = 8, 8192
    matrix = zeros(Float32, rows, columns)
    matrix[3, :] .= 0.5f0
    matrix[6, :] .= -2f0
    initial = prepared_fixture(; input_count=columns, output_count=rows,
        reconstructor=vec(permutedims(matrix)))
    prepared = prepared_fixture(; input_count=columns, output_count=rows, reconstructor=nothing)
    @test isnothing(prepared.plan.execution)
    replace_parameter!(prepared, :reconstructor, matrix)
    @test initial.plan.execution.active_rows == prepared.plan.execution.active_rows == [3, 6]
    packed = prepared.plan.execution
    scratch = prepared.workspace.packed_output
    x = ones(Float32, columns)
    y = zeros(Float32, rows)
    expected = similar(y)
    @test process!(y, prepared, x) === nothing
    @test y == mul!(expected, matrix, x)
    @test process_allocation_bytes(y, prepared, x) == 0

    for value in (NaN32, Inf32, -Inf32)
        x[end] = value
        fill!(y, 71f0)
        @test process!(y, prepared, x) === DenseReconstructionNonFiniteInput
        @test all(==(71f0), y)
    end
    fill!(x, floatmax(Float32))
    @test process!(y, prepared, x) === DenseReconstructionNonFiniteOutput
    @test isequal(y, mul!(expected, matrix, x))
    for value in (0f0, -0f0, nextfloat(0f0))
        fill!(x, value)
        @test process!(y, prepared, x) === nothing
        @test isequal(y, mul!(expected, matrix, x))
    end
    fill!(x, 1f0)
    @test_throws ArgumentError process!(view(packed.coefficients, 1:rows), prepared, x)

    # Indexed outputs may repeat a location. Preserve the dense write semantics.
    indices = [1, 2, 3, 3, 1, 4, 4, 2]
    indirect = view(zeros(Float32, rows), indices)
    oracle = view(zeros(Float32, rows), indices)
    @test process!(indirect, prepared, x) === nothing
    mul!(oracle, matrix, x)
    @test isequal(parent(indirect), parent(oracle))
    inp = view(prepared.plan.matrix, 3, :) # shared read-only coefficients
    @test process!(y, prepared, inp) === nothing
    @test y == mul!(expected, matrix, inp)

    calibrated = prepared.plan
    bad = copy(matrix)
    bad[1, 1] = NaN32
    @test_throws ArgumentError replace_parameter!(prepared, :reconstructor, bad)
    @test prepared.plan === calibrated
    for replacement in (ones(Float32, rows, columns), zeros(Float32, rows, columns))
        replace_parameter!(prepared, :reconstructor, replacement)
        @test isnothing(prepared.plan.execution)
        @test process!(y, prepared, x) === nothing
        @test y == mul!(expected, replacement, x)
    end

    contiguous = zeros(Float32, rows, columns)
    contiguous[3, 2] = 3f0
    contiguous[3, end] = -2f0
    contiguous[4, 3] = 5f0
    contiguous[4, end-1] = 4f0
    replace_parameter!(prepared, :reconstructor, contiguous)
    @test prepared.plan.execution.active_rows == [3, 4]
    @test size(prepared.plan.execution.coefficients) == (columns, 2)
    strided_input = view(zeros(Float32, 2columns), 2columns:-2:2)
    strided_input[[2, 3, columns - 1, columns]] .= Float32[-1, 2, 3, 4]
    output_storage = fill(71f0, 2rows)
    strided_output = view(output_storage, 2:2:2rows)
    @test process!(strided_output, prepared, strided_input) === nothing
    @test isequal(strided_output, Float32[0, 0, -11, 22, 0, 0, 0, 0])
    @test all(==(71f0), view(output_storage, 1:2:2rows))
    @test process_allocation_bytes(strided_output, prepared, strided_input) == 0

    near_dense = copy(matrix)
    near_dense[[1, 2, 4], :] .= 1f0
    replace_parameter!(prepared, :reconstructor, near_dense)
    @test size(prepared.plan.execution.coefficients) == (5, columns)
    @test process!(y, prepared, x) === nothing
    @test y == mul!(expected, near_dense, x)
    @test process_allocation_bytes(y, prepared, x) == 0

    matrix[7, :] .= 1f0
    replace_parameter!(prepared, :reconstructor, matrix)
    @test prepared.plan.execution.active_rows == [3, 6, 7]
    @test prepared.workspace.packed_output === scratch
    @test process!(y, prepared, x) === nothing
    @test y == mul!(expected, matrix, x)
    @test process_allocation_bytes(y, prepared, x) == 0
    prior_mode = get_zero_subnormals()
    prior_rounding = Base.Rounding.rounding_raw(Float32)
    try
        fill!(x, -1f0)
        for flush in (true, false), mode in (RoundDown, RoundNearest)
            set_zero_subnormals(flush)
            Base.Rounding.setrounding_raw(Float32, Base.Rounding.to_fenv(mode))
            @test process!(y, prepared, x) === nothing
            @test isequal(y, mul!(expected, matrix, x))
        end
    finally
        Base.Rounding.setrounding_raw(Float32, prior_rounding)
        set_zero_subnormals(prior_mode)
    end
    matrix[1, 1] = -0f0
    replace_parameter!(prepared, :reconstructor, matrix)
    @test isnothing(prepared.plan.execution)
end

@testset "dense vector reconstruction validates preparation" begin
    @test_throws ArgumentError prepare_algorithm(
        DenseVectorReconstructorF32,
        DenseVectorReconstructorF32Configuration(
            input_count=0,
            output_count=2,
            initial_reconstructor=nothing,
            input_schema=INPUT_SCHEMA,
            output_schema=OUTPUT_SCHEMA,
            reconstructor_schema=RECONSTRUCTOR_SCHEMA,
        ),
    )
    @test_throws ArgumentError prepare_algorithm(
        DenseVectorReconstructorF32,
        DenseVectorReconstructorF32Configuration(
            input_count=3,
            output_count=2,
            initial_reconstructor=nothing,
            input_schema="invalid-schema",
            output_schema=OUTPUT_SCHEMA,
            reconstructor_schema=RECONSTRUCTOR_SCHEMA,
        ),
    )
end

@testset "dense vector reconstruction public API exports" begin
    for name in (
        :DenseVectorReconstructorF32,
        :DenseVectorReconstructorF32Configuration,
    )
        @test Base.isexported(FilterGraphAlgorithms, name)
    end
end

end
