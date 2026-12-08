length(ARGS) == 1 && only(ARGS) in ("cuda", "amdgpu") ||
    error("Usage: julia --project=<gpu-environment> test/diagnostic_capture.jl cuda|amdgpu")
const SNAPSHOT_BACKEND = Symbol(only(ARGS))

if SNAPSHOT_BACKEND === :cuda
    import CUDA
    CUDA.functional() || error("A functional CUDA device is required")
    CUDA.allowscalar(false)
    const SNAPSHOT_DEVICE = CUDA.device()
else
    import AMDGPU
    AMDGPU.functional() || error("A functional AMDGPU device is required")
    AMDGPU.allowscalar(false)
    const SNAPSHOT_DEVICE = AMDGPU.device()
end

using FilterGraphAlgorithms, FilterGraphs, Test
import FilterGraphAlgorithms: process!, reset!
import FilterGraphs: prepare_output_snapshot, snapshot_ready, try_snapshot!

function snapshot_graph(device, extent)
    schema = "test.snapshot.f32/1"
    document = (;
        nodes=(
            (; name=:sum, label="vector-linear-combination-f32",
                config=(; extent, left_scale=1, right_scale=1, schema)),
            (; name=:publish, label="vector-linear-combination-f32",
                config=(; extent, left_scale=2, right_scale=0, schema)),
        ),
        links=("sum:output" => "publish:left", "sum:output" => "publish:right"),
        inputs=(; left="sum:left", right="sum:right"),
        outputs=(; diagnostic="sum:output", command="publish:output"),
    )
    graph = prepare_graph(document; algorithms=(VectorLinearCombinationF32,))
    return prepare_captured_graph(graph, device; readback=(:command,))
end

@testset "Optional captured output snapshots ($SNAPSHOT_BACKEND)" begin
    extent = 4096
    graph = snapshot_graph(SNAPSHOT_DEVICE, extent)
    @test_throws ArgumentError prepare_output_snapshot(graph, :missing, zeros(Float32, extent))
    @test_throws ArgumentError prepare_output_snapshot(graph, :diagnostic, zeros(Float64, extent))
    @test_throws DimensionMismatch prepare_output_snapshot(graph, :diagnostic, zeros(Float32, div(extent, 2), 2))
    destination = fill(-1f0, extent)
    snapshot = prepare_output_snapshot(graph, :diagnostic, destination)
    left = zeros(Float32, extent)
    right = ones(Float32, extent)
    command = zeros(Float32, extent)
    frame!(value) = process!((; command), graph, (; left=fill!(left, value), right))
    try
        @test !try_snapshot!(snapshot)
        @test !snapshot_ready(snapshot)
        @test frame!(2f0) === (; diagnostic=true, command=true)
        @test all(==(6f0), command)
        @test all(==(-1f0), destination)
        @test try_snapshot!(snapshot)
        @test !try_snapshot!(snapshot)

        # The following command frame writes both graph-owned output buffers.
        # The requested diagnostic must describe the first of those frames.
        @test frame!(8f0) === (; diagnostic=true, command=true)
        @test all(==(18f0), command)
        @test fetch(Threads.@spawn timedwait(() -> snapshot_ready(snapshot), 5)) === :ok
        @test all(==(3f0), destination)

        @test frame!(NaN32) === VectorLinearCombinationNonFiniteInput
        @test !try_snapshot!(snapshot)
        @test all(==(3f0), destination)

        @test frame!(4f0) === (; diagnostic=true, command=true)
        @test try_snapshot!(snapshot)
        @test reset!(graph) === graph
        @test timedwait(() -> snapshot_ready(snapshot), 5) === :ok
        @test all(==(5f0), destination)
        @test !try_snapshot!(snapshot)

        @test frame!(7f0) === (; diagnostic=true, command=true)
        @test try_snapshot!(snapshot)
    finally
        close(snapshot)
    end
    @test all(==(8f0), destination)
    @test !snapshot_ready(snapshot)
    @test !try_snapshot!(snapshot)
    @test close(snapshot) === nothing
    @test close(prepare_output_snapshot(graph, :diagnostic, destination)) === nothing
end
