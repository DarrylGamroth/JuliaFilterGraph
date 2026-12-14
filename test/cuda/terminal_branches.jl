module TerminalBranchTests

using CUDA, FilterGraphAlgorithms, FilterGraphs, Test
const FG = FilterGraphs
const Ext = Base.get_extension(FG, :FilterGraphsCUDAExt)

function check_fork(graph)
    if Ext._CUDA_CAN_CAPTURE_DEPENDENCIES && CUDA.driver_version() >= v"12.3" &&
            !iszero(CUDA.attribute(CUDA.device(), CUDA.CUDACore.CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS))
        mktempdir() do dir
            path = joinpath(dir, "branches.dot")
            CUDA.CUDACore.cuGraphDebugDotPrint(graph, path, UInt32(0))
            edges = [m.captures for m in eachmatch(r"\"([^\"]+)\" -> \"([^\"]+)\"", read(path, String))]
            @test !allunique(first.(edges))
            @test !allunique(last.(edges))
        end
    end
end

function projection(name, factor)
    schema = "test/ordered-vector/1"
    return (; name, label="dense-vector-reconstructor-f32",
        config=(; input_count=2, output_count=2, input_schema=schema, output_schema=schema,
            initial_reconstructor=Float32[factor 0; 0 factor],
            reconstructor_schema="test/matrix/1"))
end

@testset "CUDA terminal branches retain ordered rejection" begin
    description = (nodes=(projection(:a, 2), projection(:b, 3),
            projection(:c, 4), projection(:d, 5)),
        links=["a:output" => "b:ordered-input", "c:output" => "d:ordered-input"],
        inputs=(x="a:ordered-input", y="c:ordered-input"),
        outputs=(u="b:output", v="d:output"))
    graph = prepare_graph(description; algorithms=(DenseVectorReconstructorF32,))
    @test (1:2, 3:4) in Ext._branch_ranges(graph.input_routes)
    captured = prepare_captured_graph(graph, CUDA.device())
    x = Float32[1, 2]
    y = Float32[3, 4]
    inputs = (; x, y)
    outputs = (u=zeros(Float32, 2), v=zeros(Float32, 2))
    GC.gc()
    @test all(values(FG.process!(outputs, captured, inputs)))
    @test outputs == (u=6x, v=20y)
    previous = deepcopy(outputs)
    for (left, right, rejected) in ((NaN32, Inf32, :a), (0f0, Inf32, :c), (NaN32, 1f0, :a))
        x[1], y[1] = left, right
        @test FG.process!(outputs, captured, inputs) isa Enum
        @test FG.rejection_context(captured).node == rejected
        @test outputs == previous
    end
    x[1], y[1] = 1f0, 2f0
    @test all(values(FG.process!(outputs, captured, inputs)))
    @test outputs == (u=6x, v=20y)
    check_fork(captured.executable.graph)
end

@testset "Progressive suffix propagates sensor rejection across both branches" begin
    path = joinpath(@__DIR__, "..", "..", "julia", "FilterGraphs", "test", "data",
        "examples", "pyramid", "readout.conf")
    schema = "pipewireao/controller-residual-error-f32/1"
    nodes = join(["""
        { type = ndarray name = $name label = dense-vector-reconstructor-f32
          config = { input_count = 3 output_count = 3
            input_schema = $schema output_schema = $schema
            initial_reconstructor = [ $k 0 0 0 $k 0 0 0 $k ]
            reconstructor_schema = test/matrix/1 } }
        """ for (name, k) in zip(("a", "b", "c", "d"), 2:5)], " ")
    links = """
        { output = "reconstruct:reconstructed" input = "a:ordered-input" }
        { output = "a:output" input = "b:ordered-input" }
        { output = "reconstruct:reconstructed" input = "c:ordered-input" }
        { output = "c:output" input = "d:ordered-input" }
        """
    config = replace(read(path, String),
        r"\]\s*links = \[" => "$nodes ] links = [ $links",
        "outputs = [ \"reconstruct:reconstructed\" ]" =>
            """outputs = [ { name = u endpoint = "b:output" } { name = v endpoint = "d:output" } ]""")
    mktemp() do file, io
        write(io, config)
        flush(io)
        owner = prepare_gpu_readout_graph(file, CUDA.device();
            algorithms=(PyramidReadoutMeasurementBlockF32, IncrementalDenseReconstructorF32,
                DenseVectorReconstructorF32))
        try
            check_fork(owner.backend.suffix_graph)
            input = ones(Float32, only(owner.input_formats).shape)
            outputs = (u=zeros(Float32, 3), v=zeros(Float32, 3))
            function frame!(seq, value)
                for i in 0:3
                    fill!(input, i == 0 ? value : 1f0)
                    metadata = SampleMetadata(seq, i; terminal=i == 3)
                    result = FG.process!(outputs, owner, (var"readout-block"=input,),
                        (var"readout-block"=metadata,))
                    i == 3 && return result
                    @test result == (u=false, v=false)
                end
            end
            @test frame!(1, 1f0) == (u=true, v=true)
            @test iszero(outputs.u)  # No preceding pyramid normalization yet.
            @test frame!(2, 1f0) == (u=true, v=true)
            @test !iszero(outputs.u)
            @test 20 .* outputs.u ≈ 6 .* outputs.v
            previous = deepcopy(outputs)
            @test frame!(3, NaN32) isa Enum
            @test FG.rejection_context(owner).node == :measure
            @test outputs == previous
            @test frame!(4, 1f0) == (u=true, v=true)
            @test FG.output_metadata(owner).u.discontinuity
        finally
            close(owner)
        end
    end
end
end
