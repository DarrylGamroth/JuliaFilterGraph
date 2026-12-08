module GraphDocumentServiceTests
using Test, FilterGraphPipeWire, FilterGraphs, FilterGraphAlgorithms
include(joinpath(@__DIR__, "..", "data", "support", "composition_fixture.jl"))
using .CompositionFixture: CompositionGateF32, composition_fixture

# Count reads at the same path interface used by the service and the file preparers.
mutable struct CountedPath <: AbstractString
    path::String
    reads::Int
end
CountedPath(path) = CountedPath(path, 0)
Base.ncodeunits(p::CountedPath) = ncodeunits(p.path)
Base.codeunit(p::CountedPath) = UInt8
Base.codeunit(p::CountedPath, i::Integer) = codeunit(p.path, i)
Base.isvalid(p::CountedPath, i::Integer) = isvalid(p.path, i)
Base.iterate(p::CountedPath, i::Integer=1) = iterate(p.path, i)
function Base.read(p::CountedPath, ::Type{String})
    p.reads += 1
    return read(p.path, String)
end

@testset "service reads the top-level graph once" begin
    for (file, execution, owner) in (
        ("leaky-graph.conf", :complete_frame, FilterGraphs.PreparedGraph),
        ("pixel-pyramid-row.conf", :row_block, FilterGraphs.PreparedCpuProgressiveGraph),
    )
        path = CountedPath(joinpath(@__DIR__, "data", file))
        graph = FilterGraphPipeWire.prepare_service_graph(path; execution)
        try
            @test graph isa owner
            @test path.reads == 1
        finally
            FilterGraphPipeWire.close_execution(graph)
        end
    end
end

@testset "service controller feedback ports" begin
    path = joinpath(@__DIR__, "..", "data", "captured-controller-feedback.conf")
    pair = :right => :next
    graph = FilterGraphPipeWire.prepare_service_graph(path)
    try
        node = PipeWireNode(graph; feedback=pair, connect=false)
        try
            @test keys(node.owner.feedback.public_input_bindings) == (:left,)
            @test keys(node.owner.feedback.public_output_bindings) == (:command,)
        finally
            close(node)
        end
    finally
        FilterGraphPipeWire.close_execution(graph)
    end

    @test_throws ArgumentError("for CPU execution, supply feedback when constructing the PipeWireNode") FilterGraphPipeWire.prepare_service_graph(
        path; feedback=pair)
    for backend in (:amdgpu, :cuda)
        @test_throws ArgumentError("feedback input 'missing' is not a Graph data input") FilterGraphPipeWire.prepare_service_graph(
            path; capture_backend=backend, feedback=:missing => :next)
        @test_throws ArgumentError("feedback output 'missing' is not a Graph data output") FilterGraphPipeWire.prepare_service_graph(
            path; capture_backend=backend, feedback=:right => :missing)
    end
end

@testset "composition paths are relative to the descriptor" begin
    mktempdir() do directory
        descriptor = composition_fixture(mkpath(joinpath(directory, "config")))
        mv(joinpath(dirname(descriptor), "shared.conf"), joinpath(directory, "shared.conf"))
        write(descriptor, replace(read(descriptor, String), "shared = shared.conf" => "shared = ../shared.conf"))
        declarations = (FilterGraphAlgorithms.algorithms()..., CompositionGateF32)
        options = FilterGraphPipeWire.parse_arguments(["--graph", descriptor, "--execution", "complete-frame", "--check"])
        path = CountedPath(relpath(descriptor))
        prepared = FilterGraphPipeWire._prepare_service_graph(merge(options, (; graph=path)); declarations)
        @test path.reads == 1
        @test prepared isa FilterGraphs.PreparedComposition
        @test keys(FilterGraphs.parameter_formats(prepared)) == (Symbol("a-reference"),)
        @test FilterGraphPipeWire.close_execution(prepared) === nothing
        feedback_options = FilterGraphPipeWire.parse_arguments(["--graph", descriptor, "--check", "--feedback", "a-feedback", "a-returned"])
        @test_throws ArgumentError FilterGraphPipeWire._prepare_service_graph(feedback_options; declarations)
        @test_throws ArgumentError FilterGraphPipeWire.prepare_service_graph(descriptor; execution=:row_block)
        original = read(descriptor, String)
        write(descriptor, replace(original, "shared = ../shared.conf" => "shared = ../shared.conf unknown = true"))
        @test_throws FilterGraphs.GraphConfigurationError FilterGraphPipeWire._prepare_service_graph(options; declarations)
        write(descriptor, original)
        write(joinpath(dirname(descriptor), "a.conf"), "filter.graph = { nodes = [] }")
        @test_throws FilterGraphs.GraphConfigurationError FilterGraphPipeWire._prepare_service_graph(options; declarations)
    end
end

@testset "row-worker overrides and invalid file declarations" begin
    # Use a graph with a real incremental reconstructor so worker placement is observable.
    example = joinpath(pkgdir(FilterGraphs), "test", "data", "examples", "shack-hartmann", "progressive.conf")
    mktempdir() do dir
        path = joinpath(dir, "row.conf")
        config = replace(read(example, String), "row_workers = 0" =>
            "row_workers = 2 worker_thread_ids = [1 2] matrix_layout = sharded")
        write(path, config)
        @test_throws FilterGraphs.GraphConfigurationError FilterGraphPipeWire.prepare_service_graph(path)
        graph = FilterGraphPipeWire.prepare_service_graph(path; execution=:row_block)
        try
            @test isempty(FilterGraphs.cpu_progressive_counters(graph))
        finally
            FilterGraphPipeWire.close_execution(graph)
        end

        ids = [last(FilterGraphs.ThreadPinning.threadids(; threadpool=:default))]
        graph = FilterGraphPipeWire.prepare_service_graph(path; execution=:row_block,
            workers=1, matrix_layout=:shared, worker_thread_ids=ids)
        try
            executor = FilterGraphs._cpu_dense_executor(last(graph.graph.nodes))
            @test length(executor.tasks) == 1
            @test executor.worker_thread_ids == ids
            @test executor.matrix_layout isa FilterGraphs.CpuSharedMatrix
        finally
            FilterGraphPipeWire.close_execution(graph)
        end
        @test_throws ArgumentError FilterGraphPipeWire.prepare_service_graph(path;
            execution=:row_block, workers=2, worker_thread_ids=ids)

        # Even an overridden declaration must parse and validate before parameter adoption.
        write(path, replace(config, "row_workers = 2" => "row_workers = -1"))
        @test_throws FilterGraphs.GraphConfigurationError FilterGraphPipeWire.prepare_service_graph(path;
            execution=:row_block, workers=0, initial_parameters=_ -> error("invalid graph reached parameter adoption"))
        write(path, "filter.graph = {")
        @test_throws FilterGraphs.GraphConfigurationError FilterGraphPipeWire.prepare_service_graph(path)
    end
end
end
