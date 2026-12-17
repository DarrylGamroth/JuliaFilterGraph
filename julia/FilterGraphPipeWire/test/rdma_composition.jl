module LoanCompositionTests
using Test, FilterGraphAlgorithms, FilterGraphPipeWire, FilterGraphs, PipeWireAO
include("data/support/composition_fixture.jl")
using .CompositionFixture: CompositionGateF32, composition_fixture
import FilterGraphs as FG

# Execute the ordinary CPU kernels against a table of opaque addresses. Like a
# capture, each stage can only write its own published routes.
struct LoanStage{S}
    stage::S
    arrays::Dict{UInt64,Vector{Float32}}
    routes::Dict{Symbol,Vector{Float32}}
end
FG._supports_device_frame(::LoanStage) = true
FG._reset_composition_stage!(::LoanStage) = nothing
function FG._composition_stage!(composition, stage::FG.CompositionStage, metadata,
        input, execution::LoanStage)
    if input isa FG._DeviceInput
        @test input.stream == 7
        branch = only(filter(b -> b.stage === stage, composition.branches))
        copyto!(branch.camera_buffer, execution.arrays[input.address])
    end
    return FG._composition_stage!(composition, execution.stage, metadata)
end
function FG._publish_device_stage!(execution::LoanStage, frame, present)
    for (i, name) in enumerate(keys(frame.outputs))
        present[i] && haskey(execution.routes, name) || continue
        copyto!(execution.arrays[frame.outputs[name]], execution.routes[name])
    end
end

function loan_composition(source, arrays)
    graph = source.graph
    function bind(stage)
        routes = Dict{Symbol,Vector{Float32}}()
        for (name, route) in zip(keys(source.output_formats), source.public_routes)
            FG._composition_shared_output(route, stage.indices) || continue
            routes[name] = FG._route_value(route, (), graph.node_outputs)
        end
        return FG.CompositionStage(graph, stage.indices, LoanStage(stage, arrays, routes))
    end
    inputs = source.inputs
    branches = map(source.branches) do branch
        feedback = FG._route_value(branch.returned_route, (), graph.node_outputs)
        inputs = merge(inputs, NamedTuple{(branch.feedback,)}((feedback,)))
        merge(branch, (; stage=bind(branch.stage), feedback_buffer=feedback))
    end
    return FG.PreparedComposition(graph, branches, source.shared_nodes, bind(source.shared_stage),
        source.public_routes, source.input_formats, source.output_formats, inputs,
        source.metadata, source.contributors, source.last_inputs, source.accepted,
        source.domain, source.generation, source.sequence, source.trigger, source.failed)
end

@testset "Sparse device callbacks retain corrections and skip duplicate arrivals" begin
    mktempdir() do dir
        source = FG.prepare_composition(composition_fixture(dir);
            algorithms=(FilterGraphAlgorithms.algorithms()..., CompositionGateF32))
        arrays = Dict{UInt64,Vector{Float32}}()
        graph = loan_composition(source, arrays)
        outputs = map(_ -> zeros(Float32, 1), graph.output_formats)
        a, b = Float32[0.1], Float32[0.2]
        for array in (a, b, values(outputs)...)
            arrays[UInt64(pointer(array))] = array
        end
        pool = RDMAPool(fill(4, 2 * (2 + length(outputs))))
        node = PipeWireNode(graph; device_rdma=pool, rate=100//1, connect=false)
        try
            FilterGraphPipeWire._prepare_owner(node.owner)
            buffer = parentmodule(@__MODULE__).native_callback_buffer
            for (camera, seq, expected) in ((:b, 1, 0.2f0), (:a, 1, 0.3f0),
                    (:a, 1, nothing), (:a, 2, 0.4f0))
                header = BufferHeader(UInt32(0), UInt32(0), Int64(seq), Int64(0), UInt64(seq))
                src = vcat(buffer(a; present=camera == :a, header),
                    buffer(b; present=camera == :b, header))
                dst = vcat(map(buffer, values(outputs))...)
                outputs.command[1] = NaN32
                GC.@preserve src dst begin
                    node.filter.callbacks.on_process(UInt64(7),
                        NdArrayFilterBuffers{false}(Ptr{Cvoid}(pointer(src)), UInt32(2)),
                        NdArrayFilterBuffers{true}(Ptr{Cvoid}(pointer(dst)), UInt32(length(dst))))
                end
                index = findfirst(==(:command), keys(outputs))
                flags = parentmodule(@__MODULE__).native_callback_flags(dst, index)
                @test iszero(flags) == !isnothing(expected)
                @test isnothing(expected) ? isnan(only(outputs.command)) :
                    only(outputs.command) ≈ expected
            end
            @test graph.sequence == 3
        finally
            close(node)
            close(pool)
        end
    end
end
end
