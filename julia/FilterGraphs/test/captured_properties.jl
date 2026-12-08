using FilterGraphAlgorithms
using FilterGraphs
using Test

import FilterGraphAlgorithms: process!, reset!

include("captured_fixture.jl")

struct TestCapturedIntegrator{O,I}
    output::O
    input::I
    closed::Vector{Bool}
end

FilterGraphAlgorithms.capture_support(::Type{LeakyIntegratorF32}, ::TestCapturedDevice) =
    SupportsCapture()

function FilterGraphAlgorithms.prepare_capture(
    ::CompleteTransition,
    ::TestCapturedDevice,
    prepared::FilterGraphAlgorithms.PreparedAlgorithm{LeakyIntegratorF32},
    outputs::Tuple,
    inputs::Tuple,
    frame_status,
    node_index::Int32,
)
    return TestCapturedIntegrator(only(outputs), only(inputs), [prepared.plan.closed])
end

FilterGraphAlgorithms.captured_closed_buffer(adapter::TestCapturedIntegrator) = adapter.closed
FilterGraphAlgorithms.preflight(::TestCapturedIntegrator) = nothing
FilterGraphAlgorithms.complete!(::TestCapturedIntegrator, ::Int32) = nothing

function FilterGraphAlgorithms.enqueue!(adapter::TestCapturedIntegrator)
    if adapter.closed[1]
        adapter.output .+= adapter.input
    end
    return nothing
end

function FilterGraphAlgorithms.reset!(adapter::TestCapturedIntegrator)
    fill!(adapter.output, 0.0f0)
    return adapter
end

function prepare_closed_property_graph()
    return mktemp() do path, io
        write(io, """
        filter.graph = {
            nodes = [
                { type = ndarray name = first label = leaky-integrator-f32
                  config = { extent = 2 initial_state = 0.0 input_schema = test.signal/1 output_schema = test.signal/1 } }
                { type = ndarray name = second label = leaky-integrator-f32
                  config = { extent = 2 initial_state = 0.0 input_schema = test.signal/1 output_schema = test.signal/1 }
                  props = { closed = false } }
            ]
            links = [ { output = "first:output" input = "second:input" } ]
            inputs = [ "first:input" ]
            outputs = [ "second:output" ]
        }
        """)
        flush(io)
        prepare_graph(path; algorithms=algorithms())
    end
end

@testset "captured closed Property transactions" begin
    source = prepare_closed_property_graph()
    graph = prepare_captured_graph(source, TestCapturedDevice())
    ctx = graph.context
    initial = ("first:closed" => true, "second:closed" => false)
    @test FilterGraphs.captured_loop_properties(graph) == initial
    inputs = (input=Float32[2, 4],)
    outputs = (output=zeros(Float32, 2),)
    @test process!(outputs, graph, inputs) == (output=true,)
    @test outputs.output == zeros(Float32, 2)
    @test ctx.closed_copies == 0

    for (exception, updates) in (
        (ArgumentError, ()),
        (ArgumentError, ("first:closed" => false, Symbol("first:closed") => true)),
        (ArgumentError, ("first:closed" => false, "unknown:closed" => true)),
        (ArgumentError, ("first:closed" => false, "second:gain" => 1.0f0)),
        (ArgumentError, ("first:closed" => false, "closed" => true)),
        (PropertyTypeError, ("first:closed" => false, "second:closed" => 1)),
    )
        @test_throws exception replace_properties!(graph, updates...)
        @test FilterGraphs.captured_loop_properties(graph) == initial
        @test ctx.closed_copies == 0
    end
    @test process_device!(graph, inputs) do _
        @test_throws CapturedGraphBusy replace_properties!(graph, "first:closed" => false)
    end == (output=true,)

    accepted = ("first:closed" => false, "second:closed" => true)
    records = TEST_CAPTURE_RECORD_COUNT[]
    @test replace_properties!(graph, Symbol("second:closed") => true, "first:closed" => false) === graph
    @test FilterGraphs.captured_loop_properties(graph) == accepted
    @test graph.snapshot_available
    @test replace_properties!(graph, "first:closed" => false) === graph
    @test ctx.closed_copies == 2
    @test process!(outputs, graph, inputs) == (output=true,)
    @test outputs.output == Float32[4, 8]

    # Let the first copy queue, fail the second, and fail the recovery drain.
    ctx.fail_closed_copy_at = 4
    ctx.fail_synchronize = true
    fault = try
        replace_properties!(graph, initial...)
    catch failure
        failure
    end
    @test fault isa CapturedGraphFault
    @test fault.phase === :properties
    @test captured_graph_fault(graph) === fault
    @test !graph.snapshot_available
    @test ctx.pending_count == 1
    @test FilterGraphs.captured_loop_properties(graph) == accepted
    @test_throws fault process!(outputs, graph, inputs)
    @test_throws fault replace_properties!(graph, accepted...)
    @test_throws fault reset!(graph)
    @test ctx.closed_copies == 4

    ctx.fail_synchronize = false
    @test reset!(graph) === graph
    @test FilterGraphs.captured_loop_properties(graph) == accepted
    @test process!(outputs, graph, inputs) == (output=true,)
    @test outputs.output == zeros(Float32, 2)
    @test FilterGraphs._set_captured_loop_values!(graph, (true, true)) === graph
    @test process!(outputs, graph, inputs) == (output=true,)
    @test outputs.output == inputs.input
    @test FilterGraphs._set_captured_loop_values!(graph, (true, false)) === graph
    copies = ctx.closed_copies
    @test FilterGraphs._set_captured_loop_values!(graph, (true, false), true) === graph
    @test ctx.closed_copies == copies + 2
    @test FilterGraphs.captured_loop_properties(graph) == initial
    @test TEST_CAPTURE_RECORD_COUNT[] == records
    @test map(node -> node.prepared.plan.closed, source.nodes) == (true, false)
end
