using FilterGraphAlgorithms, FilterGraphs, FilterGraphPipeWire, PipeWireAO, Test

# Model only the synchronous device transfer. Native GPU release checks also
# exercise these same callbacks with a recorded controller on each backend.
mutable struct LoopPropertyTransfer
    closed::NTuple{2,Bool}
    fail::Bool
end
function FilterGraphs._set_captured_loop_values!(transfer::LoopPropertyTransfer, closed::NTuple{2,Bool})
    transfer.fail && error("simulated control transfer failure")
    transfer.closed = closed
end
FilterGraphs.captured_loop_properties(t::LoopPropertyTransfer) =
    ("a:closed" => t.closed[1], "b:closed" => t.closed[2])

@testset "Captured Open/Close property handoff" begin
    adapter = FilterGraphPipeWire
    transfer = LoopPropertyTransfer((false, true), false)
    controls = adapter._captured_loop_control(FilterGraphs.captured_loop_properties(transfer))
    owner = (; graph=transfer)
    slot = adapter.PreparedCapturedGraphSlot(owner, owner, (;), (;), Threads.Atomic{UInt8}(1),
        Threads.Atomic{UInt8}(0), ReentrantLock(), controls)
    stage(pairs...) = adapter._stage_property_transaction!(slot, SPA.Props(pairs...), UInt64(0), nothing)
    adopt() = adapter._adopt_pending_properties!(slot)
    readback() = Dict(name => PipeWireAO.pod_value(value) for
        (name, value) in adapter._graph_properties(slot).values)
    initial = readback()
    @test length(initial) == length(adapter._graph_property_info(slot)) == 6
    @test_throws ArgumentError stage("a:closed" => true, "b:active-generation" => Int64(10))
    @test_throws ArgumentError stage("a:closed" => true, "a:closed" => false)
    @test_throws ArgumentError stage("a:closed" => Int32(1))
    @test readback() == initial
    stage("a:closed" => true, "b:closed" => false)
    @test readback()["a:requested-generation"] == 1
    @test !readback()["a:closed"] && readback()["b:closed"]
    @test_throws FilterGraphAlgorithms.PropertyUpdateBusy stage("a:closed" => false)
    @test_throws FilterGraphAlgorithms.PropertyUpdateBusy adapter._check_replacement_loop_properties(slot, transfer)
    previous_owner = (; graph=LoopPropertyTransfer((false, true), false))
    @test !adapter._adopt_frame_properties!(previous_owner, slot)
    @test transfer.closed === previous_owner.graph.closed === (false, true)
    @test readback()["a:active-generation"] == 0
    @test adopt()
    @test transfer.closed === (true, false)
    @test readback()["b:active-generation"] == 1
    @test adapter._check_replacement_loop_properties(slot, transfer) === nothing
    @test_throws ArgumentError adapter._check_replacement_loop_properties(slot, LoopPropertyTransfer((false, true), false))
    stage("a:closed" => false)
    transfer.fail = true
    @test_throws ErrorException adopt()
    @test readback()["a:requested-generation"] == 2
    @test readback()["a:active-generation"] == 1
    @test readback()["a:closed"]
    transfer.fail = false
    stage("b:closed" => true)
    @test adopt()
    @test transfer.closed === (true, true)
    @test readback()["b:active-generation"] == 2
    @test readback()["a:active-generation"] == 1
    @test !adopt()
    @test (@allocated adapter._adopt_pending_properties!(slot)) == 0
end
