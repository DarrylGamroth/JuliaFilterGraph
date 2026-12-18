module CapturedCompositionTests

using Test, FilterGraphAlgorithms, FilterGraphs
using ..CompositionTests: composition_fixture, allocate_outputs, step!
import FilterGraphs: _activate_captured_context, _allocate_captured_host_buffer,
    _copy_to_captured!, _prepare_captured_context, _prepare_captured_frame_status,
    _restore_captured_context!, _synchronize_captured_graph!

const FG = FilterGraphs
include("captured_fixture.jl")
const CapturedContext = TestCapturedContext
include("../ext/captured_composition.jl")

# Replay the shared capture scheduler with ordinary CPU plans. Keep separate
# host and execution buffers so stale readbacks and feedback are observable.
mutable struct HostAdapter{P,O,I}
    prepared::P
    outputs::O
    inputs::I
    status::Vector{Int32}
    index::Int32
    failure::Union{Nothing,Enum}
    settings::Vector{Float32}
end

FGA.capture_support(::Type{DenseVectorReconstructorF32}, ::TestCapturedDevice) = SupportsCapture()
FGA.capture_support(::Type{VectorLinearCombinationF32}, ::TestCapturedDevice) = SupportsCapture()
FGA.capture_support(::Type{PdmCommandF32}, ::TestCapturedDevice) = SupportsCapture()
function FGA.prepare_capture(::CompleteTransition, ::TestCapturedDevice,
        prepared::FGA.PreparedAlgorithm, outputs::Tuple, inputs::Tuple,
        status, index::Int32)
    return HostAdapter(prepared, outputs, inputs, status, index, nothing, Float32[])
end
_prepare_composition_integrator(::TestCapturedDevice, prepared, outputs, inputs, status, index) =
    HostAdapter(prepared, outputs, inputs, status, index, nothing, Float32[prepared.plan.gain])
_composition_settings(a::HostAdapter, plan::FGA.ClosedLoopCorrectionPlan) = (plan.gain,)
FGA.preflight(::HostAdapter) = nothing
FGA.complete!(a::HostAdapter, status::Int32) = status == a.index ? a.failure : nothing
FGA.reset!(a::HostAdapter) = FGA.reset!(a.prepared)
function FGA.enqueue!(a::HostAdapter)
    iszero(only(a.status)) || return nothing
    a.failure = FGA.process!(a.outputs..., a.prepared, a.inputs...)
    isnothing(a.failure) || (a.status[1] = a.index)
    return nothing
end

@testset "captured branches share only accepted feedback and preserve output on failure" begin
    mktempdir() do directory
        descriptor = composition_fixture(directory; captured=true)
        cpu = FG.prepare_composition(descriptor; algorithms=FGA.algorithms())
        capture(c) = _prepare_captured_composition(c, TestCapturedDevice(),
            @__MODULE__, FG._prepare_captured_node)
        replay = capture(cpu)
        @test_throws ArgumentError capture(replay)
        expected, actual = allocate_outputs(cpu), allocate_outputs(replay)
        for (camera, value, sequence) in ((:a, 0.375f0, 1), (:b, 0.25f0, 1),
                (:a, 0.125f0, 2), (:b, -0.25f0, 2))
            result = step!(expected, cpu, camera, value, sequence)
            @test step!(actual, replay, camera, value, sequence) == result
            @test actual == expected
            @test FG.composition_observation(replay).contributors == FG.composition_observation(cpu).contributors
        end
        for graph in (cpu, replay)
            FG.replace_properties!(graph, Symbol("a-integrator:gain") => 0.5f0)
        end
        step!(expected, cpu, :a, 0.25f0, 3)
        step!(actual, replay, :a, 0.25f0, 3)
        @test actual == expected
        control = only(replay.branches[1].stage.execution.controls)
        @test control.adapter.settings == Float32[0.5]
        previous = map(copy, actual)
        @test_throws InvalidStateException step!(actual, replay, :b, NaN32, 3)
        @test replay.graph.rejection.reason === ClosedLoopCorrectionNonFiniteInput
        @test replay.graph.rejection.node == only(replay.branches[2].nodes)
        @test FG.composition_observation(replay).failed
        @test actual == previous
        FG.reset!(replay)
        @test step!(actual, replay, :a, 0.125f0, 1).command
        @test only(actual.command) == 0.0625f0
    end
end

end
