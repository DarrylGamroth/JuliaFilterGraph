module DiagnosticOutputSelectionTests
using Test, FilterGraphPipeWire, FilterGraphs
const PW = FilterGraphPipeWire
const GRAPH = joinpath(@__DIR__, "..", "data", "captured-controller-feedback.conf")
options(args...) = PW.parse_arguments(["--graph", GRAPH, "--check", args...])

struct DiagnosticCloser
    closed::Base.RefValue{Bool}
    fail::Bool
end
function Base.close(handle::DiagnosticCloser)
    handle.closed[] = true
    handle.fail && error("injected shutdown failure")
    return nothing
end

@testset "all diagnostic resources are visited after a shutdown failure" begin
    first, second = DiagnosticCloser(Ref(false), true), DiagnosticCloser(Ref(false), false)
    @test_throws CompositeException PW._close_service_diagnostics(((; publisher=first), (; publisher=second)))
    @test first.closed[] && second.closed[]
end

@testset "explicit service output selection" begin
    @test isnothing(options().outputs)
    @test isempty(options().diagnostics)
    sampled = options("--diagnostic", "next", "25/2")
    @test only(sampled.diagnostics).rate == 25//2
    recorded = options("--output=command", "--record-output", "command", "8")
    @test recorded.outputs === (:command,)
    @test only(recorded.diagnostics).capacity == 8
    @test isnothing(only(recorded.diagnostics).rate)
    annotated = options("--output", "command", "--diagnostic", "next", "20",
        "--channel-unit", "next", "mean_flux", "ADC count",
        "--channel-unit", "command", "tip", "nm")
    @test keys(PW._diagnostic_channel_options(only(annotated.diagnostics), annotated).channel_units) == (:next,)
    @test collect(keys(PW._synchronous_units(annotated, (:command,)))) == ["command"]
    # An output can be annotated on both the command and diagnostic sources.
    @test PW._synchronous_units(annotated, (:command, :next)) == annotated.channel_units
    @test isnothing(PW.run_service(sampled))
    @test isnothing(PW.run_service(recorded))
    for args in (("--output", "command", "--output=command"),
                 ("--diagnostic", "next", "2", "--record-output", "next", "3"),
                 ("--record-output", "next", "0"), ("--diagnostic", "next", "0"),
                 ("--diagnostic", "next"), ("--output", ""))
        @test_throws ArgumentError options(args...)
    end
    for args in (("--output", "missing"), ("--diagnostic", "missing", "2"),
                 ("--diagnostic", "next", "10", "--diagnostic", "command", "10"),
                 ("--feedback", "right", "next", "--record-output", "next", "1"),
                 ("--execution", "row-block", "--output", "command"))
        @test_throws ArgumentError PW._prepare_service_graph(options(args...))
    end

    graph = PW._prepare_service_graph(sampled)
    commands = PW._synchronous_graph(graph, sampled)
    @test keys(graph.output_formats) === (:command, :next)
    @test keys(commands.output_formats) === (:command,)
    @test commands.node_outputs === graph.node_outputs
    @test commands.rejection === graph.rejection
    outputs = (; command=zeros(Float32, 1))
    @test FilterGraphs.process!(outputs, commands, (; left=Float32[1], right=Float32[2])) === (; command=true)
    @test only(outputs.command) == 6f0

    @test keys(PW._prepare_service_graph(options("--output", "next", "--output", "command")).output_formats) ===
        (:command, :next)
    @test keys(PW._prepare_service_graph(options("--output", "next")).output_formats) === (:next,)
end

@testset "commands and diagnostics inherit the same public input" begin
    mktemp() do path, io
        schema = "pipewireao/controller-constraint-feedback-f32/1"
        integrator = "label=leaky-integrator-f32 config={extent=1 initial_state=0 input_schema=$schema output_schema=$schema}"
        write(io, """
            filter.graph = {
                nodes = [
                    { type=ndarray name=hold $integrator }
                    { type=ndarray name=mirror $integrator }
                    { type=ndarray name=sensor $integrator }
                    { type=ndarray name=source label=docrime-excitation-f32 config={amplitudes=[1] seed=1} }
                ]
                links = [{ output="hold:output" input="mirror:input" }]
                inputs = [{ name=feedback endpoint="hold:input" } { name=camera endpoint="sensor:input" }]
                outputs = [
                    { name=next endpoint="mirror:output" } { name=held endpoint="hold:output" }
                    { name=generated endpoint="source:excitation" } { name=command endpoint="sensor:output" }
                ]
            }
            """)
        flush(io)
        settings = PW.parse_arguments(["--graph", path, "--check", "--feedback", "feedback", "next",
            "--output", "command", "--record-output", "command", "1",
            "--record-output", "generated", "1", "--record-output", "held", "1"])
        graph = PW._prepare_service_graph(settings)
        @test FilterGraphs.output_metadata_source_inputs(graph) == (1, 1, 0, 2)
        bridge = PW.PreparedFeedbackBridge(graph, :feedback, :next, nothing)
        @test keys(bridge.public_output_bindings) == (:held, :generated, :command)
        @test bridge.output_metadata_source_inputs == (0, 0, 1)
        diagnostics = PW._prepare_service_diagnostics(graph, settings)
        try
            @test map(d -> d.source_input, diagnostics) == (1, 0, 0)
        finally
            PW._close_service_diagnostics(diagnostics)
        end
    end
end

@testset "a disconnected reader cannot receive an outstanding offer after relinking" begin
    settings = options("--output", "command", "--record-output", "next", "1")
    graph = PW._prepare_service_graph(settings)
    bindings = PW._prepare_service_diagnostics(graph, settings)
    publisher = only(bindings).publisher
    try
        @test isnothing(PW._acquire_diagnostic!(publisher))
        PW._diagnostic_link_state!(publisher, true)
        first = PW._acquire_diagnostic!(publisher)
        first.payload .= 2f0
        PW._diagnostic_link_state!(publisher, false)
        PW._diagnostic_link_state!(publisher, true)
        PW._complete_diagnostic!(publisher, first)
        @test isnothing(PW._acquire_diagnostic!(publisher))
        @test isnothing(PW._diagnostic_candidate!(publisher))
        second = PW._acquire_diagnostic!(publisher)
        second.payload .= 3f0
        PW._complete_diagnostic!(publisher, second)
        @test only(PW._diagnostic_candidate!(publisher).payload) == 3f0
        status = PW._diagnostic_status(publisher)
        @test (status.offered, status.overruns, status.discarded) == (2, 1, 1)
    finally
        PW._close_service_diagnostics(bindings)
    end
end
end
