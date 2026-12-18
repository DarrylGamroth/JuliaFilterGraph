module ServiceLifecycleTests

using Test
import FilterGraphPipeWire as PW
import PipeWireAO

struct Service
    options::NamedTuple
    events::Channel{Symbol}
    stopped::Channel{Nothing}
end
function PW.connect!(node::Service)
    @test isfile(node.options.prepared_event)
    @test !isfile(node.options.connect_reply)
    put!(node.events, :connected)
end
function PW.run!(node::Service)
    @test isfile(node.options.connect_reply)
    put!(node.events, :running)
    touch(node.options.quit_request)
    timedwait(() -> isready(node.stopped), 10.0) === :ok || error("quit timed out")
    take!(node.stopped)
end
PW.node_state(node::Service) = PipeWireAO.NDARRAY_FILTER_STATE_PAUSED
PipeWireAO.isrunning(node::Service) = true
function PW.quit!(node::Service)
    put!(node.events, :quit)
    put!(node.stopped, nothing)
end

@testset "startup handshake and cancellation" begin
    mktempdir() do directory
        args = ["--graph", joinpath(@__DIR__, "data", "leaky-graph.conf"),
            "--name", "controller", "--remote", "test", "--session-run-control",
            "--connect-request", joinpath(directory, "connect"),
            "--connect-reply", joinpath(directory, "reply"),
            "--prepared-event", joinpath(directory, "prepared")]
        @test_throws ArgumentError PW.parse_arguments(args)
        append!(args, ["--quit-request", joinpath(directory, "quit")])
        @test_throws ArgumentError PW.parse_arguments([args; "--check"])
        options = PW.parse_arguments(args)
        @test options.session_run_control && options.remote == "test"
        node = Service(options, Channel{Symbol}(3), Channel{Nothing}(1))
        # A cancelled preparation must not connect, even if both requests raced.
        touch(options.connect_request)
        touch(options.quit_request)
        @test isnothing(PW.run_connected_service(node, options, (), "cpu"))
        @test !isready(node.events) && !isfile(options.connect_reply)
        if Threads.nthreads(:default) >= 2
            rm(options.quit_request)
            PW.run_connected_service(node, options, (), "cpu")
            close(node.events)
            @test collect(node.events) == [:connected, :running, :quit]
        end
    end
end

end
