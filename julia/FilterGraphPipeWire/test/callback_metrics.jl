@testset "Callback metrics preserve failed samples and flag invalid allocation deltas" begin
    PW = FilterGraphPipeWire
    sample = PW.CallbackAllocationSample
    values = [sample(1, 10, 3, 1), sample(1, 26, 3, 1),
        sample(1, 26, 3, 1), sample(2, 36, 3, 1)]
    mktempdir() do directory
        path = joinpath(directory, "callbacks.csv")
        metrics = PW.GraphCallbackMetrics(path, 2, () -> popfirst!(values))
        # The second callback crosses a GC epoch. The third exceeds capacity.
        for sequence in 1:3
            header = PipeWireAO.BufferHeader(0, sequence - 1, 0, 0, sequence)
            index = PW._begin_callback_metrics!(metrics, header)
            PW._end_callback_metrics!(metrics, index, sequence == 1, sequence == 2, sequence == 1)
        end
        @test metrics.omitted == 1
        PW._write_callback_metrics(metrics)
        rows = readlines(path)
        @test length(rows) == 3
        @test split(rows[2], ',')[[2, 3, 6, 7, 11, 12, 13]] ==
            ["1", "0", "16", "true", "true", "false", "true"]
        @test split(rows[3], ',')[[2, 3, 6, 7, 11, 12, 13]] ==
            ["2", "1", "", "false", "false", "true", "false"]
        @test_throws ErrorException PW._write_callback_metrics(metrics)
        @test readlines(path) == rows
    end
end

@testset "metrics reject unsafe destinations before loading the native sampler" begin
    sampler = FilterGraphPipeWire.CallbackMetricsSampler.from_environment
    mktempdir() do directory
        path = joinpath(directory, "metrics.csv")
        write(path, "previous session")
        withenv("JULIA_FGPW_CALLBACK_METRICS_CAPACITY" => "8",
                "JULIA_FGPW_CALLBACK_METRICS_PATH" => path,
                "JULIA_FGPW_CALLBACK_METRICS_LIBRARY" => nothing) do
            @test_throws ArgumentError sampler(1)
            @test read(path, String) == "previous session"
            withenv("JULIA_FGPW_CALLBACK_METRICS_PATH" => joinpath(directory, "missing", "out")) do
                @test_throws ArgumentError sampler(1)
            end
        end
    end
end
