using FilterGraphAlgorithms, FilterGraphs, Test
import FilterGraphAlgorithms: process!, reset!

@testset "fast applied commands and an independently arriving slow measurement" begin
    directory = joinpath(@__DIR__, "data", "examples", "multirate-exposure")
    exposure = prepare_graph(joinpath(directory, "applied.conf"); algorithms=algorithms())
    law = prepare_graph(joinpath(directory, "controller.conf"); algorithms=algorithms())
    synchronized = FilterGraphs.prepare_synchronized_inputs(law; match=:sequence)
    @test exposure.input_formats.input.rate == (5, 2)
    @test exposure.output_formats.mean.rate == law.input_formats.applied.rate == (1, 1)

    mean = Float32[-99]
    command = Float32[0]
    commands = (command=command,)
    function sensor(k, measurement, valid)
        sample = SampleMetadata(k; timestamp_nanoseconds=(k+1)*1_000_000)
        @test process!(commands, synchronized, :valid, [valid], sample) == (command=false,)
        return process!(commands, synchronized, :residual, Float32[measurement], sample)
    end
    # Publish the sensor data for exposure 0 first. The realized command for
    # tick 2 is shared by exposures 0 and 1 because the clock ratio is 5:2.
    @test sensor(0, 7, true) == (command=false,)
    expected_means = Float32[3, 13, 23, 33]
    expected_commands = Float32[-2, -3.5, -1.75, -1]
    published = 0
    for n in 0:9
        previous_mean, previous_command = only(mean), only(command)
        disposition = process!((mean=mean,), exposure, (input=Float32[4n],),
            (input=SampleMetadata(n),))
        if n in (2,4,7,9)
            k = published
            published += 1
            @test disposition == (mean=true,)
            metadata = FilterGraphs.output_metadata(exposure).mean
            @test metadata.sequence == k
            @test only(mean) == expected_means[published]
            accepted = process!(commands, synchronized, :applied, mean, metadata)
            if k == 0
                @test accepted == (command=true,)
                @test sensor(0, 1000, true) == (command=false,) # duplicate
            else
                @test accepted == (command=false,)
                @test only(command) == previous_command
                # The delayed sensor payload arrives after its matching mean.
                # The third exposure has a known missing measurement.
                measurement = k == 1 ? 19 : k == 2 ? NaN : 35
                @test sensor(k, measurement, k != 2) == (command=true,)
            end
            @test only(command) == expected_commands[published]
        else
            @test disposition == (mean=false,)
            @test only(mean) == previous_mean
            @test only(command) == previous_command
        end
    end
    @test published == 4
end

@testset "a retired exposure can step the controller again only after reset" begin
    path = joinpath(@__DIR__, "data", "examples", "multirate-exposure", "controller.conf")
    law = prepare_graph(path; algorithms=algorithms())
    owner = FilterGraphs.prepare_synchronized_inputs(law; match=:sequence)
    outputs = (command=zeros(Float32, 1),)
    applied = SampleMetadata(42; discontinuity=true)
    sensor = SampleMetadata(42)
    function submit42()
        @test process!(outputs, owner, :applied, Float32[3], applied) == (command=false,)
        @test process!(outputs, owner, :valid, [true], sensor) == (command=false,)
        return process!(outputs, owner, :residual, Float32[7], sensor)
    end

    @test submit42() == (command=true,)
    @test only(outputs.command) == -2f0
    @test FilterGraphs.output_metadata(law).command.discontinuity
    @test submit42() == (command=false,)
    @test only(outputs.command) == -2f0

    next = SampleMetadata(43)
    @test process!(outputs, owner, :valid, [true], next) == (command=false,)
    @test submit42() == (command=false,)  # late replay while 43 is incomplete
    @test process!(outputs, owner, :applied, Float32[3], next) == (command=false,)
    @test process!(outputs, owner, :residual, Float32[7], next) == (command=true,)
    @test only(outputs.command) == -2.5f0
    @test FilterGraphs.output_metadata(law).command == next

    reset!(owner)
    @test submit42() == (command=true,)
    @test only(outputs.command) == -2f0
    @test FilterGraphs.synchronized_input_counters(owner).completed_windows == 3
end
