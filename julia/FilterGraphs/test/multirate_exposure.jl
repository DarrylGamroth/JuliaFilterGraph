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

@testset "camera acquisition matching across generations and a shared fast tick" begin
    directory = joinpath(@__DIR__, "data", "examples", "multirate-exposure")
    exposure = prepare_graph(joinpath(directory, "applied.conf"); algorithms=algorithms())
    law = prepare_graph(joinpath(directory, "controller.conf"); algorithms=algorithms())
    owner = FilterGraphs.prepare_synchronized_inputs(law; match=:acquisition)

    camera = ntuple(_ -> UInt8(1), 16)
    fast = ntuple(_ -> UInt8(2), 16)
    first = SampleAcquisitionIdentity(camera, 7, 0)
    restarted = SampleAcquisitionIdentity(camera, 8, 0)
    shutter_records = Dict(UInt64(0) => first, UInt64(1) => restarted)
    means = (mean=Float32[-99],)
    commands = (command=Float32[-99],)
    function tick(n)
        command_identity = SampleAcquisitionIdentity(fast, 1, 1000+n)
        return process!(means, exposure, (input=Float32[4n],),
            (input=SampleMetadata(n; acquisition_identity=command_identity),))
    end

    @test process!(commands, owner, :residual, Float32[7],
        SampleMetadata(100; acquisition_identity=first)) == (command=false,)
    @test process!(commands, owner, :valid, [true],
        SampleMetadata(200; acquisition_identity=first)) == (command=false,)
    @test tick(0) == (mean=false,)
    @test tick(1) == (mean=false,)
    @test tick(2) == (mean=true,) # contributes to both camera generations
    first_mean = FilterGraphs.output_metadata(exposure).mean
    @test first_mean == SampleMetadata(0; terminal=true)
    first_applied = exposure_mean_metadata(first_mean, 0, shutter_records[0])
    @test sample_acquisition_identity(first_applied) == first
    @test only(means.mean) == 3f0
    @test process!(commands, owner, :applied, means.mean, first_applied) == (command=true,)
    @test only(commands.command) == -2f0

    @test tick(3) == (mean=false,)
    @test tick(4) == (mean=true,)
    second_mean = FilterGraphs.output_metadata(exposure).mean
    @test second_mean == SampleMetadata(1; terminal=true)
    @test exposure_mean_metadata(second_mean, 0, shutter_records[0]) === nothing
    second_applied = exposure_mean_metadata(second_mean, 1, shutter_records[1])
    @test sample_acquisition_identity(second_applied) == restarted
    @test only(means.mean) == 13f0
    @test process!(commands, owner, :applied, means.mean, second_applied) == (command=false,)
    @test process!(commands, owner, :residual, Float32[999],
        SampleMetadata(101; acquisition_identity=first)) == (command=false,)
    @test process!(commands, owner, :valid, [true],
        SampleMetadata(201; acquisition_identity=restarted)) == (command=false,)
    @test only(commands.command) == -2f0
    @test process!(commands, owner, :residual, Float32[19],
        SampleMetadata(102; acquisition_identity=restarted)) == (command=true,)
    @test only(commands.command) == -3f0
    @test FilterGraphs.output_metadata(law).command ==
        SampleMetadata(102; acquisition_identity=restarted, discontinuity=true)
    counters = FilterGraphs.synchronized_input_counters(owner)
    @test counters.completed_windows == 2
    @test counters.stale_arrivals == 1
end

@testset "two exposure means arrive before camera readout (depth $depth)" for depth in (1, 2)
    directory = joinpath(@__DIR__, "data", "examples", "multirate-exposure")
    exposure = prepare_graph(joinpath(directory, "applied.conf"); algorithms=algorithms())
    law = prepare_graph(joinpath(directory, "controller.conf"); algorithms=algorithms())
    owner = FilterGraphs.prepare_synchronized_inputs(law; match=:acquisition, buffer_depth=depth)
    means = (mean=zeros(Float32, 1),)
    commands = (command=zeros(Float32, 1),)
    camera_domain = ntuple(_ -> UInt8(1), 16)
    shutter = ntuple(i -> SampleAcquisitionIdentity(camera_domain, 1, 70 + i), 2)

    # Reuse the source buffer for both means before either camera frame arrives.
    for tick in 0:4
        result = process!(means, exposure, (input=Float32[4tick],), (input=SampleMetadata(tick),))
        result.mean || continue
        sample = FilterGraphs.output_metadata(exposure).mean
        window = Int(sample.sequence)
        tagged = exposure_mean_metadata(sample, window, shutter[window + 1])
        @test only(means.mean) == (3f0, 13f0)[window + 1]
        @test process!(commands, owner, :applied, means.mean, tagged) == (command=false,)
    end
    for (i, residual) in enumerate((7f0, 19f0))
        frame = SampleMetadata(100 + i; acquisition_identity=shutter[i])
        @test process!(commands, owner, :valid, [true], frame) == (command=false,)
        result = process!(commands, owner, :residual, [residual], frame)
        @test result.command == (depth == 2 || i == 2)
        if result.command
            @test sample_acquisition_identity(FilterGraphs.output_metadata(law).command) == shutter[i]
        end
        expected = depth == 1 ? (0f0, -3f0) : (-2f0, -3.5f0)
        @test only(commands.command) == expected[i]
    end

    counters = FilterGraphs.synchronized_input_counters(owner)
    @test counters.completed_windows == depth
    @test counters.overflow_windows == 2 - depth
    @test counters.stale_arrivals == 2 * (2 - depth)  # validity and residual per late frame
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
