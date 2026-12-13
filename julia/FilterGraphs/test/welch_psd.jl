@testset "Welch PSD graph admission and sample metadata" begin
    graph = prepare_graph_text("""
        filter.graph = {
            nodes = [ { type = ndarray name = welch label = welch-psd-f32
                config = { extent = 2 input_schema = test.signed-f32/1 sample_rate_hz = 512
                    fft_length = 8 averages = 2 } } ]
            inputs = [ "welch:sample" ]
            outputs = [ "welch:spectrum" ]
        }
        """; algorithms=algorithms())
    format = FilterGraphs.output_formats(graph).spectrum
    @test format.schema == WELCH_PSD_F64_V1
    @test format.shape == (18,)
    output = (spectrum=zeros(Float64, only(format.shape)),)
    input = (sample=Float32[1, -1],)
    domain = ntuple(_ -> 0x03, 16)
    for sequence in 1:8
        input.sample .*= -1f0
        metadata = (sample=SampleMetadata(3sequence; timestamp_nanoseconds=7sequence,
            acquisition_identity=SampleAcquisitionIdentity(domain, 3, sequence)),)
        @test process!(output, graph, input, metadata) == (spectrum=true,)
    end
    @test output.spectrum[1:8] == [512, 8, 4, 2, 1, 8, 0, 2]
    @test output.spectrum[13] ≈ 1 / 96
    @test FilterGraphs.output_metadata(graph) ==
        (spectrum=SampleMetadata(24; timestamp_nanoseconds=56),)
    @test process!(output, graph, input) == (spectrum=true,)
    @test output.spectrum[5:7] == [0, 0, 1]
    @test all(iszero, @view(output.spectrum[9:end]))
    @test reset!(graph) === graph
    @test process!(output, graph, input, (sample=SampleMetadata(1),)) == (spectrum=true,)
    @test output.spectrum[5:7] == [0, 1, 0]
end
