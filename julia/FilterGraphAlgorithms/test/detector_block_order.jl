module DetectorBlockOrderTests

using FilterGraphAlgorithms
using Test

const FGA = FilterGraphAlgorithms

@testset "two-row blocks and readout packets identify the same exposure" begin
    domain = ntuple(UInt8, 16)
    id = SampleAcquisitionIdentity(domain, 7, typemax(UInt64))
    initial = SampleMetadata(100; acquisition_identity=id, exposure_duration_nanoseconds=10,
        reference_timestamp=SampleReferenceTimestamp(123_000_000_456))
    # Publication sequence can change while collecting the same physical exposure.
    last = SampleMetadata(initial; sequence=101, terminal=true)
    row = FGA.RowBlockFrame()
    packet = FGA.DetectorReadoutFrame()
    accept_rows!(sample) = FGA._accept_row_block!(row, sample, Int(sample.offset), 2, 4)
    accept_packet!(sample) = FGA._accept_detector_readout!(packet, sample, 2)

    @test accept_rows!(initial) == (true, 2)
    @test accept_packet!(initial)
    @test accept_rows!(SampleMetadata(last; offset=2)) == (true, 4)
    @test accept_packet!(SampleMetadata(last; offset=1))
    FGA._complete_row_block_frame!(row)
    FGA._complete_detector_readout!(packet)

    @test accept_rows!(initial) == (true, 2)
    @test accept_packet!(initial)
    @test !row.current_discontinuity && !packet.current_discontinuity
    @test accept_rows!(SampleMetadata(last; offset=1)) == (false, 0)
    @test !accept_packet!(SampleMetadata(last; offset=2))

    for changed in (
        SampleMetadata(last; acquisition_identity=SampleAcquisitionIdentity(domain, 8, typemax(UInt64))),
        SampleMetadata(last; exposure_duration_nanoseconds=11),
        SampleMetadata(last; reference_timestamp=SampleReferenceTimestamp(124_000_000_456)),
    )
        @test accept_rows!(initial) == (true, 2)
        @test accept_packet!(initial)
        @test row.current_discontinuity && packet.current_discontinuity
        @test accept_rows!(SampleMetadata(changed; offset=2)) == (false, 0)
        @test !accept_packet!(SampleMetadata(changed; offset=1))
    end
end

end
