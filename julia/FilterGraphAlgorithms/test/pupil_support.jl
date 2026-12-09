module PupilSupportTests

using Test

import FilterGraphAlgorithms: _configured_pupil_support_count

function count_allocation(values)
    dimensions = (256, 256)
    selected = _configured_pupil_support_count(values, dimensions, :i4q_support)
    bytes = @allocated _configured_pupil_support_count(values, dimensions, :i4q_support)
    return selected, bytes
end

@testset "configured pupil support count" begin
    @test count_allocation(nothing) == (256^2, 0)
    @test count_allocation(Bool[isodd(pixel) for pixel in 1:256^2]) == (256^2 ÷ 2, 0)
    @test _configured_pupil_support_count(fill(false, 6), (2, 3), :i4q_support) == 0
    @test_throws DimensionMismatch _configured_pupil_support_count(Bool[true], (2, 3), :i4q_support)
    @test_throws ArgumentError _configured_pupil_support_count(nothing, (-2, -3), :i4q_support)
    @test_throws OverflowError _configured_pupil_support_count(nothing, (typemax(Int), 2), :i4q_support)
end

end
