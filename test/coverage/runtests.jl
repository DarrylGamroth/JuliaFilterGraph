using Test
include("report.jl")

@testset "Each package accounts for uncompiled code once" begin
    mktempdir() do directory
        source = joinpath(directory, "fixture.jl")
        write(source, """
        @inline function select(x)
            x > 0 && return x
            return -x
        end
        function unused(x)
            return x + 1
        end
        call_select(x) = select(x)
        """)
        files(flag) = coverage_files(directory, "FilterGraphs", flag)
        @test isempty(files("FilterGraphAlgorithms"))
        run(`$(Base.julia_cmd()) --startup-file=no --code-coverage=@$directory -L $source -e "call_select(1)"`)
        for flag in ("CUDA", "AMDGPU", "FilterGraphPipeWire")
            measured = only(files(flag))
            @test measured.coverage[2:3] == [1, 0]
            @test measured.coverage[6] === nothing
        end
        owner = only(files("FilterGraphs"))
        @test owner.coverage[1] === only(files("CUDA")).coverage[1]
        @test owner.coverage[6] == 0
        @test owner.coverage == only(files(nothing)).coverage
    end
end
