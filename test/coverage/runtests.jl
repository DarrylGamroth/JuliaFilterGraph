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

@testset "Each backend owns its uncompiled extension methods" begin
    mktempdir() do directory
        path = mkpath(joinpath(directory, "ext"))
        portable = ["gpu/shared.jl", "FilterGraphAlgorithmsDSPExt.jl"]
        cuda = ["FilterGraphAlgorithmsCUDAExt.jl", "FilterGraphAlgorithmsCUDAExt/kernel.jl",
            "FilterGraphAlgorithmsCuTileExt.jl"]
        amd = ["FilterGraphAlgorithmsAMDGPUExt.jl", "FilterGraphAlgorithmsAMDGPUExt/kernel.jl"]
        for relative in vcat(portable, cuda, amd)
            source = joinpath(path, relative)
            mkpath(dirname(source))
            write(source, "function unused(x)\n    return x + 1\nend\n")
        end
        files(flag) = Set(relpath(file.filename, path) for file in
            coverage_files(path, "FilterGraphAlgorithms", flag))
        @test files("FilterGraphAlgorithms") == Set(portable)
        @test files("CUDA") == Set(cuda)
        @test files("AMDGPU") == Set(amd)
        @test files(nothing) == union(files("FilterGraphAlgorithms"), files("CUDA"), files("AMDGPU"))
        @test isempty(files("FilterGraphs"))
    end
end
