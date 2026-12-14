using CoverageTools
using Logging

function report(output; cuda_only=false)
    files = FileCoverage[]
    for package in ("FilterGraphAlgorithms", "FilterGraphs", "FilterGraphPipeWire")
        for folder in ("src", "ext")
            path = joinpath("julia", package, folder)
            isdir(path) || error("Missing source directory $path")
            part = with_logger(ConsoleLogger(stderr, Logging.Warn)) do
                process_folder(path)
            end
            hits, lines = get_summary(part)
            lines > 0 || error("No executable lines in $path")
            println(path, "  ", hits, "/", lines, "  ", round(100hits / lines; digits=2), "%")
            append!(files, part)
        end
    end
    hits, lines = get_summary(files)
    label = cuda_only ? "CUDA run" : "Project"
    println(label, "  ", hits, "/", lines, "  ", round(100hits / lines; digits=2), "%")
    if cuda_only
        for extension in ("FilterGraphAlgorithmsCUDAExt", "FilterGraphsCUDAExt")
            any(f -> occursin(extension, f.filename) && first(get_summary(f)) > 0, files) ||
                error("No coverage for $extension")
        end
    end
    LCOV.writefile(output, files)
    if !cuda_only && 10hits <= 9lines
        error("Combined CPU and GPU coverage must exceed 90%")
    end
end

cuda_only = length(ARGS) == 2 && first(ARGS) == "--cuda"
cuda_only || (length(ARGS) == 1 && only(ARGS) != "--cuda") ||
    error("Usage: julia --project=test/coverage test/coverage/report.jl [--cuda] OUTPUT.info")
output = abspath(last(ARGS))
(ispath(output) || islink(output)) && error("Coverage report already exists at $output")
cd(joinpath(@__DIR__, "..", "..")) do
    report(output; cuda_only)
end
