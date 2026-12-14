using CoverageTools
using Logging

function report(output)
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
    println("Project  ", hits, "/", lines, "  ", round(100hits / lines; digits=2), "%")
    LCOV.writefile(output, files)
    10hits > 9lines || error("Combined CPU and GPU coverage must exceed 90%")
end

length(ARGS) == 1 || error("Usage: julia --project=test/coverage test/coverage/report.jl OUTPUT.info")
output = abspath(only(ARGS))
(ispath(output) || islink(output)) && error("Coverage report already exists at $output")
cd(joinpath(@__DIR__, "..", "..")) do
    report(output)
end
