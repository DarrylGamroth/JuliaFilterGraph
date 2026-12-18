using CoverageTools
using Logging

# Count shared kernels and scheduling even when they live under ext/gpu.
# Exclude only the backend entry point and its own source directory from
# this breakdown. The project report and threshold always use all files.
function vendor_extension(file, path, package)
    entry = first(splitpath(relpath(file.filename, path)))
    return any(("CUDA", "AMDGPU", "CuTile")) do backend
        name = package * backend * "Ext"
        entry == name || entry == name * ".jl"
    end
end

function print_summary(label, files)
    hits, lines = get_summary(files)
    lines > 0 || error("No executable lines in $label")
    println(label, "  ", hits, "/", lines, "  ", round(100hits / lines; digits=2), "%")
    return hits, lines
end

function report(output; backend=nothing)
    files = FileCoverage[]
    portable = FileCoverage[]
    for package in ("FilterGraphAlgorithms", "FilterGraphs", "FilterGraphPipeWire")
        shared = FileCoverage[]
        for folder in ("src", "ext")
            path = joinpath("julia", package, folder)
            isdir(path) || error("Missing source directory $path")
            part = with_logger(ConsoleLogger(stderr, Logging.Warn)) do
                process_folder(path)
            end
            print_summary(path, part)
            append!(files, part)
            append!(shared, (file for file in part if
                folder == "src" || !vendor_extension(file, path, package)))
        end
        print_summary("$package CPU and portable sources", shared)
        append!(portable, shared)
    end
    print_summary("CPU and portable sources", portable)
    hits, lines = print_summary(isnothing(backend) ? "Project" : "$backend run", files)
    if !isnothing(backend)
        for package in ("FilterGraphAlgorithms", "FilterGraphs")
            extension = package * backend * "Ext"
            any(f -> occursin(extension, f.filename) && first(get_summary(f)) > 0, files) ||
                error("No coverage for $extension")
        end
    end
    LCOV.writefile(output, files)
    if isnothing(backend) && 10hits <= 9lines
        error("Combined CPU and GPU coverage must exceed 90%")
    end
end

backend = if length(ARGS) == 1 && !startswith(only(ARGS), "--")
    nothing
elseif length(ARGS) == 2 && first(ARGS) in ("--cuda", "--amdgpu")
    uppercase(first(ARGS)[3:end])
else
    error("Usage: julia --project=test/coverage test/coverage/report.jl [--cuda|--amdgpu] OUTPUT.info")
end
output = abspath(last(ARGS))
(ispath(output) || islink(output)) && error("Coverage report already exists at $output")
cd(joinpath(@__DIR__, "..", "..")) do
    report(output; backend)
end
