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

const PACKAGES = ("FilterGraphAlgorithms", "FilterGraphs", "FilterGraphPipeWire")
const BACKENDS = ("CUDA", "AMDGPU")

# Infer uncompiled methods once per package. Repeating that inference in a
# different job can mark an executed method's signature as a missed line.
# Always keep the compiler's explicit zeros as well as its hits.
function coverage_files(path, package, flag)
    infer = isnothing(flag) || flag == package
    files = with_logger(ConsoleLogger(stderr, Logging.Warn)) do
        withenv("DISABLE_AMEND_COVERAGE_FROM_SRC" => (infer ? "no" : "yes")) do
            process_folder(path)
        end
    end
    return filter(file -> last(get_summary(file)) > 0, files)
end

function report(output; flag=nothing)
    files = FileCoverage[]
    portable = FileCoverage[]
    for package in PACKAGES
        shared = FileCoverage[]
        for folder in ("src", "ext")
            path = joinpath("julia", package, folder)
            isdir(path) || error("Missing source directory $path")
            part = coverage_files(path, package, flag)
            isempty(part) && !isnothing(flag) && flag != package && continue
            print_summary(path, part)
            append!(files, part)
            append!(shared, (file for file in part if
                folder == "src" || !vendor_extension(file, path, package)))
        end
        isempty(shared) && continue
        print_summary("$package CPU and portable sources", shared)
        append!(portable, shared)
    end
    isempty(portable) || print_summary("CPU and portable sources", portable)
    hits, lines = print_summary(isnothing(flag) ? "Project" : "$flag contribution", files)
    if flag in BACKENDS
        for package in ("FilterGraphAlgorithms", "FilterGraphs")
            extension = package * flag * "Ext"
            any(f -> occursin(extension, f.filename) && first(get_summary(f)) > 0, files) ||
                error("No coverage for $extension")
        end
    elseif flag in PACKAGES
        any(f -> splitpath(f.filename)[2] == flag && first(get_summary(f)) > 0, files) ||
            error("No coverage for $flag")
    end
    LCOV.writefile(output, files)
    if isnothing(flag) && 10hits <= 9lines
        error("Combined CPU and GPU coverage must exceed 90%")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    flag = if length(ARGS) == 1 && !startswith(only(ARGS), "--")
        nothing
    elseif length(ARGS) == 3 && first(ARGS) == "--flag" && ARGS[2] in (PACKAGES..., BACKENDS...)
        ARGS[2]
    else
        error("Usage: report.jl [--flag PACKAGE|CUDA|AMDGPU] OUTPUT.info")
    end
    output = abspath(last(ARGS))
    (ispath(output) || islink(output)) && error("Coverage report already exists at $output")
    cd(joinpath(@__DIR__, "..", "..")) do
        report(output; flag)
    end
end
