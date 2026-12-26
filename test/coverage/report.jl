using CoverageTools
using Logging

# Shared kernels under ext/gpu belong to the package. The cuTile extension
# loads with CUDA and is exercised by the CUDA tuning suite.
function coverage_owner(file, path, package)
    basename(path) == "ext" || return package
    entry = first(splitpath(relpath(file.filename, path)))
    for backend in ("CUDA", "AMDGPU", "CuTile")
        name = package * backend * "Ext"
        if entry == name || entry == name * ".jl"
            return backend == "CuTile" ? "CUDA" : backend
        end
    end
    return package
end

function print_summary(label, files)
    hits, lines = get_summary(files)
    lines > 0 || error("No executable lines in $label")
    println(label, "  ", hits, "/", lines, "  ", round(100hits / lines; digits=2), "%")
    return hits, lines
end

const PACKAGES = ("FilterGraphAlgorithms", "FilterGraphs", "FilterGraphPipeWire")
const BACKENDS = ("CUDA", "AMDGPU")

function read_coverage(path, infer)
    files = with_logger(ConsoleLogger(stderr, Logging.Warn)) do
        withenv("DISABLE_AMEND_COVERAGE_FROM_SRC" => (infer ? "no" : "yes")) do
            process_folder(path)
        end
    end
    return filter(file -> last(get_summary(file)) > 0, files)
end

# Infer uncompiled methods once, in the suite responsible for the file.
# Other suites still contribute measured hits and zeros on shared code.
function coverage_files(path, package, flag)
    isnothing(flag) && return read_coverage(path, true)
    owner(file) = coverage_owner(file, path, package)
    files = filter(file -> owner(file) == package, read_coverage(path, flag == package))
    if flag in BACKENDS && basename(path) == "ext"
        append!(files, filter(file -> owner(file) == flag, read_coverage(path, true)))
    end
    return files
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
                coverage_owner(file, path, package) == package))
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
