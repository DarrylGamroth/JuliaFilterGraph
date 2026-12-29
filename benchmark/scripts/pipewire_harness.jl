module PipeWireHarness

import PipeWireAO
import PipeWireAO_jll

const REPOSITORY_ROOT = normpath(joinpath(@__DIR__, ".."))
const REMOTE = "pipewire-ao-0"
const NODE_NAME = "test.julia.filter-graph-island.live"

struct NativeInstallation
    root::String
    daemon::String
    link::String
    library_dir::String
    module_dir::String
    spa_plugin_dir::String
    pkg_config_dir::String
end

mutable struct LoggedProcess
    process::Base.Process
    log_path::String
    log::IOStream
    writable::Bool
end

function registered_native_installation()
    root = String(PipeWireAO_jll.artifact_dir)
    bin = joinpath(root, "bin")
    library = joinpath(root, "lib")
    return NativeInstallation(
        root,
        joinpath(bin, "pipewire-ao"),
        joinpath(bin, "pwao-link"),
        library,
        joinpath(library, "pipewire-ao-5.0"),
        joinpath(library, "spa-ao-5.0"),
        joinpath(library, "pkgconfig"),
    )
end

function require_files(paths)
    missing = filter(path -> !isfile(path), paths)
    isempty(missing) || error("missing connected-test input: " * join(missing, ", "))
    return nothing
end

function live_environment(
    runtime::AbstractString,
    native::NativeInstallation,
)
    environment = Dict{String,String}(ENV)
    environment["XDG_RUNTIME_DIR"] = runtime
    environment["PIPEWIREAO_RUNTIME_DIR"] = runtime
    environment["PIPEWIREAO_CONFIG_DIR"] = joinpath(REPOSITORY_ROOT, "fixtures", "pipewire")
    environment["PIPEWIREAO_MODULE_DIR"] = native.module_dir
    environment["PIPEWIREAO_SPA_PLUGIN_DIR"] = native.spa_plugin_dir
    environment["PIPEWIREAO_DEBUG"] = get(ENV, "PIPEWIREAO_DEBUG", "0")
    environment["JULIA_PKG_PRECOMPILE_AUTO"] = "0"
    inherited_library_path = get(environment, "LD_LIBRARY_PATH", "")
    path_separator = ':'
    environment["LD_LIBRARY_PATH"] = isempty(inherited_library_path) ?
        native.library_dir :
        string(native.library_dir, path_separator, inherited_library_path)
    return environment
end

function _command(arguments; directory::AbstractString, environment::Dict{String,String})
    return Cmd(Cmd(String.(arguments)); dir=directory, env=environment)
end

function _wait_for_exit(process::Base.Process, timeout::Real)
    status = timedwait(() -> Base.process_exited(process), timeout; pollint=0.05)
    status == :ok || return false
    wait(process)
    return true
end

function run_capture(
    arguments;
    environment::Dict{String,String}=Dict{String,String}(ENV),
    directory::AbstractString=REPOSITORY_ROOT,
    timeout::Real=10.0,
)
    command = _command(arguments; directory, environment)
    return mktemp(get(environment, "TMPDIR", tempdir())) do _, output
        process = run(pipeline(command; stdout=output, stderr=output); wait=false)
        if !_wait_for_exit(process, timeout)
            kill(process, Base.SIGKILL)
            wait(process)
            error("command timed out after $(timeout) seconds: $command")
        end
        flush(output)
        seekstart(output)
        captured = read(output, String)
        success(process) || error(
            "command failed with exit code $(process.exitcode): $command\n$captured",
        )
        return captured
    end
end

function start_logged(
    arguments,
    log_path::AbstractString;
    environment::Dict{String,String},
    directory::AbstractString=REPOSITORY_ROOT,
    writable::Bool=false,
)
    log = open(log_path, "w")
    command = _command(arguments; directory, environment)
    try
        process = if writable
            open(pipeline(command; stdout=log, stderr=log), "w")
        else
            run(pipeline(command; stdout=log, stderr=log); wait=false)
        end
        return LoggedProcess(process, String(log_path), log, writable)
    catch
        close(log)
        rethrow()
    end
end

has_exited(process::LoggedProcess) = Base.process_exited(process.process)

function process_exit_code(process::LoggedProcess; timeout::Real=15.0)
    _wait_for_exit(process.process, timeout) ||
        error("$(basename(process.log_path)) did not exit within $(timeout) seconds")
    return process.process.exitcode
end

function send_control(process::LoggedProcess, command::AbstractString)
    process.writable || error("$(basename(process.log_path)) has no control input")
    write(process.process, command)
    flush(process.process)
    return nothing
end

function read_log(path::AbstractString)
    return isfile(path) ? read(path, String) : ""
end

read_log(process::LoggedProcess) = read_log(process.log_path)

function wait_for(operation, description::AbstractString; timeout::Real=15.0)
    deadline = time_ns() + round(Int, timeout * 1.0e9)
    while time_ns() < deadline
        result = operation()
        result === nothing || return result
        sleep(0.05)
    end
    error("timed out waiting for $description")
end

function wait_for_text(
    process::LoggedProcess,
    expected::AbstractString;
    timeout::Real=15.0,
)
    return wait_for("$(basename(process.log_path)) to report $(repr(expected))"; timeout) do
        contents = read_log(process)
        occursin(expected, contents) && return contents
        has_exited(process) && error(
            "$(basename(process.log_path)) exited before reporting " *
            "$(repr(expected)) ($(process.process.exitcode)):\n$contents",
        )
        return nothing
    end
end

function stop_process!(process::Union{Nothing,LoggedProcess})
    isnothing(process) && return nothing
    if !has_exited(process)
        try
            process.writable && closewrite(process.process)
        catch
        end
        kill(process.process, Base.SIGTERM)
        if !_wait_for_exit(process.process, 5.0)
            kill(process.process, Base.SIGKILL)
            wait(process.process)
        end
    end
    isopen(process.log) && close(process.log)
    return nothing
end


function link_ports(
    link::AbstractString,
    environment::Dict{String,String},
    output_port::AbstractString,
    input_port::AbstractString,
    ; passive::Bool=false,
)
    run_capture(
        [link, "-r", REMOTE, "-w", (passive ? ["-P"] : String[])...,
         output_port, input_port];
        environment,
        timeout=15.0,
    )
    return nothing
end

function island_command(project, threads)
    return [
        joinpath(Sys.BINDIR, Base.julia_exename()),
        "--project=$project",
        "--startup-file=no",
        "--threads=$threads,0",
        joinpath(REPOSITORY_ROOT, "scripts", "run_pipewire_island.jl"),
    ]
end

function print_logs(processes)
    for (label, process) in pairs(processes)
        isnothing(process) && continue
        contents = read_log(process)
        isempty(contents) && continue
        println(stderr, "--- $label.log")
        print(stderr, contents)
        endswith(contents, '\n') || println(stderr)
    end
    return nothing
end

export LoggedProcess
export NativeInstallation
export NODE_NAME
export REMOTE
export REPOSITORY_ROOT
export has_exited
export island_command
export link_ports
export live_environment
export print_logs
export process_exit_code
export read_log
export require_files
export run_capture
export send_control
export start_logged
export stop_process!
export wait_for
export wait_for_text

end
