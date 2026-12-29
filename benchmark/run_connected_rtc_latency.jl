#!/usr/bin/env julia

include(joinpath(@__DIR__, "scripts", "pipewire_harness.jl"))
using .PipeWireHarness

using HdrHistogram
using JSON
using Pkg
using SHA

const MAX_LATENCY_NS = 10_000_000_000
const QUALIFIED_PIPEWIREAO_VERSION = v"0.10.0"
const QUALIFIED_PIPEWIREAO_JLL_VERSION = v"5.0.0+0"
const SIGNIFICANT_FIGURES = 3
const PERCENTILES = Float64[50.0, 90.0, 99.0, 99.9]
const NATIVE_OPTIMIZATION_FLAGS = ["-O3", "-DNDEBUG"]
const CLIENT_SOURCE = joinpath(
    REPOSITORY_ROOT,
    "scripts",
    "julia_progressive_rtc_latency_client.c",
)
include(joinpath(@__DIR__, "SourceAdmission.jl"))
using .SourceAdmission

const PARAMETER_SOURCE = joinpath(REPOSITORY_ROOT, "scripts", "julia_parameter_source.c")
const RTC_WORKLOADS = Dict(
    "default" => (
        row_block_rows=2,
        blocks_per_frame=32,
        reconstructed_count=221,
        fixture="progressive-rtc-latency.conf",
    ),
)

function workload_configuration(workload::AbstractString)
    haskey(RTC_WORKLOADS, workload) ||
        throw(ArgumentError("workload must be default"))
    return RTC_WORKLOADS[workload]
end

function usage()
    return """
    usage: julia --startup-file=no --project=benchmark \\
      benchmark/run_connected_rtc_latency.jl --output PATH [options]

    Use --build-clients DIR on its own to compile before an isolated run.
    Set JULIA_RTC_BIN_DIR to that directory when running the benchmark.

    Options:
      --frame-rate HZ       Logical 64-row frame rate (default: 500)
      --workload NAME       Benchmark fixture: default
      --warmup-frames N     Untimed frames before measurement (default: 100)
      --sample-frames N     Measured frames per repetition (default: 10000)
      --repetitions N       Independent private-core runs (default: 3)
      --cpu-workers N       CPU progressive reconstruction workers (0)
      --cpu-matrix-layout NAME  Progressive worker matrix: shared
      --island-threads N    Julia threads for the island process (default: 2)
      --readout-us N        Source readout burst duration in microseconds
      --client-cpus LIST    taskset CPU list for the source/sink client
      --island-cpus LIST    taskset CPU list for the Julia island
      --pin-island-threads Pin each Julia island thread to its matching island CPU
      --daemon-cpus LIST    taskset CPU list for the PipeWireAO daemon
      --parameter-cpus LIST taskset CPU list for the Parameter source
      --output PATH         JSON result path; required
      --overload-frame-rate HZ  Finite higher-rate phase after warmup (explicit readout)
      --overload-frames N   First N measured frames overloaded; remainder recovers
      --require-admitted-work  Require exact delivery/commands for all admitted frames
      --require-success     Require zero loss/rejection and all requested samples
      --require-request-process
                          Require at least one delivered driver RequestProcess command
    """
end

function option_value(args, index, name)
    argument = args[index]
    prefix = "$name="
    if startswith(argument, prefix)
        value = argument[(lastindex(prefix) + 1):end]
        isempty(value) && throw(ArgumentError("$name requires a value"))
        return value, index
    end
    index == length(args) && throw(ArgumentError("$name requires a value"))
    return args[index + 1], index + 1
end

function optional_cpu_list(value, name)
    isnothing(value) && return nothing
    value = strip(value)
    isempty(value) && throw(ArgumentError("$name requires a nonempty CPU list"))
    return value
end

function affinity_command(arguments, cpu_list, taskset)
    isnothing(cpu_list) && return arguments
    return [taskset, "-c", cpu_list, arguments...]
end

function parse_arguments(args)
    frame_rate = 500
    workload = "default"
    warmup_frames = 100
    sample_frames = 10_000
    repetitions = 3
    cpu_workers = 0
    cpu_matrix_layout = "shared"
    island_threads = 2
    readout_us = nothing
    client_cpus = nothing
    island_cpus = nothing
    pin_island_threads = false
    daemon_cpus = nothing
    parameter_cpus = nothing
    output = nothing
    require_success = false
    require_admitted_work = false
    overload_frame_rate = nothing
    overload_frames = 0
    require_request_process = false
    index = 1
    while index <= length(args)
        argument = args[index]
        if argument in ("-h", "--help")
            println(usage())
            exit(0)
        elseif argument == "--require-success"
            require_success = true
        elseif argument == "--require-admitted-work"
            require_admitted_work = true
        elseif argument == "--overload-frame-rate" || startswith(argument, "--overload-frame-rate=")
            value, index = option_value(args, index, "--overload-frame-rate")
            overload_frame_rate = parse(Int, value)
        elseif argument == "--overload-frames" || startswith(argument, "--overload-frames=")
            value, index = option_value(args, index, "--overload-frames")
            overload_frames = parse(Int, value)
        elseif argument == "--require-request-process"
            require_request_process = true
        elseif argument == "--pin-island-threads"
            pin_island_threads = true
        elseif argument == "--frame-rate" || startswith(argument, "--frame-rate=")
            value, index = option_value(args, index, "--frame-rate")
            frame_rate = parse(Int, value)
        elseif argument == "--workload" || startswith(argument, "--workload=")
            workload, index = option_value(args, index, "--workload")
        elseif argument == "--warmup-frames" || startswith(argument, "--warmup-frames=")
            value, index = option_value(args, index, "--warmup-frames")
            warmup_frames = parse(Int, value)
        elseif argument == "--sample-frames" || startswith(argument, "--sample-frames=")
            value, index = option_value(args, index, "--sample-frames")
            sample_frames = parse(Int, value)
        elseif argument == "--repetitions" || startswith(argument, "--repetitions=")
            value, index = option_value(args, index, "--repetitions")
            repetitions = parse(Int, value)
        elseif argument == "--cpu-workers" || startswith(argument, "--cpu-workers=")
            value, index = option_value(args, index, "--cpu-workers")
            cpu_workers = parse(Int, value)
        elseif argument == "--cpu-matrix-layout" || startswith(argument, "--cpu-matrix-layout=")
            cpu_matrix_layout, index = option_value(args, index, "--cpu-matrix-layout")
        elseif argument == "--island-threads" || startswith(argument, "--island-threads=")
            value, index = option_value(args, index, "--island-threads")
            island_threads = parse(Int, value)
        elseif argument == "--readout-us" || startswith(argument, "--readout-us=")
            value, index = option_value(args, index, "--readout-us")
            readout_us = parse(Int, value)
        elseif argument == "--client-cpus" || startswith(argument, "--client-cpus=")
            client_cpus, index = option_value(args, index, "--client-cpus")
        elseif argument == "--island-cpus" || startswith(argument, "--island-cpus=")
            island_cpus, index = option_value(args, index, "--island-cpus")
        elseif argument == "--daemon-cpus" || startswith(argument, "--daemon-cpus=")
            daemon_cpus, index = option_value(args, index, "--daemon-cpus")
        elseif argument == "--parameter-cpus" || startswith(argument, "--parameter-cpus=")
            parameter_cpus, index = option_value(args, index, "--parameter-cpus")
        elseif argument == "--output" || startswith(argument, "--output=")
            output, index = option_value(args, index, "--output")
        else
            throw(ArgumentError("unknown argument: $argument\n\n$(usage())"))
        end
        index += 1
    end
    frame_rate > 0 || throw(ArgumentError("frame rate must be positive"))
    workload_configuration(workload)
    warmup_frames > 0 || throw(ArgumentError("warmup frames must be positive"))
    sample_frames > 0 || throw(ArgumentError("sample frames must be positive"))
    repetitions > 0 || throw(ArgumentError("repetitions must be positive"))
    cpu_workers == 0 || throw(ArgumentError("CPU worker count must be zero"))
    cpu_matrix_layout == "shared" || throw(
        ArgumentError("cpu-matrix-layout must be shared"),
    )
    island_threads > 0 || throw(ArgumentError("island thread count must be positive"))
    cpu_workers < island_threads || throw(
        ArgumentError("CPU worker count must be less than island thread count"),
    )
    isnothing(readout_us) || readout_us > 0 ||
        throw(ArgumentError("readout duration must be positive"))
    isnothing(readout_us) || readout_us <= div(1_000_000, frame_rate) || throw(
        ArgumentError("readout duration must not exceed the frame period"),
    )
    total_frames = big(1) + warmup_frames + sample_frames
    total_frames <= div(typemax(UInt32), workload_configuration(workload).blocks_per_frame) ||
        throw(ArgumentError("frame count exceeds the bounded source journal extent"))
    frame_rate <= div(typemax(UInt32), workload_configuration(workload).blocks_per_frame) ||
        throw(ArgumentError("frame rate exceeds the native source extent"))
    if overload_frame_rate !== nothing || overload_frames != 0
        overload_frame_rate !== nothing && overload_frame_rate > frame_rate &&
            0 < overload_frames < sample_frames && readout_us !== nothing ||
            throw(ArgumentError("overload needs a higher rate, finite measured frames, recovery and explicit readout"))
        overload_frame_rate <= div(typemax(UInt32), workload_configuration(workload).blocks_per_frame) ||
            throw(ArgumentError("overload rate exceeds the native source extent"))
        readout_us <= div(1_000_000, overload_frame_rate) ||
            throw(ArgumentError("readout duration exceeds the shortest phase period"))
    end
    client_cpus = optional_cpu_list(client_cpus, "--client-cpus")
    island_cpus = optional_cpu_list(island_cpus, "--island-cpus")
    if pin_island_threads
        island_threads >= cpu_workers + 2 || throw(
            ArgumentError("pinned workers need one Julia thread for the coordinator and one for the quit monitor"),
        )
        isnothing(island_cpus) && throw(
            ArgumentError("--pin-island-threads requires --island-cpus"),
        )
        ids = try
            parse.(Int, split(island_cpus, ','))
        catch
            throw(ArgumentError("pinned island CPUs must be comma-separated integer IDs"))
        end
        length(ids) == island_threads || throw(
            ArgumentError("pinned island CPUs must have one ID per Julia thread"),
        )
        length(unique(ids)) == island_threads || throw(
            ArgumentError("pinned island CPU IDs must be distinct"),
        )
    end
    daemon_cpus = optional_cpu_list(daemon_cpus, "--daemon-cpus")
    parameter_cpus = optional_cpu_list(parameter_cpus, "--parameter-cpus")
    cpu_affinity_requested = any(
        cpu_list -> !isnothing(cpu_list),
        (client_cpus, island_cpus, daemon_cpus, parameter_cpus),
    )
    taskset = if cpu_affinity_requested
        path = Sys.which("taskset")
        isnothing(path) && throw(ArgumentError("CPU affinity requires taskset on PATH"))
        path
    else
        nothing
    end
    isnothing(output) && throw(ArgumentError("--output is required\n\n$(usage())"))
    return (;
        frame_rate,
        workload,
        warmup_frames,
        sample_frames,
        repetitions,
        cpu_workers,
        cpu_matrix_layout,
        island_threads,
        readout_us,
        client_cpus,
        island_cpus,
        pin_island_threads,
        daemon_cpus,
        parameter_cpus,
        taskset,
        output=abspath(output),
        require_success,
        require_admitted_work,
        overload_frame_rate,
        overload_frames,
        require_request_process,
    )
end

function command_text(arguments)
    return string(Cmd(String.(arguments)))
end

function native_build_command(source, destination, native; extra_flags=String[])
    environment = Dict{String,String}(ENV)
    environment["PKG_CONFIG_PATH"] = native.pkg_config_dir
    flags = Base.shell_split(strip(run_capture(
        ["pkg-config", "--cflags", "--libs", "libpipewire-ao-5.0"];
        environment,
    )))
    return [
        "cc",
        "-std=gnu11",
        "-Wall",
        "-Wextra",
        "-Werror",
        NATIVE_OPTIMIZATION_FLAGS...,
        extra_flags...,
        source,
        "-o",
        destination,
        flags...,
        "-Wl,-rpath,$(native.library_dir)",
        "-lm",
    ]
end

function result_counters(text; prefix="RESULT ")
    result_line = only(filter(line -> startswith(line, prefix), split(text, '\n')))
    counters = Dict{String,Int}()
    for field in split(result_line)[2:end]
        name, value = split(field, '='; limit=2)
        counters[name] = parse(Int, value)
    end
    return counters
end

function julia_process_callbacks(text)
    result = match(r"JULIA_PROGRESSIVE_RESULT callbacks=(\d+)", text)
    isnothing(result) && error("Julia RTC island did not report its callback count")
    return parse(Int, only(result.captures))
end

function raw_rows(path)
    lines = readlines(path)
    isempty(lines) && error("raw CSV is empty: $path")
    names = split(first(lines), ',')
    expected = [
        "frame",
        "sequence",
        "nominal_first_block_deadline_ns",
        "actual_first_publication_ns",
        "terminal_publication_ns",
        "command_receipt_ns",
        "first_publication_to_command_ns",
        "terminal_publication_to_command_ns",
        "deadline_to_command_ns",
    ]
    names == expected || error("raw CSV has unexpected columns: $(join(names, ','))")
    return [
        Dict(name => parse(Int64, value) for (name, value) in zip(names, split(line, ',')))
        for line in lines[2:end] if !isempty(line)
    ]
end

function histogram_record(rows, field)
    histogram = HdrHistogram.Histogram(1, MAX_LATENCY_NS, SIGNIFICANT_FIGURES)
    for row in rows
        value = row[field]
        0 < value <= MAX_LATENCY_NS || error(
            "$field latency $value ns is outside the configured histogram range",
        )
        HdrHistogram.record_value!(histogram, value)
    end
    if isempty(rows)
        return Dict(
            "samples" => 0,
            "mean_ns" => nothing,
            "p50_ns" => nothing,
            "p90_ns" => nothing,
            "p99_ns" => nothing,
            "p99_9_ns" => nothing,
            "max_ns" => nothing,
            "histogram" => Dict(
                "lowest_discernible_value_ns" => 1,
                "highest_trackable_value_ns" => MAX_LATENCY_NS,
                "significant_figures" => SIGNIFICANT_FIGURES,
                "recorded_buckets" => Any[],
            ),
        )
    end
    values = zeros(Int64, length(PERCENTILES))
    HdrHistogram.value_at_percentile(histogram, PERCENTILES, values)
    buckets = [
        Dict(
            "value_ns" => bucket.value_iterated_to,
            "count" => bucket.count_at_value_iterated_to,
        ) for bucket in HdrHistogram.RecordedValuesIterator(histogram)
    ]
    return Dict(
        "samples" => length(rows),
        "mean_ns" => HdrHistogram.mean(histogram),
        "p50_ns" => values[1],
        "p90_ns" => length(rows) >= 10 ? values[2] : nothing,
        "p99_ns" => length(rows) >= 100 ? values[3] : nothing,
        "p99_9_ns" => length(rows) >= 1000 ? values[4] : nothing,
        "max_ns" => max(histogram),
        "histogram" => Dict(
            "lowest_discernible_value_ns" => 1,
            "highest_trackable_value_ns" => MAX_LATENCY_NS,
            "significant_figures" => SIGNIFICANT_FIGURES,
            "recorded_buckets" => buckets,
        ),
    )
end

function validate_success(counters, options, rows)
    total_frames = 1 + options.warmup_frames + options.sample_frames
    total_blocks = workload_configuration(options.workload).blocks_per_frame * total_frames
    required = Dict(
        "scheduled_blocks" => total_blocks,
        "accepted_blocks" => total_blocks,
        "source_admitted_blocks" => total_blocks,
        "produced_blocks" => total_blocks,
        "completed_graph_triggers" => total_blocks,
        "julia_process_callbacks" => total_blocks,
        "command_frames" => total_frames,
        "priming_command_frames" => 1,
        "warmup_command_frames" => options.warmup_frames,
        "measured_command_frames" => options.sample_frames,
        "missed_arrivals" => 0,
        "coalesced_or_unserved_arrivals" => 0,
        "missed_or_overwritten_arrivals" => 0,
        "warmup_incomplete_frames" => 0,
        "warmup_complete_frames_without_command" => 0,
        "incomplete_frames" => 0,
        "complete_frames_without_command" => 0,
        "zero_command_frames" => 0,
        "priming_incomplete_frames" => 0,
        "priming_complete_frames_without_command" => 0,
        "source_rejected_frames" => 0,
        "source_pending_rows" => 0,
        "source_reserved_rows" => 0,
        "trigger_failures" => 0,
        "source_pending_row_limit" => 2 * workload_configuration(options.workload).blocks_per_frame,
    )
    failures = [
        "$name=$(get(counters, name, "missing")), expected=$expected"
        for (name, expected) in required if get(counters, name, nothing) != expected
    ]
    length(rows) == options.sample_frames || push!(
        failures,
        "raw_rows=$(length(rows)), expected=$(options.sample_frames)",
    )
    pending_limit = required["source_pending_row_limit"]
    for name in ("max_source_pending_rows", "max_source_reserved_rows")
        maximum = get(counters, name, nothing)
        maximum isa Integer && 0 <= maximum <= pending_limit ||
            push!(failures, "$name=$maximum exceeds the source bound $pending_limit")
    end
    isempty(failures) || error("require-success gate failed: " * join(failures, "; "))
    return nothing
end

function validate_callback_trace(island_text, path, options)
    workload = workload_configuration(options.workload)
    total_blocks = workload.blocks_per_frame *
                   (1 + options.warmup_frames + options.sample_frames)
    records = collect(eachmatch(
        r"(?m)^JULIA_CALLBACK_TRACE records=(\d+) omitted=(\d+) path=(.+)$",
        island_text,
    ))
    length(records) == 1 || error("require-success needs exactly one callback trace report")
    record = only(records)
    parse(Int, record[1]) == total_blocks || error("callback trace record count mismatch")
    parse(Int, record[2]) == 0 || error("callback trace omitted records")
    abspath(record[3]) == abspath(path) || error("callback trace path mismatch")
    lines = readlines(path)
    length(lines) == total_blocks + 1 || error("callback trace file extent mismatch")
    header = split(first(lines), ',')
    length(header) >= 5 && header[1:5] ==
        ["callback", "sequence", "offset", "start_ns", "end_ns"] ||
        error("callback trace header mismatch")
    for (index, line) in enumerate(Iterators.drop(lines, 1))
        fields = split(line, ',')
        length(fields) == length(header) || error("callback trace row extent mismatch")
        callback, sequence, offset, start_ns, end_ns = parse.(UInt64, fields[1:5])
        expected_sequence = (index - 1) ÷ workload.blocks_per_frame + 1
        expected_offset = ((index - 1) % workload.blocks_per_frame) * workload.row_block_rows
        (callback, sequence, offset) == (index, expected_sequence, expected_offset) ||
            error("callback trace identity/order mismatch at row $index")
        0 < start_ns <= end_ns || error("callback trace timestamp ordering mismatch")
    end
    return Dict(
        "enabled" => true,
        "path" => abspath(path),
        "records" => total_blocks,
        "omitted" => 0,
        "sequence_and_offset_verified" => true,
        "sha256" => bytes2hex(sha256(read(path))),
    )
end

function validate_request_process(counters)
    get(counters, "request_process_commands", 0) > 0 || error(
        "require-request-process gate failed: request_process_commands=" *
        string(get(counters, "request_process_commands", "missing")),
    )
    return nothing
end

function git_record()
    revision = readchomp(Cmd(`git rev-parse HEAD`; dir=REPOSITORY_ROOT))
    status = read(Cmd(`git status --porcelain`; dir=REPOSITORY_ROOT), String)
    return Dict("revision" => revision, "dirty" => !isempty(status), "status" => status)
end

function cpu_model()
    for line in eachline("/proc/cpuinfo")
        startswith(line, "model name") || continue
        return strip(split(line, ':'; limit=2)[2])
    end
    return "unknown"
end

function package_record()
    result = Dict{String,String}()
    for dependency in values(Pkg.dependencies())
        isnothing(dependency.version) && continue
        dependency.name in ("FilterGraphAlgorithms", "FilterGraphs", "FilterGraphPipeWire",
                            "HdrHistogram", "JSON", "PipeWireAO", "PipeWireAO_jll", "ThreadPinning") ||
            continue
        result[dependency.name] = string(dependency.version)
    end
    return result
end

function cpu_governor()
    path = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
    return isfile(path) ? strip(read(path, String)) : "unavailable"
end

function negotiated_rates(text)
    match_result = match(
        r"NEGOTIATED source_rate=(\d+)/(\d+) command_rate=(\d+)/(\d+)",
        text,
    )
    isnothing(match_result) && error("native client did not report negotiated rates")
    values = parse.(Int, match_result.captures)
    return Dict(
        "source_row_blocks_per_second" => Dict(
            "numerator" => values[1],
            "denominator" => values[2],
        ),
        "controller_commands_per_second" => Dict(
            "numerator" => values[3],
            "denominator" => values[4],
        ),
    )
end

function run_repetition(
    repetition,
    options,
    native,
    client_path,
    parameter_path,
    project,
    temporary,
)
    runtime = joinpath(temporary, "runtime-$repetition")
    mkpath(runtime)
    environment = live_environment(runtime, native)
    environment["PIPEWIREAO_REMOTE"] = REMOTE
    environment["JULIA_RTC_FRAME_RATE"] = string(options.frame_rate)
    delete!(environment, "JULIA_RTC_PIN_CPUS")
    if options.pin_island_threads
        environment["JULIA_RTC_PIN_CPUS"] = options.island_cpus
    end
    environment["OPENBLAS_NUM_THREADS"] = "1"
    callback_trace = Dict{String,Any}("enabled" => false)
    trace_path = nothing
    environment["JULIA_RTC_TRACE_CALLBACKS"] = "0"
    if options.require_success || options.require_admitted_work
        total_blocks = workload_configuration(options.workload).blocks_per_frame *
                       (1 + options.warmup_frames + options.sample_frames)
        stem, _ = splitext(abspath(options.output))
        trace_directory = get(environment, "JULIA_RTC_TRACE_DIR", "$stem.traces")
        isempty(trace_directory) && (trace_directory = "$stem.traces")
        if options.repetitions > 1
            trace_directory = joinpath(trace_directory, "run-$repetition")
        end
        mkpath(trace_directory)
        trace_path = joinpath(abspath(trace_directory), "julia-graph-callbacks.csv")
        # A prior artifact cannot satisfy this run's fresh trace gate.
        ispath(trace_path) && error("callback trace already exists: $trace_path")
        environment["JULIA_RTC_TRACE_DIR"] = abspath(trace_directory)
        environment["JULIA_RTC_TRACE_CALLBACKS"] = string(total_blocks)
        callback_trace["capacity"] = total_blocks
    end
    quit_request = joinpath(temporary, "julia-$repetition.quit.request")
    environment["JULIA_ISLAND_QUIT_REQUEST"] = quit_request
    stem, _ = splitext(options.output)
    raw_path = "$stem.run-$repetition.csv"
    arrival_path = "$stem.run-$repetition.arrivals.csv"
    ispath(raw_path) && error("command CSV already exists: $raw_path")
    ispath(arrival_path) && error("source journal already exists: $arrival_path")
    daemon_args = [native.daemon, "-c", "fgn-live.conf"]
    island_args = island_command(project, options.island_threads)
    client_args = [
        client_path,
        "--frame-rate",
        string(options.frame_rate),
        "--warmup-frames",
        string(options.warmup_frames),
        "--sample-frames",
        string(options.sample_frames),
        "--csv",
        raw_path,
        "--arrival-csv",
        arrival_path,
    ]
    isnothing(options.readout_us) || append!(
        client_args,
        ["--readout-us", string(options.readout_us)],
    )
    options.overload_frame_rate === nothing || append!(client_args,
        ["--overload-frame-rate", string(options.overload_frame_rate),
         "--overload-frames", string(options.overload_frames)])
    parameter_args = [parameter_path, "--reconstructor"]
    daemon_args = affinity_command(daemon_args, options.daemon_cpus, options.taskset)
    island_args = affinity_command(island_args, options.island_cpus, options.taskset)
    client_args = affinity_command(client_args, options.client_cpus, options.taskset)
    parameter_args = affinity_command(parameter_args, options.parameter_cpus, options.taskset)
    link_commands = [
        [native.link, "-r", REMOTE, "-w", "$(NODE_NAME):output", "rtc-command-sink:input_1"],
        [native.link, "-r", REMOTE, "-w", "julia-reconstructor-source:output_1", "$(NODE_NAME):reconstructor"],
        [native.link, "-r", REMOTE, "-w", "rtc-row-source:output_1", "$(NODE_NAME):row-block"],
    ]
    daemon = julia = client = parameter = nothing
    try
        daemon = start_logged(
            daemon_args,
            joinpath(temporary, "daemon-$repetition.log");
            environment,
            directory=native.root,
        )
        wait_for("private PipeWireAO socket") do
            ispath(joinpath(runtime, REMOTE)) ? true : nothing
        end
        julia = start_logged(
            island_args,
            joinpath(temporary, "julia-$repetition.log");
            environment,
        )
        wait_for_text(julia, "JULIA_ISLAND_CONNECT_ACCEPTED"; timeout=120.0)
        client = start_logged(
            client_args,
            joinpath(temporary, "client-$repetition.log");
            environment,
            writable=true,
        )
        wait_for_text(client, "CONNECT_ACCEPTED")
        parameter = start_logged(
            parameter_args,
            joinpath(temporary, "parameter-$repetition.log");
            environment,
            writable=true,
        )
        wait_for_text(parameter, "CONNECT_ACCEPTED")
        # The output sink is linked before the source driver so no detector
        # arrival can precede command-path activation.
        link_ports(native.link, environment, "$(NODE_NAME):output", "rtc-command-sink:input_1")
        link_ports(
            native.link,
            environment,
            "julia-reconstructor-source:output_1",
            "$(NODE_NAME):reconstructor",
        )
        link_ports(native.link, environment, "rtc-row-source:output_1", "$(NODE_NAME):row-block")
        wait_for_text(client, "READY"; timeout=120.0)
        wait_for_text(parameter, "STREAMING"; timeout=30.0)
        # The graph already adopted the deterministic matrix through the public
        # Julia control API before Node publication. This correctly formatted
        # follower stays silent; its link only satisfies activation.
        send_control(client, "s")
        wait_for_text(client, "STREAMING"; timeout=30.0)
        timeout = 180.0 +
                  (1 + options.warmup_frames + options.sample_frames) / options.frame_rate
        client_result = process_exit_code(client; timeout)
        client_text = read_log(client)
        iszero(client_result) || error("native RTC client failed ($client_result):\n$client_text")
        counters = result_counters(client_text)
        rows = raw_rows(raw_path)
        send_control(parameter, "q")
        parameter_result = process_exit_code(parameter; timeout=15.0)
        iszero(parameter_result) || error(
            "reconstructor Parameter source failed ($parameter_result):\n" *
            read_log(parameter),
        )
        touch(quit_request)
        julia_result = process_exit_code(julia; timeout=30.0)
        iszero(julia_result) || error(
            "Julia RTC island failed ($julia_result):\n$(read_log(julia))",
        )
        island_text = read_log(julia)
        counters["julia_process_callbacks"] = julia_process_callbacks(island_text)
        pool = result_counters(client_text; prefix="SOURCE_DIAGNOSTIC ")
        if options.require_success
            pool["max_buffers"] == 32 && pool["maxsize"] == 512 ||
                error("unexpected source loan pool: $pool")
            rates = negotiated_rates(client_text)
            for (key, rate) in (("source_row_blocks_per_second", 32 * options.frame_rate),
                                ("controller_commands_per_second", options.frame_rate))
                rates[key] == Dict("numerator" => rate, "denominator" => 1) ||
                    error("unexpected negotiated rate for $key")
            end
        end
        admission = Dict{String,Any}("enabled" => false)
        if options.require_admitted_work
            admission = validate_admitted_work(arrival_path, trace_path, island_text, counters,
                options, workload_configuration(options.workload), rows)
            merge!(callback_trace, Dict("enabled" => true, "path" => trace_path,
                "records" => admission["published_callback_rows"], "omitted" => 0,
                "sequence_and_offset_verified" => true,
                "sha256" => admission["callback_trace_sha256"]))
        end
        options.require_success && validate_success(counters, options, rows)
        if options.require_success
            merge!(callback_trace, validate_callback_trace(island_text, trace_path, options))
        end
        options.require_request_process && validate_request_process(counters)
        has_exited(daemon) && error("PipeWireAO daemon exited during RTC benchmark")
        return Dict(
            "repetition" => repetition,
            "raw_csv" => raw_path,
            "source_journal" => arrival_path,
            "admitted_work" => admission,
            "counters" => counters,
            "source_pool" => pool,
            "island_log" => island_text,
            "callback_trace" => callback_trace,
            "negotiated_rates" => negotiated_rates(client_text),
            "first_publication_to_command" =>
                histogram_record(rows, "first_publication_to_command_ns"),
            "terminal_publication_to_command" =>
                histogram_record(rows, "terminal_publication_to_command_ns"),
            "deadline_to_command" => histogram_record(rows, "deadline_to_command_ns"),
            "commands" => Dict(
                "daemon" => command_text(daemon_args),
                "island" => command_text(island_args),
                "client" => command_text(client_args),
                "parameter_source" => command_text(parameter_args),
                "links" => command_text.(link_commands),
            ),
        )
    catch
        print_logs((daemon=daemon, julia=julia, client=client, parameter=parameter))
        rethrow()
    finally
        stop_process!(client)
        stop_process!(parameter)
        if !isnothing(julia) && !has_exited(julia)
            touch(quit_request)
            try
                process_exit_code(julia; timeout=5.0)
            catch
            end
        end
        stop_process!(julia)
        stop_process!(daemon)
    end
end

function build_provenance(client_path, parameter_path, build_commands)
    return Dict(
        "git" => git_record(),
        "julia_version" => string(VERSION),
        "packages" => package_record(),
        "artifact" => PipeWireHarness.PipeWireAO_jll.artifact_dir,
        "fixture_sha256" => bytes2hex(sha256(read(joinpath(REPOSITORY_ROOT, "fixtures", "pipewire", "progressive-rtc-latency.conf")))),
        "source_sha256" => bytes2hex(sha256(read(CLIENT_SOURCE))),
        "source_binary_sha256" => bytes2hex(sha256(read(client_path))),
        "parameter_source_sha256" => bytes2hex(sha256(read(PARAMETER_SOURCE))),
        "parameter_binary_sha256" => bytes2hex(sha256(read(parameter_path))),
        "harness_sha256" => bytes2hex(sha256(read(@__FILE__))),
        "admitted_work_oracle_sha256" => bytes2hex(sha256(read(joinpath(@__DIR__, "SourceAdmission.jl")))),
        "owner_script_sha256" => bytes2hex(sha256(read(joinpath(REPOSITORY_ROOT, "scripts", "run_pipewire_island.jl")))),
        "native_build_commands" => build_commands,
    )
end

# Split compilation from execution so rtc-run only launches the qualification.
function native_clients(native, directory; build)
    root = abspath(directory)
    client = joinpath(root, "julia-progressive-rtc-latency-client")
    parameter = joinpath(root, "julia-reconstructor-source")
    commands = [
        native_build_command(CLIENT_SOURCE, client, native;
            extra_flags=["-DROW_BLOCK_ROWS=2", "-DCOMMAND_ELEMENTS=221"]),
        native_build_command(PARAMETER_SOURCE, parameter, native;
            extra_flags=["-DRECONSTRUCTOR_ROWS=221"]),
    ]
    receipt = joinpath(root, "native.sha256")
    if build
        mkpath(root)
        foreach(run_capture, commands)
    end
    files = (CLIENT_SOURCE, PARAMETER_SOURCE, client, parameter)
    hashes = join((bytes2hex(sha256(read(path))) for path in files), "\n")
    identity = join(command_text.(commands), "\n") * "\n" * hashes * "\n"
    if build
        write(receipt, identity)
    elseif read(receipt, String) != identity
        error("native benchmark inputs changed, rebuild the clients")
    end
    return client, parameter, command_text.(commands)
end

function main(args)
    pkgversion(PipeWireHarness.PipeWireAO) == QUALIFIED_PIPEWIREAO_VERSION || error(
        "benchmark requires registered PipeWireAO $(QUALIFIED_PIPEWIREAO_VERSION), found " *
        string(pkgversion(PipeWireHarness.PipeWireAO)),
    )
    pkgversion(PipeWireHarness.PipeWireAO_jll) == QUALIFIED_PIPEWIREAO_JLL_VERSION || error(
        "benchmark requires registered PipeWireAO_jll $(QUALIFIED_PIPEWIREAO_JLL_VERSION), found " *
        string(pkgversion(PipeWireHarness.PipeWireAO_jll)),
    )
    native = PipeWireHarness.registered_native_installation()
    require_files([CLIENT_SOURCE, PARAMETER_SOURCE, native.daemon, native.link])
    if length(args) == 2 && args[1] == "--build-clients"
        native_clients(native, args[2]; build=true)
        return nothing
    end
    options = parse_arguments(args)
    mkpath(dirname(options.output))
    result = mktempdir(prefix="connected-rtc-latency-") do temporary
        project = dirname(Base.active_project())
        workload = workload_configuration(options.workload)
        directory = get(ENV, "JULIA_RTC_BIN_DIR", temporary)
        isempty(directory) && error("JULIA_RTC_BIN_DIR cannot be empty")
        client_path, parameter_path, build_commands =
            native_clients(native, directory; build=directory == temporary)
        # Preserve exact build identity even when a later strict gate rejects.
        # This is a cold diagnostic artifact, never a live readiness/control file.
        stem, _ = splitext(options.output)
        provenance_path = "$stem.build.json"
        for path in (options.output, provenance_path)
            ispath(path) && error("use a fresh output path, found $path")
        end
        provenance = build_provenance(client_path, parameter_path, build_commands)
        provenance["invocation"] = [PROGRAM_FILE, args...]
        open(provenance_path, "w") do io
            JSON.json(io, provenance; pretty=true)
            println(io)
        end
        runs = [
            run_repetition(
                repetition,
                options,
                native,
                client_path,
                parameter_path,
                project,
                temporary,
            ) for repetition in 1:options.repetitions
        ]
        Dict(
            "format_version" => 1,
            "operation_boundary" =>
                "nominal first calibrated $(workload.row_block_rows)x64 row-block deadline or actual first/terminal publication in the native source through PipeWireAO transport, Julia progressive $(workload.reconstructed_count)x3600 dense reconstruction and leaky control, to command receipt in the same native process",
            "load_model" =>
                "schedule-preserving open loop: $(workload.blocks_per_frame) row-block arrivals per logical frame, independent of graph completion; two pending source frames reserved at first arrival, whole new frame rejected on overload",
            "source_admission" => Dict(
                "pending_frames" => 2,
                "pending_row_limit" => 2 * workload.blocks_per_frame,
                "accepted_blocks_semantics" => "legacy alias of source_admitted_blocks; unique nominal arrivals admitted to the source FIFO, not trigger acceptance or receiver delivery",
                "trigger_counters_semantics" => "raw native return codes; completed_graph_triggers counts local completion bookkeeping, not receiver delivery",
                "drain_grace_seconds" => 2,
            ),
            "clock" => "CLOCK_MONOTONIC in the native source/sink process",
            "workload" => Dict(
                "variant" => options.workload,
                "frame_rate_hz" => options.frame_rate,
                "row_block_rate_hz" => workload.blocks_per_frame * options.frame_rate,
                "warmup_frames" => options.warmup_frames,
                "first_use_priming_frames" => 1,
                "measured_frames" => options.sample_frames,
                "repetitions" => options.repetitions,
                "cpu_workers" => options.cpu_workers,
                "cpu_matrix_layout" => options.cpu_matrix_layout,
                "island_threads" => options.island_threads,
                "pin_island_threads" => options.pin_island_threads,
                "readout_us" => options.readout_us,
                "overload_frame_rate_hz" => options.overload_frame_rate,
                "overload_frames" => options.overload_frames,
                "cpu_affinity_masks" => Dict(
                    "client" => options.client_cpus,
                    "island" => options.island_cpus,
                    "daemon" => options.daemon_cpus,
                    "parameter_source" => options.parameter_cpus,
                ),
                "detector_shape" => [64, 64],
                "row_block_shape" => [workload.row_block_rows, 64],
                "blocks_per_frame" => workload.blocks_per_frame,
                "reconstructor_shape" => [workload.reconstructed_count, 3600],
                "controller_command_extent" => workload.reconstructed_count,
                "reconstructor_seed" =>
                    "R[row,column] = Float32(mod(37*row + 17*column, 101) - 50) * 1e-5",
            ),
            "build_provenance" => provenance_path,
            "require_success" => options.require_success,
            "require_admitted_work" => options.require_admitted_work,
            "require_request_process" => options.require_request_process,
            "invocation" => command_text([Base.julia_cmd().exec..., PROGRAM_FILE, args...]),
            "native_build_commands" => build_commands,
            "environment" => Dict(
                "git" => git_record(),
                "source_sha256" => bytes2hex(sha256(read(CLIENT_SOURCE))),
                "source_binary_sha256" => bytes2hex(sha256(read(client_path))),
                "owner_script_sha256" => provenance["owner_script_sha256"],
                "harness_sha256" => provenance["harness_sha256"],
                "admitted_work_oracle_sha256" => provenance["admitted_work_oracle_sha256"],
                "julia_version" => string(VERSION),
                "cpu_model" => cpu_model(),
                "logical_cpu_threads" => Sys.CPU_THREADS,
                "kernel" => strip(read(`uname -srvmo`, String)),
                "active_project" => Base.active_project(),
                "packages" => package_record(),
                "pipewireao_artifact" => native.root,
                "native_compiler" => first(split(read(`cc --version`, String), '\n')),
                "native_compile_flags" => NATIVE_OPTIMIZATION_FLAGS,
                "harness_julia_threads" => Threads.nthreads(),
                "island_julia_threads" => options.island_threads,
                "island_cpu_progressive_workers" => options.cpu_workers,
                "island_openblas_threads" => 1,
                "cpu_governor" => cpu_governor(),
                "affinity" => isnothing(options.taskset) ?
                              "not set by this harness" : "set with taskset -c",
                "cpu_affinity" => Dict(
                    "taskset" => options.taskset,
                    "client_cpus" => options.client_cpus,
                    "island_cpus" => options.island_cpus,
                    "daemon_cpus" => options.daemon_cpus,
                    "parameter_cpus" => options.parameter_cpus,
                ),
                "real_time_priority" => "not requested by this harness",
                "cpu_and_power_isolation" => "not configured by this harness",
            ),
            "runs" => runs,
        )
    end
    open(options.output, "w") do io
        JSON.json(io, result; pretty=true)
        println(io)
    end
    for run in result["runs"]
        latency = run["terminal_publication_to_command"]
        println(
            "run $(run["repetition"]): samples=$(latency["samples"]) " *
            "terminal-to-command p50=$(latency["p50_ns"]) ns " *
            "p99=$(something(latency["p99_ns"], "unsupported")) ns " *
            "max=$(latency["max_ns"]) ns",
        )
    end
    println("wrote ", options.output)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
