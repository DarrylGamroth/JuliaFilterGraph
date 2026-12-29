using Test

include(joinpath(@__DIR__, "..", "run_connected_rtc_latency.jl"))

@testset "connected RTC records JSON.jl dependency" begin
    packages = package_record()
    @test haskey(packages, "JSON")
    @test !haskey(packages, "JSON3")
end

@testset "connected RTC RequestProcess qualification gate" begin
    options = parse_arguments([
        "--output",
        "request-process.json",
        "--require-request-process",
    ])
    @test options.require_request_process
    @test !options.require_success

    counters = result_counters(
        "RESULT scheduled_blocks=32 request_process_commands=2 command_frames=1",
    )
    @test counters["request_process_commands"] == 2
    @test result_counters(
        "SOURCE_DIAGNOSTIC buffers=0 max_buffers=32 maxsize=512";
        prefix="SOURCE_DIAGNOSTIC ",
    ) == Dict("buffers" => 0, "max_buffers" => 32, "maxsize" => 512)
    @test julia_process_callbacks("JULIA_PROGRESSIVE_RESULT callbacks=32") == 32
    @test_throws ErrorException julia_process_callbacks("no callback result")
    @test validate_request_process(counters) === nothing
    @test_throws ErrorException validate_request_process(Dict{String,Int}())
    @test_throws ErrorException validate_request_process(
        Dict("request_process_commands" => 0),
    )
end

@testset "connected RTC success gate requires Julia admission" begin
    options = parse_arguments([
        "--output",
        "success.json",
        "--warmup-frames",
        "1",
        "--sample-frames",
        "1",
        "--require-success",
    ])
    total_blocks = 32 * (1 + options.warmup_frames + options.sample_frames)
    counters = Dict(
        "scheduled_blocks" => total_blocks,
        "accepted_blocks" => total_blocks,
        "source_admitted_blocks" => total_blocks,
        "produced_blocks" => total_blocks,
        "completed_graph_triggers" => total_blocks,
        "julia_process_callbacks" => total_blocks,
        "command_frames" => 3,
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
        "source_pending_row_limit" => 64,
        "max_source_pending_rows" => 64,
        "max_source_reserved_rows" => 64,
    )

    @test validate_success(counters, options, [nothing]) === nothing
    counters["julia_process_callbacks"] -= 1
    @test_throws ErrorException validate_success(counters, options, [nothing])
    counters["julia_process_callbacks"] += 1
    for field in ("zero_command_frames", "source_rejected_frames", "source_pending_rows",
                  "source_reserved_rows", "trigger_failures", "priming_incomplete_frames",
                  "priming_complete_frames_without_command")
        counters[field] = 1
        @test_throws ErrorException validate_success(counters, options, [nothing])
        counters[field] = 0
    end
    counters["max_source_reserved_rows"] = 65
    @test_throws ErrorException validate_success(counters, options, [nothing])
end

@testset "connected RTC exact callback identity gate" begin
    for workload in keys(RTC_WORKLOADS)
        options = parse_arguments([
            "--output", "trace.json", "--workload", workload,
            "--warmup-frames", "1", "--sample-frames", "1", "--require-success",
        ])
        shape = workload_configuration(workload)
        total = 3 * shape.blocks_per_frame
        mktempdir() do directory
            path = joinpath(directory, "julia-graph-callbacks.csv")
            header = "callback,sequence,offset,start_ns,end_ns"
            rows = ["$i,$((i-1) ÷ shape.blocks_per_frame + 1),$(((i-1) % shape.blocks_per_frame) * shape.row_block_rows),1,2"
                    for i in 1:total]
            write(path, join([header; rows], '\n') * "\n")
            report = "JULIA_CALLBACK_TRACE records=$total omitted=0 path=$path\n"
            @test validate_callback_trace(report, path, options)["records"] == total
            @test_throws ErrorException validate_callback_trace(report * report, path, options)
            @test_throws ErrorException validate_callback_trace(
                replace(report, "omitted=0" => "omitted=1"), path, options)
            @test_throws ErrorException validate_callback_trace(report, path * ".other", options)
            # Matching counts cannot hide duplicate, replaced, or reordered identities.
            bad_rows = copy(rows)
            bad_rows[2] = "2,1,0,1,2"
            write(path, join([header; bad_rows], '\n') * "\n")
            @test_throws ErrorException validate_callback_trace(report, path, options)
            write(path, join([header; rows[1:end-1]], '\n') * "\n")
            @test_throws ErrorException validate_callback_trace(report, path, options)
            write(path, join([header; rows; last(rows)], '\n') * "\n")
            @test_throws ErrorException validate_callback_trace(report, path, options)
        end
    end
end

@testset "finite open-loop phases reject invalid preparation" begin
    args = ["--output", "phase.json", "--warmup-frames", "1", "--sample-frames", "5",
        "--frame-rate", "500", "--overload-frame-rate", "2000", "--overload-frames", "2",
        "--readout-us", "500", "--require-admitted-work"]
    options = parse_arguments(args)
    @test options.require_admitted_work && !options.require_success
    @test options.overload_frames == 2 && options.overload_frame_rate == 2000
    @test_throws ArgumentError parse_arguments(replace(args, "2000" => "4000"))
    @test_throws ArgumentError parse_arguments(replace(args, "2000" => "500"))
    @test_throws ArgumentError parse_arguments(replace(args, "2" => "5"))
    @test_throws ArgumentError parse_arguments(["--output", "overflow.json", "--sample-frames", string(typemax(UInt32))])
    shape = workload_configuration("default")
    @test SourceAdmission.deadline_offset(2, 0, options, shape) == 4_000_000
    @test SourceAdmission.deadline_offset(4, 0, options, shape) == 5_000_000
    @test SourceAdmission.deadline_offset(5, 0, options, shape) == 7_000_000
end

@testset "admitted-work oracle preserves every original row and explicit loss" begin
    options = parse_arguments(["--output", "admitted.json", "--warmup-frames", "1",
        "--sample-frames", "5", "--frame-rate", "500", "--overload-frame-rate", "2000",
        "--overload-frames", "2", "--readout-us", "500", "--require-admitted-work"])
    shape = workload_configuration("default")
    for rejected_frame in (0, 1, 2)
        mktempdir() do directory
            journal_path = joinpath(directory, "arrivals.csv")
            trace_path = joinpath(directory, "callbacks.csv")
            lines = [join(SourceAdmission.JOURNAL_HEADER, ',')]
            trace = ["callback,sequence,offset,start_ns,end_ns"]
            raw = Dict{String,Int64}[]
            for frame in 0:6
                reject = frame == rejected_frame
                first_nominal = 1_000_000_000 + SourceAdmission.deadline_offset(frame, 0, options, shape)
                terminal = 1_000_000_000 + SourceAdmission.deadline_offset(frame, 31, options, shape) + 10
                command = reject ? 0 : terminal + 10
                for block in 0:31
                    nominal = 1_000_000_000 + SourceAdmission.deadline_offset(frame, block, options, shape)
                    publication = reject ? 0 : nominal + 10
                    push!(lines, join((frame * 32 + block, frame + 1, block * 2,
                        SourceAdmission.phase_name(frame, options), nominal, Int(reject),
                        reject ? 4 : 3, publication, command), ','))
                    reject || push!(trace, "$(length(trace)),$(frame+1),$(block*2),$(publication+1),$(publication+2)")
                end
                if frame >= 2 && !reject
                    push!(raw, Dict("frame" => frame - 1, "sequence" => frame + 1,
                        "nominal_first_block_deadline_ns" => first_nominal,
                        "actual_first_publication_ns" => first_nominal + 10,
                        "terminal_publication_ns" => terminal, "command_receipt_ns" => command,
                        "first_publication_to_command_ns" => command - first_nominal - 10,
                        "terminal_publication_to_command_ns" => 10,
                        "deadline_to_command_ns" => command - first_nominal))
                end
            end
            write(journal_path, join(lines, '\n') * "\n")
            write(trace_path, join(trace, '\n') * "\n")
            report = "JULIA_CALLBACK_TRACE records=192 omitted=0 path=$trace_path\n"
            counters = Dict("scheduled_blocks" => 224, "source_admitted_blocks" => 192,
                "accepted_blocks" => 192, "produced_blocks" => 192, "completed_graph_triggers" => 192,
                "julia_process_callbacks" => 192, "source_rejected_frames" => 1, "missed_arrivals" => 32,
                "missed_or_overwritten_arrivals" => 32, "coalesced_or_unserved_arrivals" => 0,
                "source_pending_rows" => 0, "source_reserved_rows" => 0, "trigger_failures" => 0,
                "zero_command_frames" => 0, "command_frames" => 6, "priming_command_frames" => Int(rejected_frame != 0),
                "warmup_command_frames" => Int(rejected_frame != 1), "measured_command_frames" => 5 - Int(rejected_frame >= 2),
                "priming_incomplete_frames" => Int(rejected_frame == 0), "warmup_incomplete_frames" => Int(rejected_frame == 1), "incomplete_frames" => Int(rejected_frame >= 2),
                "priming_complete_frames_without_command" => 0, "warmup_complete_frames_without_command" => 0,
                "complete_frames_without_command" => 0, "source_pending_row_limit" => 64,
                "max_source_pending_rows" => 64, "max_source_reserved_rows" => 64)
            result = validate_admitted_work(journal_path, trace_path, report, counters, options, shape, raw)
            @test result["verified"] && !result["offered_success"]
            @test result["explicit_whole_frame_rejections"] == 1
            @test result["phase_summary"]["recovery"]["admitted_frames"] == 3
            @test_throws ErrorException validate_success(counters, options, raw)
            # Equal counts cannot hide a duplicated/reordered published Header pair.
            bad_trace = copy(trace); bad_trace[3] = bad_trace[2]
            write(trace_path, join(bad_trace, '\n') * "\n")
            @test_throws ErrorException validate_admitted_work(journal_path, trace_path, report, counters, options, shape, raw)
            write(trace_path, join(trace, '\n') * "\n")
            # A partially rejected frame, moved deadline, missing command or truncated journal is fatal.
            for (index, column, value) in ((rejected_frame * 32 + 2, 6, "0"), (4, 5, "1"), (rejected_frame == 0 ? 34 : 4, 9, "0"))
                bad = copy(lines); fields = split(bad[index], ','); fields[column] = value
                bad[index] = join(fields, ','); write(journal_path, join(bad, '\n') * "\n")
                @test_throws ErrorException validate_admitted_work(journal_path, trace_path, report, counters, options, shape, raw)
            end
            write(journal_path, join(lines[1:end-1], '\n') * "\n")
            @test_throws ErrorException validate_admitted_work(journal_path, trace_path, report, counters, options, shape, raw)
        end
    end
end

@testset "cold build provenance persists exact binary and harness identity" begin
    mktempdir() do directory
        client = joinpath(directory, "client")
        parameter = joinpath(directory, "parameter")
        write(client, "cold client fixture")
        write(parameter, "cold parameter fixture")
        commands = ["cc client", "cc parameter"]
        record = build_provenance(client, parameter, commands)
        @test record["source_binary_sha256"] == bytes2hex(sha256(read(client)))
        @test record["parameter_binary_sha256"] == bytes2hex(sha256(read(parameter)))
        @test record["native_build_commands"] == commands
        @test length(record["admitted_work_oracle_sha256"]) == 64
        @test length(record["harness_sha256"]) == 64
    end
end
