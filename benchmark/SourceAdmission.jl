module SourceAdmission

using SHA
export validate_admitted_work

const JOURNAL_HEADER = ["arrival", "sequence", "offset", "phase", "nominal_deadline_ns",
    "source_rejected", "state", "publication_ns", "command_receipt_ns"]

function phase_name(frame, options)
    frame == 0 && return "priming"
    frame <= options.warmup_frames && return "warmup"
    options.overload_frames == 0 && return "measured"
    frame < 1 + options.warmup_frames + options.overload_frames && return "overload"
    return "recovery"
end

function deadline_offset(frame, block, options, shape)
    period = div(1_000_000_000, options.frame_rate)
    overload_period = options.overload_frame_rate === nothing ? period :
        div(1_000_000_000, options.overload_frame_rate)
    overloaded = clamp(frame - (1 + options.warmup_frames), 0, options.overload_frames)
    options.readout_us === nothing && return (frame * shape.blocks_per_frame + block) *
        div(1_000_000_000, options.frame_rate * shape.blocks_per_frame)
    return (frame - overloaded) * period + overloaded * overload_period +
        div(block * options.readout_us * 1000, shape.blocks_per_frame)
end

function read_journal(path)
    lines = readlines(path)
    !isempty(lines) && split(first(lines), ',') == JOURNAL_HEADER || error("source journal header mismatch")
    return map(lines[2:end]) do line
        fields = split(line, ',')
        length(fields) == length(JOURNAL_HEADER) || error("source journal row extent mismatch")
        numbers = parse.(Int64, fields[[1, 2, 3, 5, 6, 7, 8, 9]])
        (; arrival=numbers[1], sequence=numbers[2], offset=numbers[3], phase=String(fields[4]),
            nominal=numbers[4], rejected=numbers[5], state=numbers[6],
            publication=numbers[7], command=numbers[8])
    end
end

function validate_admitted_work(journal_path, trace_path, island_text, counters, options, shape, raw)
    journal = read_journal(journal_path)
    total_frames = 1 + options.warmup_frames + options.sample_frames
    total_rows = total_frames * shape.blocks_per_frame
    length(journal) == total_rows || error("source journal capacity/extent mismatch")
    first_nominal = first(journal).nominal
    first_nominal > 0 || error("source journal has no original nominal epoch")
    published = eltype(journal)[]
    admitted_frames = eltype(journal)[]
    phases = Dict{String,Dict{String,Int}}()
    rejected = 0
    for frame in 0:(total_frames - 1)
        range = (frame * shape.blocks_per_frame + 1):((frame + 1) * shape.blocks_per_frame)
        first_row = journal[first(range)]
        phase = phase_name(frame, options)
        summary = get!(phases, phase) do
            Dict("offered_frames" => 0, "admitted_frames" => 0, "rejected_frames" => 0,
                "last_rejected_sequence" => 0)
        end
        summary["offered_frames"] += 1
        first_row.rejected in (0, 1) || error("source rejection tag is not Boolean")
        for (block, index) in enumerate(range)
            row = journal[index]
            (row.arrival, row.sequence, row.offset, row.phase) ==
                (index - 1, frame + 1, (block - 1) * shape.row_block_rows, phase) ||
                error("source journal original identity/phase mismatch at row $index")
            row.nominal == first_nominal + deadline_offset(frame, block - 1, options, shape) ||
                error("source nominal deadline moved at row $index")
            row.rejected == first_row.rejected && row.command == first_row.command ||
                error("source partially rejected a frame or changed its command identity")
            if row.rejected == 1
                row.state == 4 && row.publication == 0 && row.command == 0 ||
                    error("rejected frame was partially published or commanded")
            else
                row.state == 3 && row.publication >= row.nominal && row.command > 0 ||
                    error("unrejected frame lacks a published row or matched command")
                push!(published, row)
            end
        end
        if first_row.rejected == 1
            rejected += 1
            summary["rejected_frames"] += 1
            summary["last_rejected_sequence"] = frame + 1
        else
            terminal = journal[last(range)]
            terminal.command >= maximum(journal[i].publication for i in range) ||
                error("command preceded complete frame publication")
            push!(admitted_frames, first_row)
            summary["admitted_frames"] += 1
        end
    end
    priming = phases["priming"]
    warmup = phases["warmup"]
    measured_rejections = rejected - priming["rejected_frames"] - warmup["rejected_frames"]
    expected = Dict("scheduled_blocks" => total_rows, "source_admitted_blocks" => length(published),
        "accepted_blocks" => length(published), "produced_blocks" => length(published),
        "completed_graph_triggers" => length(published), "julia_process_callbacks" => length(published),
        "source_rejected_frames" => rejected, "missed_arrivals" => rejected * shape.blocks_per_frame,
        "missed_or_overwritten_arrivals" => rejected * shape.blocks_per_frame,
        "coalesced_or_unserved_arrivals" => 0, "source_pending_rows" => 0, "source_reserved_rows" => 0,
        "trigger_failures" => 0, "zero_command_frames" => 0, "command_frames" => length(admitted_frames),
        "priming_command_frames" => priming["admitted_frames"], "warmup_command_frames" => warmup["admitted_frames"],
        "priming_incomplete_frames" => priming["rejected_frames"], "warmup_incomplete_frames" => warmup["rejected_frames"],
        "incomplete_frames" => measured_rejections, "priming_complete_frames_without_command" => 0,
        "warmup_complete_frames_without_command" => 0, "complete_frames_without_command" => 0,
        "source_pending_row_limit" => 2 * shape.blocks_per_frame,
        "measured_command_frames" => options.sample_frames - measured_rejections)
    for (name, value) in expected
        get(counters, name, nothing) == value || error("admitted-work counter $name mismatch")
    end
    for name in ("max_source_pending_rows", "max_source_reserved_rows")
        value = get(counters, name, nothing)
        value isa Integer && 0 <= value <= 2 * shape.blocks_per_frame ||
            error("source pending extent exceeded its bound")
    end
    records = collect(eachmatch(r"(?m)^JULIA_CALLBACK_TRACE records=(\d+) omitted=(\d+) path=(.+)$", island_text))
    length(records) == 1 || error("admitted-work requires one fresh callback trace")
    record = only(records)
    parse(Int, record[1]) == length(published) && parse(Int, record[2]) == 0 &&
        abspath(record[3]) == abspath(trace_path) || error("callback trace report extent/path mismatch")
    trace = readlines(trace_path)
    length(trace) == length(published) + 1 || error("callback trace extent mismatch")
    header = split(first(trace), ',')
    length(header) >= 5 && header[1:5] == ["callback", "sequence", "offset", "start_ns", "end_ns"] ||
        error("callback trace header mismatch")
    for (i, line) in enumerate(trace[2:end])
        fields = split(line, ',')
        length(fields) == length(header) || error("callback trace row extent mismatch")
        callback, sequence, offset, start, stop = parse.(UInt64, fields[1:5])
        source = published[i]
        (callback, sequence, offset) == (i, source.sequence, source.offset) ||
            error("published-to-callback Header identity/order mismatch at row $i")
        source.publication <= start <= stop || error("callback publication/time order mismatch")
    end
    measured = filter(row -> row.sequence > 1 + options.warmup_frames, admitted_frames)
    length(raw) == length(measured) || error("measured command CSV extent mismatch")
    for (row, source) in zip(raw, measured)
        terminal = journal[source.sequence * shape.blocks_per_frame]
        expected_row = Dict("frame" => source.sequence - 1 - options.warmup_frames,
            "sequence" => source.sequence, "nominal_first_block_deadline_ns" => source.nominal,
            "actual_first_publication_ns" => source.publication, "terminal_publication_ns" => terminal.publication,
            "command_receipt_ns" => source.command, "first_publication_to_command_ns" => source.command - source.publication,
            "terminal_publication_to_command_ns" => source.command - terminal.publication,
            "deadline_to_command_ns" => source.command - source.nominal)
        row == expected_row || error("measured command identity/timing mismatch")
    end
    return Dict{String,Any}("enabled" => true, "verified" => true, "offered_success" => rejected == 0,
        "offered_frames" => total_frames, "admitted_frames" => length(admitted_frames),
        "explicit_whole_frame_rejections" => rejected, "published_callback_rows" => length(published),
        "phase_summary" => phases, "source_journal_sha256" => bytes2hex(sha256(read(journal_path))),
        "callback_trace_sha256" => bytes2hex(sha256(read(trace_path))), "omitted" => 0)
end

end
