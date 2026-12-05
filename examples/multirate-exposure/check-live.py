#!/usr/bin/env python3
"""Replay run-live.jl traces and report per-run counts and latency in nanoseconds."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict, namedtuple
from pathlib import Path


FAST_NS = 500_000
EXPOSURE_NS = 2_000_000
READOUT_NS = 750_000
MAX_AGE_NS = 100_000_000
MIN_DRAIN_NS = 5_000_000
DEPTH = 4
PORT_BITS = {"left": 1, "right": 2, "applied": 4, "valid": 8}
ALL_PORTS = sum(PORT_BITS.values())
MEASUREMENTS = {"normal", "reverse", "duplicate", "sensor_restart"}
FORCED = {"late", "missing_residual", "silent", "coalesced", "blackout"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_trace(directory, name, columns, labels=(), optional=()):
    required_fields = columns.split()
    all_fields = [*required_fields, *optional]
    row_type = namedtuple(name, all_fields, defaults=(None,) * len(optional))
    with (directory / f"{name}.tsv").open() as source:
        rows = csv.reader(source, delimiter="\t")
        fields = next(rows, None)
        require(fields in (required_fields, all_fields), f"{name}.tsv has unexpected columns")
        result = []
        for line, values in enumerate(rows, 2):
            require(len(values) == len(fields), f"{name}.tsv:{line}: wrong field count")
            row = row_type(*(value if key in labels else int(value)
                             for key, value in zip(fields, values)))
            require(all(key in labels or value >= 0 for key, value in zip(fields, row)),
                    f"{name}.tsv:{line}: negative counter or timestamp")
            result.append(row)
    return result


def group_by_cycle(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row.cycle].append(row)
    return grouped


def indexed_events(rows, label, count):
    ids = [row.ordinal for row in rows]
    require(ids == sorted(set(ids)), f"{label}: duplicate or out-of-order ordinal")
    require(all(1 <= ordinal <= count for ordinal in ids), f"{label}: unknown ordinal")
    return {row.ordinal: row for row in rows}


def statistics(values):
    """Report nearest-rank percentiles with p99.9 at 1,000 observations or more."""
    ordered = sorted(values)
    count = len(ordered)
    result = {"n": count}
    if count:
        result.update(p50=ordered[(count + 1) // 2 - 1],
                      p99=ordered[(99 * count + 99) // 100 - 1], max=ordered[-1])
        if count >= 1000:
            result["p99.9"] = ordered[(999 * count + 999) // 1000 - 1]
    return result


def planned_arrivals(exposures):
    count = len(exposures)
    sensor_restart = count // 3
    events = []
    for e in exposures:
        if e.scenario in {"silent", "blackout"}:
            continue
        applied_ns, right_ns = (200_000, 100_000) if e.scenario == "reverse" else (100_000, 200_000)
        left = (2, e.generation, e.sequence)
        right = (4, 1, e.ordinal) if e.ordinal < sensor_restart else (4, 2, e.ordinal - sensor_restart)
        events.append((e.close_ns + applied_ns, e.ordinal, "applied", 3, 1, e.ordinal))
        events.append((e.close_ns + 50_000, e.ordinal, "left", *left))
        if e.scenario == "missing_residual":
            continue
        right_ns = {"late": 1_000_000, "near_deadline": 700_000,
                    "restart_pending": EXPOSURE_NS + 200_000}.get(e.scenario, right_ns)
        if e.scenario == "sensor_restart":
            events.append((e.close_ns + 50_000, e.ordinal, "old_right", 4, 1, e.ordinal - 1))
        events.extend(((e.close_ns + right_ns, e.ordinal, "right", *right),
                       (e.close_ns + right_ns, e.ordinal, "valid", *left)))
        if e.scenario == "duplicate":
            events.append((e.close_ns + right_ns, e.ordinal, "right", *right))
    return sorted(events, key=lambda event: event[0])


def check_plan(exposures, wakes, arrivals):
    count = len(exposures)
    require(count >= 32 and wakes, "incomplete exposure or wake schedule")
    restart = count // 2 + 1
    special = {1: "normal", count // 4: "coalesced", count // 4 + 1: "coalesced",
               count // 3: "sensor_restart", restart - 1: "restart_pending", restart: "normal",
               count - 1: "blackout", count: "normal"}
    pattern = ("normal", "reverse", "late", "missing_residual", "silent", "duplicate",
               "near_deadline", "normal")
    first_close = exposures[0].close_ns
    phase_ns = first_close - 4 * EXPOSURE_NS - wakes[0].wake_ns
    require(0 <= phase_ns < FAST_NS, "shutter epoch is outside the declared phase range")
    for ordinal, e in enumerate(exposures, 1):
        expected_identity = (1, ordinal) if ordinal < restart else (2, ordinal - restart + 1)
        require((e.ordinal, e.generation, e.sequence) == (ordinal, *expected_identity),
                f"exposure {ordinal}: invalid logical identity or restart")
        scenario = special.get(ordinal, pattern[(ordinal - 1) % len(pattern)])
        close_ns = first_close + (ordinal - 1) * EXPOSURE_NS
        if ordinal == count:
            close_ns += MAX_AGE_NS + 8 * FAST_NS
        deadline_ns = close_ns + READOUT_NS + EXPOSURE_NS * (scenario == "restart_pending")
        require((e.scenario, e.close_ns, e.deadline_ns) == (scenario, close_ns, deadline_ns),
                f"exposure {ordinal}: unexpected scenario, shutter close or deadline")
    require([(a.planned_ns, a.ordinal, a.port, a.domain, a.generation, a.sequence) for a in arrivals]
            == planned_arrivals(exposures), "arrival plan or contributor identity differs from fixture")
    coalesced = exposures[count // 4 - 1:count // 4 + 1]
    blackout = exposures[-2]
    return {
        "coalesced": (coalesced[0].close_ns, coalesced[1].close_ns + 1_000_000),
        "blackout": (blackout.close_ns, blackout.close_ns + MAX_AGE_NS + FAST_NS),
    }, phase_ns


def interval_at(timestamp, intervals):
    return next((name for name, (start, end) in intervals.items() if start <= timestamp < end), "steady")


def replay(exposures, wakes, bookings, arrivals, intervals, policy):
    by_booking = group_by_cycle(bookings)
    by_arrival = group_by_cycle(arrivals)
    by_decision = group_by_cycle(e for e in exposures if e.cycle)
    scheduled = {e.ordinal: e for e in exposures}
    result = dict.fromkeys(scheduled, "unbooked")
    pending = {}
    cancelled = set()
    last_booked = None
    next_booking = 1
    next_arrival = 0

    for wake in wakes:
        cycle = wake.cycle
        offers = iter(by_booking.pop(cycle, []))
        observed = by_arrival.pop(cycle, [])
        decisions = by_decision.pop(cycle, [])
        if interval_at(wake.wake_ns, intervals) != "steady":
            require(next(offers, None) is None and not observed and not decisions
                    and wake.poll_start_ns == wake.final_poll_ns == wake.poll_end_ns == 0,
                    f"callback {cycle}: work during designed service pause")
            continue

        time_ns = wake.wake_ns
        while next_booking in scheduled:
            e = scheduled[next_booking]
            if (e.close_ns > wake.wake_ns + 2 * EXPOSURE_NS
                    or (e.generation == 2 and e.sequence == 1 and wake.wake_ns < e.close_ns - FAST_NS)):
                break
            offer = next(offers, None)
            require(offer is not None and offer.ordinal == e.ordinal and offer.attempted_ns >= time_ns,
                    f"callback {cycle}: missing, reordered or mis-timed booking for exposure {e.ordinal}")
            time_ns = offer.attempted_ns
            new_generation = last_booked is not None and last_booked.generation != e.generation
            if time_ns >= e.deadline_ns:
                status = "expired"
            elif len(pending) == DEPTH and not new_generation:
                status = "full"
            else:
                status = "scheduled"
                if new_generation:
                    cancelled.update(pending)
                    pending.clear()
                pending[e.ordinal] = 0
                last_booked = e
            require(offer.status == status, f"exposure {e.ordinal}: booking {offer.status}, expected {status}")
            if status == "full":
                break
            result[e.ordinal] = status
            next_booking += 1
        require(next(offers, None) is None, f"callback {cycle}: unexpected booking")

        first_arrival = next_arrival
        while next_arrival < len(arrivals) and arrivals[next_arrival].planned_ns <= wake.wake_ns:
            next_arrival += 1
        require(observed == arrivals[first_arrival:next_arrival], f"callback {cycle}: incorrect arrival delivery cycle")
        for arrival in observed:
            e = scheduled[arrival.ordinal]
            require(arrival.observed_ns >= time_ns, f"exposure {e.ordinal}: reordered actual arrival times")
            time_ns = arrival.observed_ns
            port = PORT_BITS["right" if arrival.port == "old_right" else arrival.port]
            if last_booked is None or e.ordinal > last_booked.ordinal:
                status = "unplanned"
            elif e.ordinal not in pending or time_ns >= e.deadline_ns:
                status = "late"
            elif arrival.port == "old_right":
                status = "wrong_identity"
            elif pending[e.ordinal] & port:
                status = "duplicate"
            else:
                status = "accepted"
                pending[e.ordinal] |= port
            require(arrival.status == status,
                    f"exposure {e.ordinal} {arrival.port}: arrival {arrival.status}, expected {status}")

        def due(now_ns):
            head = next(iter(pending), None)
            if head is not None:
                e = scheduled[head]
                if now_ns >= e.deadline_ns or (now_ns >= e.close_ns and pending[head] == ALL_PORTS):
                    return head
            return None

        require(time_ns <= wake.poll_start_ns <= wake.final_poll_ns <= wake.poll_end_ns,
                f"callback {cycle}: polling is missing or precedes bookings and arrivals")
        time_ns = wake.poll_start_ns
        for e in decisions:
            require(time_ns <= e.decision_ns <= wake.final_poll_ns and due(e.decision_ns) == e.ordinal,
                    f"exposure {e.ordinal}: decision outside its eligibility interval or schedule order")
            time_ns = e.decision_ns
            outcome = policy if time_ns >= e.deadline_ns else "measurement"
            missing = ALL_PORTS ^ pending.pop(e.ordinal)
            require((e.outcome, e.missing) == (outcome, missing),
                    f"exposure {e.ordinal}: expected {outcome} with contributor mask {missing}")
        require(due(wake.final_poll_ns) is None, f"callback {cycle}: omitted due decision")

    require(not (by_booking or by_arrival or by_decision), "event outside measured callback range")
    require(next_arrival == len(arrivals), "arrival plan did not finish")
    require(not pending, f"end of run with active registrations {list(pending)}")
    for e in exposures:
        require(e.booking == result[e.ordinal], f"exposure {e.ordinal}: incorrect final registration status")
        if not e.cycle:
            require(e.outcome == "pending" and (e.decision_ns, e.missing) == (0, 0)
                    and (e.booking != "scheduled" or e.ordinal in cancelled),
                    f"exposure {e.ordinal}: missing retirement or logical cancellation")
    return cancelled


def check_handoffs(exposures, wakes, handoffs, receipts, suppressions, cancelled, *, allow_unreceived):
    require(all(previous.checked_ns <= current.receipt_ns for previous, current in zip(receipts, receipts[1:])),
            "PipeWire receiver records overlap or move backward in time")
    handoffs = indexed_events(handoffs, "handoffs", len(exposures))
    receipts = indexed_events(receipts, "receipts", len(exposures))
    suppressions = indexed_events(suppressions, "suppressions", len(exposures))
    missing = sorted(handoffs.keys() - receipts.keys())
    unexpected = sorted(receipts.keys() - handoffs.keys())
    require(not unexpected and (allow_unreceived or not missing),
            f"PipeWire transport: {len(missing)} handoffs without receipt {missing[:10]}, "
            f"{len(unexpected)} receipts without handoff {unexpected[:10]}")
    require(not handoffs.keys() & suppressions.keys(), "ordinal both handed off and suppressed")
    last_by_cycle = {e.cycle: e.ordinal for e in exposures if e.cycle}
    dispositions = {}
    for e in exposures:
        cutoff = e.close_ns + MAX_AGE_NS + 1
        handoff = handoffs.get(e.ordinal)
        receipt = receipts.get(e.ordinal)
        suppression = suppressions.get(e.ordinal)
        candidate = e.cycle and last_by_cycle[e.cycle] == e.ordinal and e.outcome in {"measurement", "predict_only"}
        if candidate:
            wake = wakes[e.cycle - 1]
            require(wake.final_poll_ns <= e.guard_ns <= wake.poll_end_ns,
                    f"exposure {e.ordinal}: guard outside the callback service interval")
            if e.guard_ns >= cutoff:
                require(e.guard == "age", f"exposure {e.ordinal}: stale command passed its age guard")
            else:
                require(e.guard in {"accepted", "range"}, f"exposure {e.ordinal}: incorrect command guard")
        else:
            require((e.guard, e.guard_ns) == ("not_checked", 0),
                    f"exposure {e.ordinal}: guard checked for an unavailable or superseded command")

        if e.guard != "accepted":
            require(e.staged_ns == 0 and handoff is None and suppression is None,
                    f"exposure {e.ordinal}: unavailable, inhibited or superseded output was staged or sent")
            disposition = e.outcome
            if candidate:
                disposition = e.guard
            elif e.cycle and last_by_cycle[e.cycle] != e.ordinal:
                disposition = "coalesced"
            elif e.ordinal in cancelled:
                disposition = "cancelled"
            elif not e.cycle:
                disposition = {"expired": "expired_on_registration", "unbooked": "unbooked"}[e.booking]
            dispositions[e.ordinal] = disposition
            continue

        require(e.staged_ns == e.guard_ns and (handoff or suppression),
                f"exposure {e.ordinal}: missing staging, handoff or suppression")
        transport_start = suppression.suppressed_ns if suppression else handoff.handoff_ns
        transport_end = handoff.return_ns if handoff and handoff.return_ns is not None else transport_start
        require(wakes[e.cycle - 1].poll_end_ns <= transport_start <= transport_end
                and (e.cycle == len(wakes) or transport_end <= wakes[e.cycle].wake_ns),
                f"exposure {e.ordinal}: transport event outside its originating callback")
        if suppression:
            require(suppression.suppressed_ns >= e.staged_ns and suppression.reason in {"no_buffer", "expired"},
                    f"exposure {e.ordinal}: invalid transport suppression")
            require(suppression.reason != "expired" or suppression.suppressed_ns >= cutoff,
                    f"exposure {e.ordinal}: transport suppressed a fresh command as expired")
            dispositions[e.ordinal] = f"transport_{suppression.reason}"
            continue

        require(e.staged_ns <= handoff.handoff_ns < cutoff, f"exposure {e.ordinal}: stale or early handoff")
        if receipt is None:
            dispositions[e.ordinal] = "unreceived"
            continue
        require(transport_end <= receipt.receipt_ns <= receipt.checked_ns,
                f"exposure {e.ordinal}: receiver timestamps violate serialized queue and receipt order")
        require(receipt.payload_exact == "true" and receipt.cutoff_ns == cutoff,
                f"exposure {e.ordinal}: payload or cutoff changed in transport")
        if receipt.checked_ns < cutoff:
            require(receipt.outcome == "applied" and receipt.applied_ns == receipt.checked_ns,
                    f"exposure {e.ordinal}: timely receipt failed to apply exactly once")
        else:
            require(receipt.outcome == "expired" and receipt.applied_ns == 0,
                    f"exposure {e.ordinal}: stale receipt was applied")
        dispositions[e.ordinal] = receipt.outcome

    require(dispositions[len(exposures)] == "applied" and exposures[-1].outcome == "measurement",
            "final exposure did not recover with a measured and applied command")
    return handoffs, receipts, suppressions, dispositions


def check_drain(directory, last_wake, exposures, handoffs, receipts, suppressions):
    if not (directory / "drain.tsv").exists():
        return None
    rows = read_trace(directory, "drain", "expected_receipts received_receipts outstanding timed_out deadline_ns",
                      ("timed_out",))
    require(len(rows) == 1, "drain.tsv must record exactly one drain result")
    drain = rows[0]
    missing = len(handoffs.keys() - receipts.keys())
    require((drain.expected_receipts, drain.received_receipts, drain.outstanding)
            == (len(handoffs), len(receipts), missing), "drain counts disagree with handoffs and receipts")
    require(drain.timed_out == ("true" if missing else "false"), "drain timeout disagrees with outstanding receipts")

    last_send_ns = max((h.return_ns if h.return_ns is not None else h.handoff_ns for h in handoffs.values()), default=0)
    last_suppression_ns = max((row.suppressed_ns for row in suppressions.values()), default=0)
    last_callback_ns = max(last_wake.wake_ns, last_wake.poll_end_ns, last_send_ns, last_suppression_ns)
    latest_cutoff_ns = max(exposures[ordinal - 1].close_ns + MAX_AGE_NS + 1 for ordinal in handoffs)
    require(drain.deadline_ns >= max(last_callback_ns + MIN_DRAIN_NS, latest_cutoff_ns),
            "drain deadline is earlier than the minimum wait or the latest command cutoff")
    return {**drain._asdict(), "timed_out": bool(missing)}


def summarize_wakes(wakes, intervals, count):
    expected_callbacks = (4 * EXPOSURE_NS + count * EXPOSURE_NS + MAX_AGE_NS) // FAST_NS + 48
    require(len(wakes) == expected_callbacks, "wrong number of recorded host callbacks")
    require([w.cycle for w in wakes] == list(range(1, len(wakes) + 1)), "invalid host callback indices")
    for previous, current in zip(wakes, wakes[1:]):
        # Native timestamps can round a nominal slot down by one nanosecond.
        expected_ns = wakes[0].scheduled_ns + (current.driver_cycle - wakes[0].driver_cycle) * FAST_NS
        require(current.driver_cycle > previous.driver_cycle and abs(current.scheduled_ns - expected_ns) <= 1,
                f"callback {current.cycle}: native clock moved backward or departed from its 2 kHz grid")
        require(max(previous.wake_ns, previous.poll_end_ns) <= current.wake_ns,
                f"callback {current.cycle}: host callback timestamps overlap or moved backward")
    lateness = defaultdict(list)
    for w in wakes:
        lateness[interval_at(w.scheduled_ns, intervals)].append(w.wake_ns - w.scheduled_ns)
    expected_slots = (wakes[-1].scheduled_ns - wakes[0].scheduled_ns + FAST_NS // 2) // FAST_NS + 1
    expected_positions = wakes[-1].driver_cycle - wakes[0].driver_cycle + 1
    greatest_gap = max(b.scheduled_ns - a.scheduled_ns for a, b in zip(wakes, wakes[1:]))
    return {
        "expected_schedule_slots": expected_slots,
        "observed_callbacks": len(wakes),
        "missed_schedule_slots": expected_slots - len(wakes),
        "missed_driver_cycles": expected_positions - len(wakes),
        "max_gap_between_observed_scheduled_ns": greatest_gap,
        "wakes_late_by_one_period_or_more": sum(w.wake_ns - w.scheduled_ns >= FAST_NS for w in wakes),
        "wakes_with_nonzero_xrun": sum(w.xrun_ns != 0 for w in wakes),
        "max_driver_xrun_ns": max(w.xrun_ns for w in wakes),
        "wake_lateness_ns": {name: statistics(lateness[name]) for name in ("steady", *intervals)},
    }


def summarize_exposures(exposures, bookings, cancelled):
    normal = [e for e in exposures if e.scenario in MEASUREMENTS]
    near_deadline = [e for e in exposures if e.scenario == "near_deadline"]
    forced = [e for e in exposures if e.scenario in FORCED]

    def measurement_counts(group):
        measured = sum(e.outcome == "measurement" for e in group)
        return {"planned": len(group), "measured": measured, "missed": len(group) - measured}

    return {
        "offered": len(exposures),
        "booking_attempts": Counter(offer.status for offer in bookings),
        "registrations": Counter(e.booking for e in exposures),
        "cancelled_ordinals": sorted(cancelled),
        "retired": Counter(e.outcome for e in exposures if e.cycle),
        "normal_measurements": measurement_counts(normal),
        "near_deadline_measurements": measurement_counts(near_deadline),
        "forced_expiries": {
            "offered": len(forced),
            "retired": sum(bool(e.cycle) for e in forced),
            "expired_on_registration": sum(e.booking == "expired" for e in forced),
            "cancelled": sum(e.ordinal in cancelled for e in forced),
            "unbooked": sum(e.booking == "unbooked" for e in forced),
        },
    }


def summarize_arrivals(arrivals, exposures):
    def after_deadline(arrival, field):
        return getattr(arrival, field) >= exposures[arrival.ordinal - 1].deadline_ns

    steady = [a for a in arrivals if exposures[a.ordinal - 1].scenario not in {"blackout", "coalesced"}]
    return {
        "planned": len(arrivals),
        "delivered": sum(a.observed_ns > 0 for a in arrivals),
        "status": Counter(a.status for a in arrivals),
        "planned_at_or_after_deadline": sum(after_deadline(a, "planned_ns") for a in arrivals),
        "observed_at_or_after_deadline": sum(after_deadline(a, "observed_ns") for a in arrivals),
        "steady_planned_to_observed_ns": statistics(a.observed_ns - a.planned_ns for a in steady),
    }


def summarize_outputs(exposures, handoffs, receipts, suppressions, dispositions):
    partitions = {name: [e for e in exposures if e.scenario == name] for name in ("coalesced", "blackout")}
    partitions["steady"] = [e for e in exposures if e.scenario not in partitions]
    latency = {}
    for name, group in partitions.items():
        sent = [e for e in group if e.ordinal in handoffs]
        received = [e for e in sent if e.ordinal in receipts]
        latency[name] = {
            "close_to_handoff": statistics(handoffs[e.ordinal].handoff_ns - e.close_ns for e in sent),
            "decision_to_handoff": statistics(handoffs[e.ordinal].handoff_ns - e.decision_ns for e in sent),
            "close_to_receipt": statistics(receipts[e.ordinal].receipt_ns - e.close_ns for e in received),
            "close_to_application": statistics(receipts[e.ordinal].applied_ns - e.close_ns
                                               for e in received if receipts[e.ordinal].applied_ns),
        }
    latency["silent_expiry_service"] = statistics(e.decision_ns - e.deadline_ns for e in exposures
                                                 if e.scenario == "silent" and e.cycle)

    def case(e):
        return {"ordinal": e.ordinal, "booking": e.booking, "decision": e.outcome,
                "callback": e.cycle, "final_disposition": dispositions[e.ordinal],
                "deadline_to_decision_ns": e.decision_ns - e.deadline_ns if e.cycle else None}

    unreceived = sorted(handoffs.keys() - receipts.keys())
    returned = [(e, handoffs[e.ordinal]) for e in exposures if e.ordinal in handoffs
                and handoffs[e.ordinal].return_ns is not None]
    return {
        "age_budget_ns_inclusive": MAX_AGE_NS,
        "handoffs": len(handoffs),
        "receipts": len(receipts),
        "unreceived_handoffs": len(unreceived),
        "unreceived_ordinals": unreceived,
        "applied": sum(row.outcome == "applied" for row in receipts.values()),
        "receipts_over_age_budget": sum(row.receipt_ns >= row.cutoff_ns for row in receipts.values()),
        "applications_over_age_budget": sum(row.applied_ns >= row.cutoff_ns for row in receipts.values()),
        "queue_returns": {
            "observed": len(returned),
            "over_age_budget": sum(row.return_ns - e.close_ns > MAX_AGE_NS for e, row in returned),
            "prequeue_to_return_ns": statistics(row.return_ns - row.handoff_ns for _, row in returned),
        },
        "suppressions": Counter(row.reason for row in suppressions.values()),
        "final_dispositions": Counter(dispositions.values()),
        "latency_ns": latency,
        "coalesced": [case(e) for e in partitions["coalesced"]],
        "blackout": case(partitions["blackout"][0]),
        "recovery": case(exposures[-1]),
    }


def check(directory, policy, *, allow_unreceived=False, require_first_receipt=False):
    exposures = read_trace(directory, "exposures", "ordinal generation sequence scenario close_ns deadline_ns "
                           "booking outcome cycle decision_ns missing staged_ns guard guard_ns",
                           ("scenario", "booking", "outcome", "guard"))
    bookings = read_trace(directory, "bookings", "ordinal cycle attempted_ns status", ("status",))
    arrivals = read_trace(directory, "arrivals", "ordinal port planned_ns observed_ns status cycle domain generation sequence",
                          ("port", "status"))
    wakes = read_trace(directory, "wakes",
                       "cycle driver_cycle scheduled_ns wake_ns xrun_ns poll_start_ns poll_end_ns final_poll_ns",
                       optional=("sender_done_ns",))
    handoffs = read_trace(directory, "handoffs", "ordinal handoff_ns", optional=("return_ns",))
    receipts = read_trace(directory, "receipts", "ordinal receipt_ns checked_ns applied_ns cutoff_ns outcome payload_exact",
                          ("outcome", "payload_exact"))
    suppressions = read_trace(directory, "suppressed", "ordinal suppressed_ns reason", ("reason",))

    intervals, phase_ns = check_plan(exposures, wakes, arrivals)
    wake_summary = summarize_wakes(wakes, intervals, len(exposures))
    cancelled = replay(exposures, wakes, bookings, arrivals, intervals, policy)
    outputs = check_handoffs(exposures, wakes, handoffs, receipts, suppressions, cancelled,
                             allow_unreceived=allow_unreceived)
    if require_first_receipt:
        first = exposures[0]
        require(first.booking == "scheduled" and first.outcome == "measurement"
                and outputs[3][1] == "applied",
                "the first exposure did not produce a measured command received and applied exactly once")
        wake = wakes[first.cycle - 1]
        require(wake.sender_done_ns is not None
                and outputs[0][1].return_ns is not None
                and outputs[0][1].return_ns <= wake.sender_done_ns < wake.scheduled_ns + FAST_NS,
                "the first command sender exceeded its 500 µs cycle")
    drain = check_drain(directory, wakes[-1], exposures, *outputs[:3])
    return {"directory": str(directory), "policy": policy, "phase_ns": phase_ns,
            "allow_unreceived": allow_unreceived, "driver": wake_summary, "drain": drain,
            "exposures": summarize_exposures(exposures, bookings, cancelled),
            "arrivals": summarize_arrivals(arrivals, exposures), "commands": summarize_outputs(exposures, *outputs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", metavar=("POLICY", "DIRECTORY"), nargs=2, action="append", required=True,
                        help="expiry policy (hold_last or predict_only) and trace directory. Repeat for multiple runs.")
    parser.add_argument("--allow-unreceived", action="store_true",
                        help="count a handoff without a matching receipt as an unobserved delivery")
    parser.add_argument("--require-first-receipt", action="store_true",
                        help="require the first exposure's measured command and an on-time sender")
    args = parser.parse_args()
    summaries = []
    for policy, directory in args.run:
        if policy not in {"hold_last", "predict_only"}:
            parser.error(f"invalid expiry policy {policy!r}")
        try:
            summaries.append(check(Path(directory), policy, allow_unreceived=args.allow_unreceived,
                                   require_first_receipt=args.require_first_receipt))
        except (OSError, ValueError) as exc:
            parser.exit(1, f"{directory}: {exc}\n")
    json.dump(summaries, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
