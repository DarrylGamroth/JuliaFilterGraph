"""
    service_scheduled_inputs!(outputs, owner, clock_ns, publish!;
                              can_apply, on_decision=Returns(nothing))

Call from an existing PipeWire driver callback to service a
`FilterGraphs.PreparedScheduledInputs` owner, including during input silence.
Serialize this call with `FilterGraphs.schedule!`, `FilterGraphs.accept!`, and
reset on the same owner. Use one monotonic clock returning integer nanoseconds
for `clock_ns()`, registrations, arrivals, and application deadlines.

Poll all due exposures in logical schedule order using the caller's reusable
`outputs` buffers. Call `on_decision(decision)` for each retired exposure.
Only the final decision can be forwarded. A final hold, rejection, or result
with every output unavailable leaves the actuator's last command in place.
Keep that command in separate storage because `outputs` can be overwritten
while draining.

For an available final decision, check `can_apply(decision, handoff_ns)` with
a fresh clock reading. The caller supplies the application timing policy for
both measured and predicted commands. Then call
`publish!(outputs, metadata, decision, handoff_ns)`. Use `decision.availability`
to consume only available ports. The callback must consume the buffers or copy
them into its own storage synchronously and return `true` if it accepts the
handoff or `false` if it declines. The transport remains responsible for
checking application timing at any later queue or delivery boundary.

Returns `:idle` when no exposure is due, `:unavailable` when the final decision
has no output, `:inhibited` when either callback declines the handoff, or
`:published` when the publisher accepts it. Callbacks execute inline and must
leave the scheduled owner untouched. Exceptions propagate to the host, and
retired exposures stay consumed.
"""
@inline function service_scheduled_inputs!(outputs::NamedTuple,
        owner::FilterGraphs.PreparedScheduledInputs, clock_ns::Clock, publish!::Publish;
        can_apply::Guard, on_decision::Observe=Returns(nothing)) where {Clock,Publish,Guard,Observe}
    latest = nothing
    now_ns = clock_ns()
    while true
        decision = FilterGraphs.poll!(outputs, owner, now_ns)
        decision === nothing && break
        latest = decision
        on_decision(decision)
        now_ns = clock_ns()
    end

    latest === nothing && return :idle
    any(values(latest.availability)) || return :unavailable
    metadata = FilterGraphs.output_metadata(owner)
    handoff_ns = clock_ns()::Integer
    now_ns <= handoff_ns <= typemax(UInt64) ||
        throw(ArgumentError("invalid scheduled input handoff time"))
    can_apply(latest, handoff_ns) || return :inhibited
    return publish!(outputs, metadata, latest, handoff_ns) ? :published : :inhibited
end
