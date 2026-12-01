# Fast correction with a slower sensor

The fast loop supplies the **realized applied command** on each 400 µs interval.
The slow sensor starts a new exposure every millisecond and its shutter is open
from 100 to 900 µs within each period. Both clocks use the same known origin.
For exposure 0 the command samples on fast ticks 0, 1 and 2 therefore have
weights 3/8, 4/8 and 1/8. The end of fast tick 2 also contributes to exposure 1.

Use `applied.conf` on the fast clock. The conditional mean publishes once when
the shutter interval is fully covered, with the planned shutter-window ordinal
as its publication sequence. Supply the applied command at the start of each
interval, after limiting or clipping and after accounting for actuator delay.
This model assumes the physical command stays constant over the interval.

Use `controller.conf` on the slow clock. Its single-mode coefficients illustrate
sample timing. For camera data, prepare the synchronized inputs with
`match=:acquisition`. Supply the same camera `SampleAcquisitionIdentity` on the
residual and its validity flag. Their publication sequences may differ. Keep
each shutter record's identity keyed by its planned window on the shared
schedule. Take `mean_metadata` from `output_metadata(exposure).mean` after a
new publication, then attach the matching shutter record.

```julia
tagged = exposure_mean_metadata(mean_metadata, shutter.window, shutter.identity)
if tagged !== nothing
    FilterGraphs.process!(commands, synchronized, :applied, mean, tagged)
end
```

Submit the mean when its exact shutter record is available. The join accepts
either arrival order and publishes one correction per matched set. Retain that
correction between slow updates. A newer camera generation resets the slow
controller before its next matched step. For sources that share the same
sequence numbering by construction, `match=:sequence` also accepts the original
mean metadata. The [Julia integration test](../../julia/FilterGraphs/test/multirate_exposure.jl)
exercises both graph files and reuses physical acquisition sequence zero after
a camera generation change.

Ten fast ticks produce four slow updates. A fast tick between exposures makes
no call to the slow controller. If a scheduled measurement is known missing
and its shutter record is available, the slow owner can supply a false validity
flag and issue the controller's predict-only step at that slow sample. An
incomplete history of applied commands prevents a measurement update. The
deployment must explicitly handle a missed slow step or reset the observer
before resuming. Each calibrated controller tick represents exactly one of its
own sampling intervals.

Clock synchronization, exposure identification, readout delays and maximum
arrival skew belong to the deployment. The Julia join defaults to one pending
exposure. Set `buffer_depth` above one with `match=:acquisition` when one Port
can deliver several exposures before another Port catches up. Size the depth
from delivered arrival skew and the storage required for every input. Each Port
must deliver acquisitions in physical sequence order. The join expires a
window when one of its missing Ports advances past it and evicts the oldest
window when it needs space for a new one.
Independently clocked hardware must establish an epoch and measured alignment
to associate a shutter record with a planned window. Keep planned window
ordinals increasing across camera restarts and record the camera's new
generation for each subsequent acquisition. If the shared schedule itself
restarts and reuses ordinals, drain in-flight records and means, clear the host's
window associations, and reset the mean and join before processing the new
schedule.

## Shutter deadlines

Use `prepare_scheduled_inputs` when a host owns the shutter schedule and needs
to make a decision even if no data arrives. Register each logical exposure
with its physical identity on every required Port. The residual can come from
one camera and the applied mean from another publisher with its own identity.
The match uses the registered physical identity, independent of Header sequence
numbers. The command carries the logical exposure identity.

```julia
using FilterGraphAlgorithms, FilterGraphs
using FilterGraphs: prepare_scheduled_inputs, schedule!, accept!, next_poll_ns
using FilterGraphPipeWire: service_scheduled_inputs!

controller = prepare_graph("controller.conf"; algorithms=algorithms())
owner = prepare_scheduled_inputs(controller; buffer_depth=4)
commands = (command=zeros(Float32, 1),)
expected = (residual=residual_identity, applied=mean_identity, valid=validity_identity)
registration = schedule!(owner, logical, expected, close_ns, deadline_ns, clock_ns())

# From the host's serialized arrival handler for this logical exposure.
accept!(owner, :applied, logical, mean, mean_metadata, clock_ns())

# The host calls this after input arrivals and from its existing driver callback.
# publish! consumes or copies available outputs before returning true.
function on_host_wake!(commands, owner, clock_ns, can_apply, publish!)
    service_scheduled_inputs!(commands, owner, clock_ns, publish!; can_apply)
    return next_poll_ns(owner)
end
```

`next_poll_ns` gives the oldest pending exposure's shutter close if it is
complete, or its deadline if it is incomplete. The host supplies `clock_ns`
in the same monotonic time domain as shutter close and deadline. In a simulation,
use model time. On a live PipeWire system, service due exposures from the
existing driver cycle if it continues through input silence and meets the
control budget. If it cannot, the host can arm one wake for the returned time
and update it when arrivals change that time. Pass the actual time to `poll!`
even when the host wakes late.

A `:full` registration leaves the pending exposures intact. Retry the same
registration before its deadline if a slot opens. A complete exposure can step
the controller from shutter close up to the exclusive deadline. At or after
the deadline, the default `:hold_last` result retains the last command and leaves
the controller state unchanged, even if all data had arrived. `poll!` decides one
scheduled exposure at a time. A coalesced wake drains due decisions and considers
just the latest one for publication. `can_apply(decision, now_ns)` checks the
actuator's remaining application budget at send time. The input deadline bounds
measurement assimilation, while the actuator's latest application time determines
whether a measured or predicted command can still be applied. Use a fresh age check at the receiver too. The transport can delay or lose a
queued command. Keep the last applied command in receiver-owned storage.

The [live PipeWire example and measurements](LIVE.md) exercise the host adapter
through a 2 kHz driver, including when every slow input is silent.

Exposure decisions follow logical order even when shutter schedules overlap.
For example, if exposure 10 lacks an input until its deadline at 8 ms, a complete
exposure 11 with a deadline at 7 ms waits behind it and expires in turn. Give
independent controller groups with different cadences separate owners.

Select `deadline_policy=:predict_only` if the model requires one prediction per
scheduled sample and the graph's sole output is the command from its single
terminal `ModalLqgF32` controller. A calibrated measurement front end can combine
any number of sensors for complete sets. At a deadline the owner steps just the
controller with `measurement-valid=false`. A timely complete set whose validity
is false also reports `:predict_only`, with `decision_ns` before `deadline_ns`.
The next valid sample uses the controller's reacquisition behavior. A delayed
poll can encounter several expired exposures. Process scheduled predictions for
model state where needed and apply commands according to current actuator timing.

The four-sensor regression uses unit weights for its synthetic calibration and
checks both deadline policies, including a restart of one individual sensor.
[Scheduled input tests](../../julia/FilterGraphs/test/scheduled_inputs.jl)
