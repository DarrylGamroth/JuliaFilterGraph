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
