# Fast correction with a slower sensor

The fast loop supplies the **realized applied command** on each 400 µs interval.
The slow sensor starts a new exposure every millisecond and its shutter is open
from 100 to 900 µs within each period. Both clocks use the same known origin.
For exposure 0 the command samples on fast ticks 0, 1 and 2 therefore have
weights 3/8, 4/8 and 1/8. The end of fast tick 2 also contributes to exposure 1.

Use `applied.conf` on the fast clock. The conditional mean publishes once when
the shutter interval is fully covered, with the slow exposure number as its
sequence. Supply the applied command at the start of each interval, after
limiting or clipping and after accounting for actuator delay. This model assumes
the physical command stays constant over the interval.

Use `controller.conf` on the slow clock. Its single-mode coefficients illustrate
sample timing. In Julia, pass its prepared graph to
`prepare_synchronized_inputs(graph; match=:sequence)`. Send the slow residual
and its validity flag with the sensor's exposure number. Send the completed
mean with its own output metadata. The join accepts either arrival order and
publishes one correction per matched set. Retain that correction between slow
updates. The integration test exercises the two graph files together.

Ten fast ticks produce four slow updates. A fast tick between exposures makes
no call to the slow controller. If a scheduled measurement is known missing,
the slow owner can supply a false validity flag and issue the controller's
predict-only step at that slow sample. An incomplete history of applied
commands prevents a measurement update. The deployment must explicitly handle
a missed slow step or reset the observer before resuming. Each calibrated
controller tick represents exactly one of its own sampling intervals.

Clock synchronization, exposure identification, readout delays and maximum
arrival skew belong to the deployment. The Julia join has one bounded pending
set, so it can discard an unresolved older set when a newer exposure arrives.
Independently clocked hardware must establish an epoch and measured alignment
before using the sequence-based association.
