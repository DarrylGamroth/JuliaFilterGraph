# Independent sensor arrivals and the fast driver

Servicing the controller on input arrival raised near-deadline measurement
admission from 24.0% to 95.6%. Keep this callback alongside the existing fast
wake, which handles exposures during complete sensor silence.

A private PipeWire core ran a 2 kHz fast driver and four independently triggered
sensor links. The four simulated sources shared a producer thread. A second
thread serialized sensor receipts, shutter registrations and fast ticks. An
absolute producer timer offered every scheduled acquisition, including during
a stalled owner callback. Each receipt had to match its link, header sequence,
presentation time, physical acquisition identity and FP32 payload. The validity
port encoded true as one FP32 element.

The two arms ran the same four-mode CAL2 controller, recorded residuals and mean
commands as the [fast-driver replay](LIVE.md). Both accepted inputs as soon as
they arrived and serviced the controller on fast ticks, including during sensor
silence. The arrival arm also serviced the controller immediately after accepting
a contributor. The experiment ends at local staging of the modal command. It
measures sensor admission and decision latency. The earlier replay measured the
separate actuator transport.

## Measurement

Each arm ran three trials per phase and expiry policy on a shared Ryzen 7 6800H
with ordinary Linux scheduling. Each trial offered 1,024 exposures at 2 ms
intervals. The last contributor of a near-deadline exposure was due 700 µs
after shutter close, leaving 50 µs before the exclusive deadline. The two
shutter phases were 0 and 275 µs from the first observed fast wake. Each run
used a fresh PipeWire core after a separate workload warmup. Source issue and
delivery jitter varied between runs.

| Measurement updates / offered exposures | Fast ticks | Fast ticks and arrivals |
| --- | ---: | ---: |
| Ordinary inputs due within 200 µs of shutter close | 6,070 / 6,120 | 6,116 / 6,120 |
| Near deadline, 0 µs shutter phase | 0 / 762 | 743 / 762 |
| Near deadline, 275 µs shutter phase | 365 / 762 | 714 / 762 |
| Near deadline, both phases | 365 / 1,524 | 1,457 / 1,524 |
| Near-deadline updates / complete sets received before deadline | 365 / 1,439 | 1,457 / 1,457 |

Across all measured updates, the pooled time from receipt of the last required
input to the Graph's measurement decision had a median of 276 µs and p99 of
510 µs on ticks alone. With arrival service these fell to 2.2 µs and 4.6 µs.
The 67 remaining near-deadline misses in the arrival arm had a late native
receipt. The fast-tick arm missed 1,074 near-deadline sets that had reached
the host in time. These intervals end at the decision timestamp, before the
numerical update finishes.


Across 24 trials the producer offered 82,968 inputs. One encountered an
unavailable output buffer. All 82,967 queued inputs were received, and the
independent recurrence reproduced all 19,314 staged FP32 command vectors
bit-for-bit. All 24 old-generation pending exposures were cancelled. The
forced 100.5 ms pause produced zero stale staged commands. The final recovery
exposure measured in 22 trials. In one arrival trial the inputs arrived after
the deadline. In one tick-only trial all arrived on time and the next service
was late.

The first series exposed a transport effect independent of the estimator.
After closely spaced publications on one source, a queued sample could remain
pending until the next native source cycle. In a 15-sample control this
delayed later receipts by roughly one 2 ms exposure and left the last sample
unreceived. Advancing that source after the receiver returned a buffer, when
queued data remained, delivered all 15 and reduced the subsequent issue-to-receipt
times to 15–28 µs. The final series counted 142 such advances across all four
links. An advance never generated another camera sample.

## Repeat the comparison

Use the environment setup in [the fast-driver example](LIVE.md#reproduce).
Each command creates a new trace directory.

```sh
example=examples/multirate-exposure
julia --startup-file=no --threads=3,1 --project="$envdir" "$example/run-ingress.jl" "$envdir/ticks" tick hold_last
julia --startup-file=no --threads=3,1 --project="$envdir" "$example/run-ingress.jl" "$envdir/arrivals" arrival hold_last
```

These commands use the two-mode synthetic inputs. Append
`BANK.tsv SAMPLES.tsv 1024 PHASE_NS` for a calibrated run. Pass
`predict_only` in place of `hold_last` to test expiry prediction.
In `events.tsv`, `received_ns` marks a native buffer receipt and
`accepted_ns` is the time passed to the host admission check. The `status`
column gives the check's result. In `exposures.tsv`, `stage_ns` records a
command offered to the local publisher after the age and magnitude checks.
Zero denotes an absent event.

The separate evidence archive `independent-sensor-arrivals-20261201.tar.gz`
contains the inputs, raw traces, independent numerical verifier, and native
transport controls. Its SHA-256 is
`420ce79db26770fc09c71e521ff4870ba50990001a04b6fe4109d6a347682c87`.
