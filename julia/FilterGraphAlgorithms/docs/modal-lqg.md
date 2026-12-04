# Modal LQG controller

`modal-lqg-f32` advances independent two-state modal estimators and publishes
a signed command for each mode. Prepare the coefficients offline and supply
them in increasing mode order. The caller supplies the already associated
residual and applied command for each exposure. Mode order, coordinate units,
sample timing, and the association between measurement and applied command
must agree with the calibration that produced the bank.

For each mode, the transition is

```text
prior      = A * previous_posterior
innovation = (residual - g * applied_command) - H * prior
posterior  = prior + K * innovation
command    = L * posterior
```

Here `A` is 2 × 2, `H` and `L` are rows, and `K` is a column. The
coefficients contain the sign of `L`. A false validity flag performs
`posterior = prior` and still publishes a command. Supply correctly shaped
placeholder arrays on that tick. Prediction ignores both placeholder contents.

The first valid tick after a committed predict-only tick uses a zero prior
and assimilates the current measurement. Later consecutive valid ticks use
the ordinary recurrence. Repeated loss can make products of the
prediction-only and continuous-measurement transitions unstable even when
each transition is stable on its own. Starting with a zero prior breaks the
carryover on reacquisition. The effect of the command transient and the
dynamics between valid samples depend on the application.

Each successful invocation advances one model sample. A rejected invocation
preserves the previous posterior, output, and pending reacquisition decision.

| Graph Port | Role | Format | Schema |
| --- | --- | --- | --- |
| `residual` | Input | Float32, shape `(mode_count,)` | `pipewireao/controller-residual-error-f32/1` |
| `applied-command` | Input | Float32, shape `(mode_count,)` | `pipewireao/applied-modal-command-f32/1` |
| `measurement-valid` | Input | Bool, shape `(1,)` | `pipewireao/modal-measurement-valid-bool/1` |
| `command` | Output | Float32, shape `(mode_count,)` | `pipewireao/controller-command-f32/1` |
| `coefficients` | Parameter | Float32, shape `(mode_count, 11)` | `pipewireao/modal-lqg-coefficients-f32/1` |

The command inherits the residual's metadata. Schedule the input quantum so
its three frame ports refer to the same controller tick. A valid measurement
with nonfinite residual or applied command rejects the entire frame. A
nonfinite posterior or command also rejects the frame. In a Graph, a
successful Algorithm adopts its posterior locally. Graph publication remains
subject to successful downstream processing.

The coefficient columns are `a11, a12, a21, a22, h1, h2, k1, k2, l1, l2, g`.
Every entry must be finite. The `mode_count` configuration is required.
The optional `initial_coefficients` configuration is a flat Julia column-major
vector, with all modes of `a11` first, then all modes of `a12`, and so on.
Omitting it prepares a zero bank. A sparse parameter update supplies the
complete logical matrix and clears the posterior and reacquisition decision
upon adoption. Invalid updates preserve the active bank and estimator history.
The normal PipeWire owner adopts an
accepted update at the next callback boundary. If the PipeWire boundary uses
`RowMajorLayout()`, supply each mode's eleven values consecutively on the
wire, while the construction vector is still column-major.

```text
filter.graph = {
    nodes = [
        { type = ndarray name = lqg label = modal-lqg-f32
          config = { mode_count = 2 } }
    ]
    inputs = [
        "lqg:residual" "lqg:applied-command" "lqg:measurement-valid"
        "lqg:coefficients"
    ]
    outputs = [ "lqg:command" ]
}
```

Direct Julia CPU execution can use Float32 or Float64 with compatible
one-based vectors. Pass the bank to `ModalLqgPlan` and create an independent
`ModalLqgWorkspace` for each controller. `process!` stages the update and
fills caller command storage, then `commit!` adopts the posterior or
`discard!` abandons it. `modal_lqg_state` borrows the committed posterior
with shape `(mode_count, 2)`. Use `copy` when retaining a snapshot.
`reset!` clears the posterior and the reacquisition decision. The prepared
Float32 declaration adopts the posterior automatically on each successful call.

CUDA and AMDGPU support fixed-address captured execution and checked device
execution. Bind all three frame inputs on the selected device, including the
validity flag. Captured execution retains parameters and state on device.
To replace a bank in a captured PipeWire node, prepare a fresh captured owner
with the new coefficients and use the normal Graph replacement path. Checked
device execution synchronizes a scalar disposition for each call. [Device
execution](../README.md#process-device-resident-buffers) · [PipeWire integration](../../FilterGraphPipeWire/README.md)

## Experimental application-time projection

For a controller whose calibrated transition is a damped rotation in the
estimator's two state coordinates, construct a
`FilterGraphAlgorithms.ModalLqgPrediction(plan; model_period_ns, max_horizon_ns)`.
For each mode, `a` and `b` from `A = [a -b; b a]` give the decay per sample
`ρ = hypot(a, b)` and the signed rotation per sample `θ = atan(b, a)` in
radians. Given `h = (application_ns - posterior_ns) / model_period_ns`, the
projection scales the posterior by `ρ^h`, rotates it by `hθ`, and uses the
existing signed gain `L`. The principal angle assumes the sampled oscillator
is below the model's Nyquist frequency. A generic AR(2) companion matrix
requires a coordinate transformation before use with this helper. Keep
the posterior coordinates, its mode axis, and the signed gains aligned with
the calibration.

Use gains calibrated for the unforecast posterior. If a gain already embeds
a nominal prediction, remove that lead before using these timestamps. A
design that retains a forecast in its gain should project only the intended
incremental lead. When the posterior, handoff, and expected application share
one timestamp, the zero-horizon command uses the controller's ordinary
command arithmetic.

For midpoint-referenced calibration, use the exposure midpoint as the
posterior's timestamp. For close-referenced calibration, use the shutter
close. Account for the exposure average when qualifying either convention.
A fixed-period predict-only step already advances the posterior to the
current sample reference. Pass the committed posterior, the current handoff
time, and an expected application timestamp in the same monotonic clock to
`FilterGraphAlgorithms.predict_modal_lqg_command!`. The helper writes to a
separate command buffer and leaves the estimator state and reacquisition
decision unchanged. Use the result only when it returns `:projected`. A
caller should retain its last command when a projection is declined. Its
transport still owns the final check at application time.

Choose the maximum horizon from the physical delay range used to qualify
the calibration. The helper evaluates the rotation angle in Float64. With
an extremely large number of periods, rounding the angle can lose phase
even when the integer timestamps fit. Test the phase and command error
over the intended horizon range.

Rebuild the experimental prediction when replacing its calibrated bank or
sample interval. The existing Graph declaration keeps its ordinary command
and deadline behavior.
