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
