# Scientific schemas

[`catalog.toml`](catalog.toml) is the authority for public, versioned scientific
ndarray schemas. It records each quantity name, Julia element type, schema
version, and scientific definition once. The generator constructs opaque identifiers as
`pipewireao/<name>-<type>/<version>`; `Float32` and `Float64` declarations have
distinct identifiers. Existing controller-coordinate quantities do not imply a
physical unit.

`FilterGraphAlgorithms` exposes the matching constants and docstrings from the
generated [`schemas.jl`](../julia/FilterGraphAlgorithms/src/schemas.jl).
Some catalog entries also declare scalar channels within an output packet.
FilterGraphPipeWire publishes those channel names and indices in the
`pipewireao.ndarray.channels` property. [Source channel metadata](../julia/FilterGraphPipeWire/src/source_channels.jl)

`FilterGraphAlgorithms.schema_element_type(id)` returns the declared Julia type
for a known ID and `nothing` for an external schema. Scientific Port declarations
use this lookup, and `AlgorithmFormat` rejects known schema/type mismatches.
External/custom versioned schema identifiers remain supported; their owner defines
the matching element type. Transport endpoints still compare full IDs and
structural formats exactly.

Each schema defines the scientific quantity, physical unit, coordinate and axis
meanings, logical ordering, validity rules, and compatibility policy. It does
not redefine the generic ndarray element type, shape, layout, or rate fields
owned by the graph host. Identifiers are opaque at runtime: PipeWire and graph
endpoints compare the complete identifier exactly and do not parse scientific
meaning from it.

## Mirror-command units

`pdm-command-f32` limits a physical-actuator command in the units selected
by `demanded_schema`. Its requested input, stroke bounds, per-tick slew,
initial current and requested-minus-demanded feedback use those same units.

| Wavefront or actuator units | Requested input | Demanded output | Constraint feedback |
| --- | --- | --- | --- |
| µm OPD (default) | `REQUESTED_PDM_COMMAND_V1` | `DEMANDED_PDM_COMMAND_V1` | `PDM_CONSTRAINT_FEEDBACK_V1` |
| m OPD | `REQUESTED_PDM_COMMAND_OPD_M_V1` | `ACTUATOR_COMMAND_OPD_M_V1` | `PDM_CONSTRAINT_FEEDBACK_OPD_M_V1` |
| Native actuator units | `REQUESTED_NATIVE_PDM_COMMAND_V1` | `NATIVE_PDM_COMMAND_V1` | `NATIVE_PDM_CONSTRAINT_FEEDBACK_V1` |

For example, the engineering-offset node produces a request in µm of wavefront
OPD. To feed a limiter in metres, connect an explicit conversion between the
two nodes. An in-memory graph can use this configuration for
`dense-vector-reconstructor-f32` (`I` comes from `LinearAlgebra`):

```julia
config = (
    input_count=n, output_count=n,
    input_schema=REQUESTED_PDM_COMMAND_V1,
    output_schema=REQUESTED_PDM_COMMAND_OPD_M_V1,
    initial_reconstructor=1f-6 * I,
    coefficient_storage="structured-fp32",
    reconstructor_schema="example/actuator-opd-um-to-m/1",
)
```

Connect the offset's `requested-with-offset` to the conversion's
`ordered-input`, then its `output` to the limiter's `requested`. A request
of 0.5 µm now enters the limiter as 5 × 10⁻⁷ m. If downstream anti-windup
expects µm, convert the limiter's feedback back with a factor of 10⁶.
For native units, supply the actuator calibration for the command and its
corresponding response to a feedback difference.

Existing default graphs keep their µm command and feedback identifiers.
Graphs that selected a metre or native demanded output using the old generic
input and feedback identifiers must update those links. A producer already
calibrated in the selected units can declare the matching schema directly.

## Shack–Hartmann summary packet

`pipewireao/shack-hartmann-summary-f32/1` is a CPU diagnostic packet of eight
Float32 values. Its inputs are aligned `slopes[n, 2]`, `flux[n]`, and
`validity[n]` from the same complete measurement frame. Output sample metadata
follows `slopes`.

Preparation requires 1 ≤ n ≤ 2²⁴ so both count fields are exact Float32 integers.

| Zero-based index | Quantity | Unit |
| --- | --- | --- |
| 0 | Total subaperture count | Count |
| 1 | Valid subaperture count | Count |
| 2 | Mean valid flux | Input flux unit |
| 3 | X slope RMS | Input slope unit |
| 4 | Y slope RMS | Input slope unit |
| 5 | hypot(X RMS, Y RMS) | Input slope unit |
| 6 | Mean X slope | Input slope unit |
| 7 | Mean Y slope | Input slope unit |

RMS means √mean(slope²), without subtracting the mean. Invalid rows are ignored
and accumulation uses Float64. With no valid rows or any nonfinite flux or
slope in a validity-true row, indices 2–7 are `NaN`; indices 0–1 retain finite
counts. This is successful diagnostic completion. Slope statistics preserve
detector-coordinate units, including detector pixels for pixel-coordinate
measurements. Mean slopes are not calibrated physical tip, tilt, or focus.
The producer does not infer a scientific calibration or alter measurement
outputs.
