# Standalone numerical plans

Use a typed declaration and configuration to add an Algorithm to a Graph or
run its checked interface directly in Julia. Call
`prepare_algorithm(Declaration, configuration)` to get a `PreparedAlgorithm`,
then pass it to `FilterGraphAlgorithms.process!` between the declaration's
output and input arrays. The checked call validates port formats and uses the
declaration's sample metadata contract. Its normal returns are `nothing` for
success, an `AlgorithmProcessResult` for explicit completion or deferred
output, and a declared failure enum value for rejection. It commits Workspace
state on success or explicit completion and discards Workspace candidates on a
returned rejection. On deferral, the operation owns any partial state and the
checked call skips the commit and discard hooks.

A standalone method takes a concrete Plan, compatible buffers and, where
required, a Workspace. Use it when you need the numerical operation outside
the declaration, for example with a separate owner of Workspace state or when
preparing calibration artifacts. Signatures and results vary by operation.
See the linked definitions for buffer element types, sizes, aliasing, and any
output validity fields.

## Stateful example

This standalone leaky integrator stages the candidate
`gain × input + pole × committed_state`. The caller can inspect the output
after a successful call and decide whether to adopt the candidate.

```julia
using FilterGraphAlgorithms: LeakyIntegratorPlan, LeakyIntegratorWorkspace,
    LeakyIntegratorNonFiniteInput, leaky_integrator_state, process!, commit!, discard!

plan = LeakyIntegratorPlan(0.25f0, 0.5f0)
workspace = LeakyIntegratorWorkspace(Float32[2])
output = zeros(Float32, 1)
input = Float32[4]

result = process!(output, workspace, plan, input)
if result === output
    @assert output == Float32[2]
    commit!(workspace)
else
    discard!(workspace)
    error("Leaky integrator rejected the sample: $result")
end

# Preview a successful candidate without advancing the integrator.
input[1] = 8
@assert process!(output, workspace, plan, input) === output
@assert output == Float32[3]
discard!(workspace)
@assert leaky_integrator_state(workspace) == Float32[2]

# Reject a non-finite sample and keep the last committed state.
input[1] = NaN32
@assert process!(output, workspace, plan, input) === LeakyIntegratorNonFiniteInput
discard!(workspace)
@assert leaky_integrator_state(workspace) == Float32[2]
```

For staged state, call `commit!(workspace)` after accepting a successful
candidate, or `discard!(workspace)` after rejection or abandonment. Serialize
execution and the lifecycle calls on each Workspace. Candidates and caller
output buffers have separate lifetimes. In general, discard clears candidate
state while caller buffers may still contain the attempted result. Check the
return before reading output. To preserve the last accepted output, copy it on
success into a separate buffer. Use `reset!` to restore initial state where
supported.

## Standalone `process!` methods

These are the public Plan types with a standalone `process!` method.
“Staged state” indicates that the caller owns commit and discard. “Scratch”
indicates that there is no mathematical state to commit or discard. Direct
methods can also throw for invalid arguments such as incompatible extents or
prohibited aliasing. A successful call can report domain-specific validity or
window completion through an output buffer.

| Plan | Success return | Numerical rejection | Workspace |
| --- | --- | --- | --- |
| [`BiquadCascadePlan`](../src/algorithms/control/biquad_cascade.jl), [`FrameDelayPlan`](../src/algorithms/control/frame_delay.jl), [`LeakyIntegratorPlan`](../src/algorithms/control/leaky_integrator.jl), [`ModalLqgPlan`](../src/algorithms/control/modal_lqg.jl) | Output array | Respective failure enum | Staged state |
| [`ClosedLoopCorrectionPlan`](../src/algorithms/control/closed_loop_correction.jl), [`CorrectorAllocationPlan`](../src/algorithms/control/corrector_allocation.jl), [`PdmCommandPlan`](../src/algorithms/deformable_mirror/pdm_command.jl) | `nothing` | Respective failure enum | Staged state |
| [`DocrimeCovariancePlan`](../src/algorithms/docrime/covariance.jl) | `nothing` | `DocrimeCovarianceFailure` | Staged state |
| [`DocrimeExcitationPlan`](../src/algorithms/docrime/excitation.jl) | `nothing` | Host method can return `DocrimeExcitationNonFiniteCalculation` | Staged state |
| [`DocrimeBinaryExcitationPlan`](../src/algorithms/docrime/excitation.jl) | `nothing` | No failure return | Staged state |
| [`DocrimeClosedLoopInteractionMatrixPlan` and `DocrimeOpenLoopInteractionMatrixPlan`](../src/algorithms/docrime/interaction_matrix.jl) | `DocrimeInteractionMatrixArtifacts` destination, with conditioning diagnostics | `DocrimeInteractionMatrixFailure` | Scratch |
| [`HadamardPushPullPlan`, `ModalPushPullPlan`, and `ZonalPushPullPlan`](../src/algorithms/calibration/calibration_probe.jl) | `nothing` | No failure return | Staged state |
| [`HadamardInteractionMatrixPlan` and `ZonalInteractionMatrixPlan`](../src/algorithms/calibration/structured_interaction_matrix.jl) | `nothing` | `StructuredInteractionMatrixFailure` | Scratch |
| [`InteractionMatrixStabilityPlan`](../src/algorithms/calibration/interaction_matrix_stability.jl) | `InteractionMatrixStabilityDiagnostics` destination, with stability status | Throws `ArgumentError` on non-finite input or calculation | Scratch |
| [`MatchedCalibrationDifferencingPlan`](../src/algorithms/calibration/matched_calibration_differencing.jl) | `nothing` | `MatchedCalibrationDifferencingFailure` | Staged state |
| [`OpticalGainDitherPlan`](../src/algorithms/optical_gain/dither.jl) | `nothing` | No failure return | Staged state |
| [`OpticalGainEstimatorPlan`](../src/algorithms/optical_gain/estimator.jl), [`OpticalGainUpdatePlan`](../src/algorithms/optical_gain/update.jl) | `nothing` | Respective failure enum | Staged state |
| [`BiOEdgeImagePlan`](../src/algorithms/wavefront_sensor/bi_o_edge_image.jl), [`PyramidImagePlan`](../src/algorithms/wavefront_sensor/pyramid_image.jl), [`ZernikePupilSignalPlan`](../src/algorithms/wavefront_sensor/zernike_pupil_signal.jl) | `nothing` | Respective failure enum | Scratch |
| [`CurvaturePairedChannelPlan` and `CurvaturePairedImagePlan`](../src/algorithms/wavefront_sensor/curvature_paired_signal.jl) | `nothing` | `CurvaturePairedSignalFailure` | Scratch |
| [`PyramidPixelPlan`](../src/algorithms/wavefront_sensor/pyramid_pixel.jl) | `PyramidPixelOutput` destination | Throws `PyramidPixelNumericalError` | Staged state |
| [`ChoppedImageDifferencePlan`](../src/algorithms/scc/chopped_image_difference.jl) | `nothing`, with priming or complete pair status in the output | No failure return for the direct trigger-based call | Staged state |
| [`SccPixelResidualPlan`](../src/algorithms/scc/pixel_residual.jl) | `nothing` | `SccPixelResidualFailure` | None |
| [`SccPushPullResponsePlan`](../src/algorithms/scc/push_pull_response.jl), [`SccSpatialCarrierDemodulationPlan`](../src/algorithms/scc/spatial_carrier_demodulation.jl), [`SccWeightedRegularizedReconstructionPlan`](../src/algorithms/scc/weighted_regularized_reconstruction.jl) | `nothing` | Respective failure enum | Scratch |
| [`VectorLinearCombinationPlan`](../src/algorithms/vector/vector_linear_combination.jl) | `nothing` | `VectorLinearCombinationFailure` | Scratch |
| [`SccReconstructorPreparationPlan`](../src/algorithms/scc/reconstructor_preparation.jl), [`ThinPlateVdmCompletionPlan`](../src/algorithms/deformable_mirror/thin_plate_vdm_completion.jl) | Caller-owned calibration artifacts | Throws on invalid calibration or solve failure | Empty |

The last row covers callable calibration preparation operations. Their
factorizations and solvers run during calibration, outside the time-bounded
per-sample path.

CUDA and AMDGPU extend the standalone `PyramidPixelPlan`,
`DocrimeExcitationPlan`, and `DocrimeBinaryExcitationPlan` methods for supported
device arrays. Use `prepare_pyramid_pixel_plan(device, plan)` or
`prepare_docrime_excitation_plan(device, plan)` to prepare their device storage.
For device execution through a declaration, use
`prepare_algorithm(Declaration, configuration, device)` or the declaration's
capture interface.

`FrameDelayF32` also supports checked CUDA and AMDGPU execution with resident
vectors. Use the prepared declaration when publishing a delayed exposure
identity. The standalone `FrameDelayPlan` method accepts numerical buffers
and returns no sample metadata.

## Incremental dense reconstruction

[`DenseReconstructorPlan`](../src/algorithms/wavefront_sensor/dense_reconstruction.jl)
supports a standalone call via
[`process_incremental_dense_reconstruction!`](../src/algorithms/wavefront_sensor/incremental_dense_reconstruction.jl)
with `IncrementalDenseReconstructionWorkspace`. Supply the reconstruction
buffer, Workspace, Plan, measurements, zero-based column indices, count
buffer, and `SampleMetadata`. A deferred result means there is no output sample
yet. Let the method manage any partial accumulation, which it can clear after
a corrupt sample or interrupted sequence. Commit on completion and discard on
`IncrementalDenseReconstructionFailure` or abandonment. An optional executor
has additional synchronization requirements documented by the method.

For complete dense vector reconstruction, use the checked
`DenseVectorReconstructorF32` declaration.

## Plans used in declaration preparation

The following public concrete plans have no standalone numerical processing
method. Construct them as documented for calibration preparation, inspection,
or use in a containing Plan. Use the corresponding prepared declaration to
execute the operation.

- Controller projections and commands include
  `ControllerToVdmPlan`, `CorrectorStagePlan`, `InterActuatorStrokeLimitPlan`,
  `PdmCommandPowerLimitPlan`, `PdmEngineeringOffsetPlan`, `PdmFeedbackToVdmPlan`,
  `PdmStrokeOptimizationPlan`, `PdmSystemFlatPlan`, `PhysicalOffsetReferencePlan`,
  `PseudoOpenLoopReconstructionPlan`, `VdmFeedbackToControllerPlan`,
  `VdmShapeOffsetPlan`, and `VdmToPdmPlan`.
- Detector and image plans include `DetectorFrameAssemblerPlan`,
  `DetectorReadoutCalibrationPlan`, `DetectorReadoutPlan`, `PixelCalibrationPlan`,
  `PixelSelectionPlan`, and `RegionExtractionPlan`.
- Wavefront-sensor plans include `CenterOfGravityPlan`, `PyramidPixelImagePlan`,
  `PyramidPixelRowPlan`, `PyramidReadoutMeasurementBlockPlan`,
  `PyramidReadoutReconstructionPlan`, `PyramidRowReconstructionPlan`,
  `ShackHartmannImagePlan`, `ShackHartmannMeasurementBlockPlan`,
  `ShackHartmannReadoutMeasurementBlockPlan`, `ShackHartmannReadoutReconstructionPlan`,
  `ShackHartmannRowReconstructionPlan`, `ShackHartmannWeightedCentroidPlan`,
  `ShackHartmannWeightedMeasurementBlockPlan`, and `WeightedCenterOfGravityPlan`.
- `OpticalGainCorrectionPlan` exposes `optical_gains(plan)` and
  `optical_gain_reciprocal_corrections(plan)` for inspection.

For example, `ControllerToVdmPlan` validates and stores the projection. To
apply it, prepare `ControllerToVdmF32` and supply the matrix through its
`controller-to-vdm` parameter. `OpticalGainCorrectionPlan` validates the
physical gain ratios and prepares their reciprocals. To apply the correction,
prepare `OpticalGainCorrectionF32` with the physical gains in its configuration.

### Physical-DM null-mode projection

For `pdm-stroke-optimization-f32`, let c be the requested command, b the
preferred command, H the actuator-to-mode map and J the independently
calibrated return map. Compute x = c − b in Float32 actuator units.
For each row of H compute one coefficient using this fixed order on CPU
and CUDA.

1. Start 32 Float64 sums at zero. Lane k visits columns k, k + 32, …
   in increasing order, numbering columns from zero. Widen both Float32
   operands before each Float64 fused multiply-add.
2. Add the upper half of the active sums to the lower half using offsets
   16, 8, 4, 2 and 1. Round lane zero once to Float32.
3. Map the coefficients through J in the same mode order and subtract
   the correction from c using the existing Float32 return path.

Reject nonfinite requests as input errors. Reject nonfinite centered
commands, rounded coefficients or optimized commands as output errors.
A rejected frame MUST leave the prior output intact. A finite cancellation
in the wide sum can succeed even when an intermediate Float32 product
would overflow. The fixed order covers the forward projection only.
The return map retains its backend arithmetic and downstream stroke and
power limits remain independent.

### Deterministic Float64 reductions for physical-DM command power

For `pdm-command-power-limit-f32`, let x be the requested Float32 actuator
vector and P the finite nonnegative power limit in squared command units.
Power is the sum of squares of the **stored** values. Reject a nonfinite
request before writing outputs. If the exact power is at most P, preserve
all input bits, including signed zeros. Otherwise apply one nonnegative
Float64 gain to every actuator. Multiply in Float64, round the product
to Float64, then narrow to Float32. Both steps use nearest-even rounding
with gradual underflow. Use zero gain for a zero bound.

Rust and Julia MAY use deterministic parallel Float64 reductions for both
the initial power estimate and the rounded command checks. Widen each
stored Float32 value exactly before squaring. Use a fixed partition and
combination order for the prepared implementation, independent of worker
scheduling. Changing the reduction tree can change the estimated gain
and individual actuator bits across implementations. Replaying identical
inputs on the same target and build MUST reproduce the same output bits.
This permission does not change other algorithms' ordered sums.

Start with the smaller of 1 and √(P / estimated power). Check the rounded
vector before publication. If needed, successively multiply the gain by
1 − 2⁻²⁴ and then 1 − 2⁻²³, checking the rounded result after each step.
If still infeasible, search downwards for a feasible gain using the
monotonicity of rounded magnitudes. A backend may skip work only when it
can establish the same decision for its reduction.

The stored power MUST never exceed P. For n terms, the Float64 sums may
classify power outside the error interval P × (1 ± 2nε), where ε = 2⁻⁵²
and 2nε < 0.5. Decide ambiguous comparisons exactly, including equality
and subnormal contributions. No tolerance applies to feasibility, failure
status or preservation of an already feasible command. Validate each tree
against independent arithmetic at rounding boundaries. A one-ULP difference
in a fixture is not a general bound.

### Zernike pupil signal

The `normalization_policy` value
`mean-valid-flux` selects a deterministic mean for calibrated
Float32 pixels on CPU and GPU. Enumerate selected pixels by column, then
row, starting with index 0. Lane k sums selected samples k, k + 256, …
in Float64 starting from zero. Empty lanes stay zero. Add the upper half
into the lower half at strides 128, 64, 32, 16, 8, 4, 2 and 1. Divide
lane 0 by the selected count in Float64 and round once to Float32.

Clamp the rounded mean from below at Float32 epsilon. The alternative
`incidence-flux` policy uses the calibrated divisor directly. A divisor
at or below epsilon gives a zero signal. Otherwise divide each selected
pixel by the divisor and subtract its reference. Keep the original pixel
order. Check the frame signature and every detector pixel, including those
outside support, before accepting either output. A rejected frame must
leave both published outputs unchanged.

Earlier CPU and Rust CUDA implementations accumulated sequentially in
Float32. Julia GPU used a Float32 tree. Widening can recover small terms
lost to cancellation, avoid intermediate overflow and change decisions
near epsilon. Recheck existing reference calibrations with representative
frames, including low flux, before deployment. The Float64 tree is
deterministic but extreme cancellation can still lose information.

### Image-backed pyramid normalization

`PyramidPupilImageF32Configuration` uses the backend's ordinary full-pupil
reduction by default. On CPU and CUDA, `ordered_sum=true` uses a sequential
Float32 sum in pupil, row, and column order. The mutually exclusive
`parallel_sum=true` mode uses the same fixed tree on both backends. For `N`
logical samples, lane `l` sums indices `l, l + 256, …` in Float64, starting
from zero. The tree adds the upper half into the lower half at strides
`128, 64, …, 1`. Each overlapping pupil contributes its samples independently,
and the reconstruction mask leaves the mean unchanged. The tree divides by
`Float64(N)` before rounding the mean to Float32. Non-finite or sufficiently
large inputs trigger an ordered Float32 check for the first non-finite input
or prefix overflow.

An optional `minimum_mean_pupil_intensity` sets a finite, nonnegative Float32
floor for any reduction mode. A finite mean at or below the floor returns
`PyramidPixelImageInsufficientFlux` before forming the next normalization
gain. Published outputs and the previous accepted gain are retained through
the rejection. The default `nothing` disables this rejection.

## Correcting a mirror increment

Feed the raw, unscaled correction y to `neighbour-regularization-f32`
along with u, the realized command active during the sensor exposure.
Both use the same actuator order and units. Form t = u + y, compute
dᵢ = tᵢ − Σⱼ wᵢⱼ tⱼ and return yᵢ − (dᵢ − clamp(dᵢ, −bᵢ, bᵢ)).
Use one positive gather width per site. Concatenate zero-based indices
in actuator order. Exclude self and pack the normalized, nonnegative row
weights followed by all nonnegative bounds b as a single calibration.
A deviation exactly on either bound passes unchanged. All rows use
the unchanged target, so updates never feed subsequent rows.

Pass this guarded vector v and the same exposure's ordered sensor vector
x to `differential-piston-f32`. Pack column-major E (modes × measurements),
L (modes × actuators) and U (actuators × modes) together. E x is a
differential measurement in the units of L v. Ensure L U ≈ I in calibration.
The result v + U(E x − L v) replaces only the measured components when
that condition holds. Apply gain, integration and physical limits downstream.
Both nodes propagate metadata from `increment`. The caller must align
the second input. Neither stage needs a previous sample.

The reference accumulates each row in order with fused multiply-add.
CUDA uses 32 groups of 256 lanes per mode, with a fixed tree for each
projection before subtraction. The lift accumulates in mode order starting
from v. Both stages reject nonfinite inputs and nonfinite results.
Discard all candidate ports on frame failure. Changing either calibration
requires preparing a matching device capture. Fitting and selection of
the feature map, trusted neighbours, thresholds and physical basis
belong to AdaptiveOpticsCalibration and the instrument.
