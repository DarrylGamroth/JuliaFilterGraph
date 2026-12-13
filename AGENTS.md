# Contributor guidance

## Floating-point arithmetic and kernel fusion

- Use explicit fused multiply-add for floating-point dot products and updates
  that require one rounding. Use Rust `mul_add` (or `Float::mul_add` in
  generic code), CUDA Oxide `fma_rn_f32` for FP32, Julia `fma` and cuTile's
  explicit FMA with nearest-even rounding and gradual underflow. Julia
  `muladd` permits contraction and does not guarantee it.
- Preserve precision, operand order, the reduction tree and documented
  intermediate rounding or rejection points. Keep separately rounded
  operations where required. Do not enable implicit contraction or fast
  math globally. Treat BLAS and other library reductions as distinct
  numerical implementations and validate their results.
- Preserve rounding boundaries through fusion. For the two-axis
  `TIP_TILT_TO_ACTUATORS_V1` projection with FP32 storage, widen both
  operands before multiplication, sum in FP64 and round the projection
  to FP32 before actuator subtraction. Test both sides of the overflow
  midpoint, including the sum of independently finite branches.
- Check the rounding decision against exact arithmetic or an independently
  validated high-precision reference. Round at each specified graph port.
  Report disagreements with the existing backend separately from mathematical
  error. Agreement between two backends alone cannot establish correctness.
- Fuse compatible producer and consumer operations only when all observed
  outputs, input checks, failure precedence, state commits and supervision
  are preserved. Check structural assumptions on every calibration change.
  Prepare and warm GPU specializations before entering the control loop.
- Test cancellation, finite overflow, nonfinite data, threshold boundaries,
  rejection without partial publication and the next valid frame. Compare
  identical inputs against a reference before timing warmed graph replays.
  Use end-to-end latency and deadline evidence for deployment decisions.

## Numerical types in Julia

Keep CPU plans, workspaces and arithmetic parametric in a shared
`T <: AbstractFloat` where the equations allow it. Test with `BigFloat`
at a specified precision. Keep concrete storage and bit-level shortcuts
specific to the formats they support. A typed graph port still defines its
wire precision.
