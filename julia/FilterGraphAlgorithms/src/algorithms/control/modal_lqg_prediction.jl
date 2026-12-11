"""
    ModalLqgPrediction(plan::ModalLqgPlan; model_period_ns, max_horizon_ns)

Prepare an experimental command projection for a frozen two-state modal LQG calibration.
Each transition must be a scaled rotation `[a -b; b a]` in the estimator's
state coordinates, with radius in `(0, 1]` and a principal angle strictly
between `-π` and `π`. The gain `L` must act on the unforecast posterior.
`model_period_ns` is the positive interval represented by the transition.
`max_horizon_ns` is the largest calibrated time from the posterior reference
to expected application. Both are integer nanoseconds. Treat the calibration
and the prepared prediction as read-only.
"""
struct ModalLqgPrediction{T<:Union{Float32,Float64}}
    plan::ModalLqgPlan{T}
    log_radius::Vector{Float64}
    angle::Vector{Float64}
    model_period_ns::UInt64
    max_horizon_ns::UInt64

    function ModalLqgPrediction(plan::ModalLqgPlan{T};
        model_period_ns::Integer, max_horizon_ns::Integer,
    ) where {T}
        0 < model_period_ns <= typemax(UInt64) ||
            throw(ArgumentError("the model period must be positive and fit UInt64"))
        0 <= max_horizon_ns <= typemax(UInt64) ||
            throw(ArgumentError("the maximum horizon must fit UInt64"))
        coefficients = plan.coefficients
        modes = size(coefficients, 1)
        log_radius, angle = Vector{Float64}(undef, modes), Vector{Float64}(undef, modes)
        for mode in axes(coefficients, 1)
            a, b = Float64(coefficients[mode, 1]), Float64(coefficients[mode, 3])
            a == coefficients[mode, 4] && -b == coefficients[mode, 2] ||
                throw(ArgumentError("transition for mode $mode must be a scaled rotation"))
            radius = hypot(a, b)
            phase = atan(b, a)
            0 < radius <= 1 && !(a < 0 && iszero(b)) ||
                throw(ArgumentError("transition for mode $mode must have radius in (0, 1] and an unambiguous rotation angle"))
            log_radius[mode] = log(radius)
            angle[mode] = phase
        end
        return new{T}(plan, log_radius, angle, UInt64(model_period_ns), UInt64(max_horizon_ns))
    end
end

@inline _project_modal_state(x1, x2, prediction, mode, ::Nothing) = (x1, x2)

@inline function _project_modal_state(x1::T, x2::T, prediction, mode, periods::Float64) where {T}
    sine, cosine = sincos(periods * prediction.angle[mode])
    decay = exp(periods * prediction.log_radius[mode])
    diagonal, off_diagonal = T(decay * cosine), T(decay * sine)
    return diagonal * x1 - off_diagonal * x2, off_diagonal * x1 + diagonal * x2
end

function _predict_modal_lqg_command!(command, prediction, posterior, periods)
    coefficients = prediction.plan.coefficients
    component1, component2 = first(axes(posterior, 2)), last(axes(posterior, 2))
    first_mode = firstindex(command)
    finite = true
    # The command owns independent mode storage. Each lane reads one posterior
    # row and its calibration and writes one command.
    @simd for i in axes(coefficients, 1)
        mode = first_mode + (i - 1)
        x1, x2 = posterior[mode, component1], posterior[mode, component2]
        p1, p2 = _project_modal_state(x1, x2, prediction, i, periods)
        value = coefficients[i, 9] * p1 + coefficients[i, 10] * p2
        command[mode] = value
        finite &= isfinite(p1) & isfinite(p2) & isfinite(value)
    end
    return finite ? :projected : :nonfinite
end

"""
    predict_modal_lqg_command!(command, prediction::ModalLqgPrediction, posterior,
                               posterior_ns, now_ns, application_ns)

Fill caller-owned command storage with `L * A^(horizon / model_period_ns) * posterior`,
using the damped rotation prepared from the frozen calibration. A zero horizon
uses `L * posterior` directly. Supply the committed posterior from
[`modal_lqg_state`](@ref) or its snapshot. Its rows must share the command's
mode axis and contain two state components in the calibration's coordinate
system and order. Use CPU arrays that support scalar indexing and independent
command elements. The command must be disjoint from the posterior and
prediction storage.

Use integer nanoseconds on a single monotonic clock. `posterior_ns` is the
reference established by the observation calibration. For a midpoint model,
use `close_ns - exposure_duration_ns ÷ 2` with the calibrated rounding. For a
close-referenced model, use `close_ns`. A fixed-period predict-only update
already advances the posterior to the current sample's reference. Pass the
current handoff time as `now_ns` and the expected actuator application time
as `application_ns`. The projection leaves the posterior and estimator
reacquisition state untouched.

Return `:projected` on success. A negative or unrepresentable timestamp or a
posterior reference later than `now_ns` returns `:invalid_time`. Application
before `now_ns` returns `:stale`. A horizon exceeding the configured limit
returns `:out_of_range`. These timing rejections leave `command` untouched.
Treat `command` as scratch until success. A `:nonfinite` result means the
command contains an invalid projection and must be discarded.
"""
function predict_modal_lqg_command!(
    command::AbstractVector{T}, prediction::ModalLqgPrediction{T}, posterior::AbstractMatrix{T},
    posterior_ns::Integer, now_ns::Integer, application_ns::Integer,
) where {T}
    0 <= posterior_ns <= now_ns <= typemax(UInt64) && 0 <= application_ns <= typemax(UInt64) ||
        return :invalid_time
    application_ns >= now_ns || return :stale
    horizon = UInt64(application_ns) - UInt64(posterior_ns)
    horizon <= prediction.max_horizon_ns || return :out_of_range

    axes(command, 1) == axes(posterior, 1) && size(posterior, 2) == 2 &&
        length(command) == size(prediction.plan.coefficients, 1) ||
        throw(DimensionMismatch("modal LQG projection requires the calibrated mode count and matching mode axes"))
    if Base.mightalias(command, posterior) || Base.mightalias(command, prediction.plan.coefficients) ||
        Base.mightalias(command, prediction.log_radius) || Base.mightalias(command, prediction.angle)
        throw(ArgumentError("modal LQG projection output aliases posterior or calibration storage"))
    end
    periods = iszero(horizon) ? nothing : Float64(horizon) / Float64(prediction.model_period_ns)
    return _predict_modal_lqg_command!(command, prediction, posterior, periods)
end
