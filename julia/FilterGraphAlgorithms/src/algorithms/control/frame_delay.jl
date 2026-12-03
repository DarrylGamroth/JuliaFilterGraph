"""
    FrameDelayPlan(delay_frames)

Prepare a fixed delay measured in samples successfully adopted by this
Algorithm. A delay of zero copies the current input. A positive delay publishes
the input from `delay_frames` successful local adoptions earlier. A later
Algorithm rejecting the same Graph sample does not roll back this history.
"""
struct FrameDelayPlan <: AbstractAlgorithmPlan
    delay_frames::Int
    source_exposure::Bool

    function FrameDelayPlan(delay_frames::Integer, source_exposure::Bool=false)
        delay_frames >= 0 || throw(ArgumentError("delay_frames must be nonnegative"))
        return new(Int(delay_frames), source_exposure)
    end
end

"""
    FrameDelayWorkspace(initial_state, plan)

Own the fixed history, staged input, and ring position for one frame delay.
Processing does not change committed history. [`commit!`](@ref) advances the
history by one frame; [`discard!`](@ref) leaves it unchanged.
"""
mutable struct FrameDelayWorkspace{
    T<:AbstractFloat,
    V<:AbstractVector{T},
    M<:AbstractMatrix{T},
    H<:Union{Nothing,Vector{AdmittedSampleMetadata}},
    B,
}
    initial_state::V
    history::M
    candidate_input::V
    head::Int
    metadata_history::H
    candidate_metadata::AdmittedSampleMetadata
    backend::B
end

function FrameDelayWorkspace(
    initial_state::AbstractVector{T},
    plan::FrameDelayPlan,
) where {T<:AbstractFloat}
    Base.require_one_based_indexing(initial_state)
    isempty(initial_state) && throw(ArgumentError("state length must be positive"))
    all(isfinite, initial_state) ||
        throw(ArgumentError("initial delay state must be finite"))
    if plan.source_exposure
        _validate_frame_delay_history_extent(length(initial_state), Base.elsize(Matrix{T}),
            plan.delay_frames, true)
    end
    initial = Vector{T}(initial_state)
    history = Matrix{T}(undef, length(initial), plan.delay_frames)
    workspace = FrameDelayWorkspace(initial, history, similar(initial), 1,
        _frame_delay_metadata_history(plan), _NO_SAMPLE_METADATA, nothing)
    return reset!(workspace)
end

_frame_delay_metadata_history(plan::FrameDelayPlan) =
    plan.source_exposure && !iszero(plan.delay_frames) ?
    fill(_NO_SAMPLE_METADATA, plan.delay_frames) : nothing

function FrameDelayWorkspace(
    ::Type{T},
    extent::Integer,
    plan::FrameDelayPlan;
    initial_value::T=zero(T),
) where {T<:AbstractFloat}
    extent > 0 || throw(ArgumentError("extent must be positive"))
    return FrameDelayWorkspace(fill(initial_value, Int(extent)), plan)
end

"""
    frame_delay_history(workspace::FrameDelayWorkspace)

Return the committed frame-delay history in ring-storage order as a read-only
borrowed reference to workspace storage. Later commits update this buffer; this
reference is not a retained snapshot. Use `copy` on the analysis or control path
when a snapshot is needed, and serialize access with workspace use.
"""
frame_delay_history(workspace::FrameDelayWorkspace) = workspace.history

"""
    frame_delay_head(workspace::FrameDelayWorkspace)

Return the ring column that will leave the delay on the next valid frame.
"""
frame_delay_head(workspace::FrameDelayWorkspace) = workspace.head

function commit!(workspace::FrameDelayWorkspace)
    delay_frames = size(workspace.history, 2)
    head = workspace.head
    if !iszero(delay_frames)
        _commit_frame_delay!(workspace.backend, workspace, head)
    end
    # Complete device adoption before advancing the host ring.
    _finish_frame_delay!(workspace.backend)
    if !iszero(delay_frames)
        if workspace.metadata_history !== nothing
            workspace.metadata_history[head] = workspace.candidate_metadata
        end
        workspace.head = head == delay_frames ? 1 : head + 1
    end
    return workspace
end

function _commit_frame_delay!(::Nothing, workspace, head)
    for index in eachindex(workspace.candidate_input)
        workspace.history[index, head] = workspace.candidate_input[index]
    end
    return nothing
end

_finish_frame_delay!(::Nothing) = nothing

function discard!(workspace::FrameDelayWorkspace)
    _finish_frame_delay!(workspace.backend)
    return workspace
end

function reset!(workspace::FrameDelayWorkspace)
    _reset_frame_delay!(workspace.backend, workspace)
    workspace.head = 1
    if workspace.metadata_history !== nothing
        fill!(workspace.metadata_history, _NO_SAMPLE_METADATA)
        workspace.candidate_metadata = _NO_SAMPLE_METADATA
    end
    return workspace
end

function _reset_frame_delay!(::Nothing, workspace)
    for frame in axes(workspace.history, 2), index in eachindex(workspace.initial_state)
        workspace.history[index, frame] = workspace.initial_state[index]
    end
    copyto!(workspace.candidate_input, workspace.initial_state)
    return nothing
end

"""Expected numerical rejection from a fixed frame delay."""
@enum FrameDelayFailure::UInt8 begin
    FrameDelayNonFiniteInput = 1
end

@doc "The delayed Float32 vector input contains a non-finite value." FrameDelayNonFiniteInput

function _process_frame_delay!(
    output::AbstractVector{T},
    workspace::FrameDelayWorkspace{T},
    plan::FrameDelayPlan,
    input::AbstractVector{T},
)::Union{Nothing,FrameDelayFailure} where {T}
    Base.require_one_based_indexing(output, input)
    axes(output) == axes(input) == axes(workspace.initial_state) ||
        throw(DimensionMismatch("frame-delay input, output, and state axes must match"))
    size(workspace.history) == (length(input), plan.delay_frames) ||
        throw(DimensionMismatch("frame-delay history has an incompatible extent"))
    axes(workspace.candidate_input) == axes(input) ||
        throw(DimensionMismatch("frame-delay candidate input has incompatible axes"))
    return _process_frame_delay!(workspace.backend, output, workspace, plan, input)
end

function _process_frame_delay!(::Nothing, output, workspace, plan, input)
    !iszero(plan.delay_frames) && Base.mightalias(output, input) && throw(
        ArgumentError("positive-delay input and output must not alias"),
    )

    for value in input
        isfinite(value) || return FrameDelayNonFiniteInput
    end

    if iszero(plan.delay_frames)
        copyto!(output, input)
        return nothing
    end

    head = workspace.head
    for index in eachindex(output, input, workspace.candidate_input)
        output[index] = workspace.history[index, head]
        workspace.candidate_input[index] = input[index]
    end
    return nothing
end

@inline function _frame_delay_output_metadata!(workspace, tick, history::Vector{AdmittedSampleMetadata})
    source = history[workspace.head]
    workspace.candidate_metadata = _admitted_sample_metadata(tick)
    tick === nothing && return nothing
    if !source.present
        return AlgorithmProcessComplete(SampleMetadata(tick.sequence, tick.offset;
            timestamp_nanoseconds=tick.has_timestamp ? tick.timestamp_nanoseconds : nothing,
            terminal=tick.terminal, discontinuity=tick.discontinuity))
    end
    return AlgorithmProcessComplete(SampleMetadata(source.value;
        sequence=tick.sequence, offset=tick.offset,
        timestamp_nanoseconds=tick.has_timestamp ? tick.timestamp_nanoseconds : nothing,
        terminal=tick.terminal, discontinuity=tick.discontinuity))
end

@inline _frame_delay_output_metadata!(workspace, tick, ::Nothing) = nothing

function process!(
    output::AbstractVector{T},
    workspace::FrameDelayWorkspace{T},
    plan::FrameDelayPlan,
    input::AbstractVector{T},
) where {T}
    result = _process_frame_delay!(output, workspace, plan, input)
    result === nothing || return result
    _finish_frame_delay!(workspace.backend)
    if workspace.metadata_history !== nothing
        workspace.candidate_metadata = _NO_SAMPLE_METADATA
    end
    return output
end

function _validate_frame_delay_history_extent(extent::Int, element_bytes::Int, delay_frames::Int,
        source_exposure::Bool)
    frame_bytes = UInt128(extent) * UInt128(element_bytes)
    if source_exposure
        frame_bytes += sizeof(AdmittedSampleMetadata)
    end
    UInt128(delay_frames) <= div(UInt128(typemax(UInt32)), frame_bytes) ||
        throw(ArgumentError("frame-delay history byte extent must fit UInt32"))
    return nothing
end

"""
Delay an entire Float32 vector by `delay_frames` successful local adoptions.
Before history is available, publish `initial_value`; zero delay passes the
input through. Output values have the same units as input values.

`metadata_mode="tick-aligned"` copies the current input's metadata. In
`"source-exposure"` mode, acquisition identity, exposure start and duration,
trigger classification, optical image kind, reference timestamp, and corruption
follow the delayed vector. Publication sequence, offset, timestamp, terminal,
and discontinuity follow the current input. Initialization and inputs without
metadata supply no source facts. When the current tick has no
metadata, output metadata is absent. Delay and metadata history advance on
local adoption even when a later node rejects. An input discontinuity is
propagated on the current publication. `reset!` clears values and source facts.

Use checked CPU or eager CUDA/AMDGPU execution for positive source-exposure
delays. Prepare eager device execution with
`prepare_algorithm(FrameDelayF32, configuration, device)`. Native GPU capture
accepts tick-aligned metadata and zero delay. The combined value and metadata
history must fit UInt32 bytes. Eager processing waits for finite-value validation
and completes device copies before returning.
"""
@algorithm FrameDelayF32 begin
    label = "frame-delay-f32"
    failure = FrameDelayFailure

    """
    Set positive vector `extent`, nonnegative `delay_frames`, finite
    `initial_value`, and versioned input/output schema identifiers. Delay counts
    successful local adoptions. `metadata_mode` is `"tick-aligned"` by default
    and accepts `"source-exposure"` to preserve acquisition provenance.
    """
    @configuration FrameDelayF32Configuration begin
        extent::Int => graph_rebuild
        delay_frames::Int => graph_rebuild
        initial_value::Float32 => construction
        input_schema::String => graph_rebuild
        output_schema::String => graph_rebuild
        (metadata_mode::String = "tick-aligned") => construction
    end

    ports(configuration) = (
        input(
            :input,
            Float32,
            (configuration.extent,),
            configuration.input_schema;
            sample=:input_metadata,
        ),
        output(
            :output,
            Float32,
            (configuration.extent,),
            configuration.output_schema;
            metadata_from=:input,
        ),
    )

    prepare(configuration) = begin
        _require_same_pdm_units(configuration.input_schema, configuration.output_schema)
        configuration.extent > 0 || throw(ArgumentError("extent must be positive"))
        isfinite(configuration.initial_value) ||
            throw(ArgumentError("initial_value must be finite"))
        metadata_mode = configuration.metadata_mode
        metadata_mode in ("tick-aligned", "source-exposure") || throw(
            ArgumentError("metadata_mode must be tick-aligned or source-exposure"))
        plan = FrameDelayPlan(configuration.delay_frames, metadata_mode == "source-exposure")
        _validate_frame_delay_history_extent(configuration.extent, sizeof(Float32),
            plan.delay_frames, plan.source_exposure)
        (
            plan=plan,
            workspace=FrameDelayWorkspace(
                Float32,
                configuration.extent,
                plan;
                initial_value=configuration.initial_value,
            ),
        )
    end

    process!(plan, workspace) = begin
        failure = _process_frame_delay!(output, workspace, plan, input)
        failure === nothing || return failure
        _frame_delay_output_metadata!(workspace, input_metadata, workspace.metadata_history)
    end
end

FrameDelayF32Configuration(extent, delay_frames, initial_value, input_schema, output_schema) =
    FrameDelayF32Configuration(extent, delay_frames, initial_value, input_schema, output_schema,
        "tick-aligned")

function capture_support(prepared::PreparedAlgorithm{FrameDelayF32}, device)
    prepared.workspace.metadata_history === nothing || return NoCapture()
    return capture_support(FrameDelayF32, device)
end
