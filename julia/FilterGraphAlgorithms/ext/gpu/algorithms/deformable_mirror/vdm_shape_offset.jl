import FilterGraphAlgorithms: VdmShapeOffsetF32, VdmShapeOffsetPlan

# Shape offset rejects the earliest coordinate, checking its input before its
# addition. This differs from VectorOffset's complete input scan before sums.
@kernel function _vdm_shape_offset_candidate!(candidate, requested, active_offset,
        status, input_failure, output_failure, publication, ::Val{First}) where {First}
    lane = @index(Local, Linear)
    failures = @localmem Int32 (1,)
    @uniform valid = First || @inbounds iszero(status[1])
    lane == 1 && @inbounds(failures[1] = typemax(Int32))
    @synchronize
    failure = typemax(Int32)
    index = Int(lane)
    while valid && index <= length(requested)
        @inbounds value = requested[index]
        if !isfinite(value)
            failure = Int32(2index - 1)
            break
        end
        @inbounds addition = FilterGraphAlgorithms._pdm_offset_sum(value, active_offset[index])
        if !isfinite(addition)
            failure = Int32(2index)
            break
        end
        @inbounds candidate[index] = addition
        index += VALIDATION_WORKGROUP_SIZE
    end
    # Only failing lanes contend. The barrier also joins all readers of
    # requested before an in-place publication can change it.
    if failure != typemax(Int32)
        KernelAbstractions.@atomic min(failures[1], failure)
    end
    @synchronize
    earliest = @inbounds failures[1]
    if valid && lane == 1 && (First || earliest != typemax(Int32))
        @inbounds status[1] = earliest == typemax(Int32) ? Int32(0) :
            isodd(earliest) ? input_failure : output_failure
    end
    if valid && earliest == typemax(Int32) && publication !== nothing
        index = Int(lane)
        while !First && index <= length(publication.output)
            @inbounds publication.output[index] = candidate[index]
            index += VALIDATION_WORKGROUP_SIZE
        end
        index = Int(lane)
        while index <= length(publication.current)
            @inbounds publication.current[index] = publication.offset[index]
            index += VALIDATION_WORKGROUP_SIZE
        end
    end
end

struct VdmShapeOffset{K,P,O,C,I,A,S,B}
    candidate!::K
    publish!::P
    output::O
    current_offset::C
    requested::I
    active_offset::A
    shape_offset::A
    candidate_output::B
    frame_status::S
    input_failure::Int32
    output_failure::Int32
    zero_active::Bool
end

function _prepare_capture(::CompleteTransition, device,
        prepared::PreparedAlgorithm{VdmShapeOffsetF32, <:VdmShapeOffsetPlan},
        outputs::Tuple, inputs::Tuple, frame_status, node_index::Int32)
    length(outputs) == 2 && length(inputs) == 1 ||
        throw(ArgumentError("shape offset capture requires one input and two outputs"))
    output, current = outputs
    requested = only(inputs)
    length(requested) <= (typemax(Int32) >> 1) ||
        throw(ArgumentError("shape offset extent exceeds status indexing capacity"))
    for (name, array) in zip((:output, Symbol("current-offset"), :requested), (outputs..., inputs...))
        FilterGraphAlgorithms._validate_declared_array(
            FilterGraphAlgorithms.algorithm_format(prepared, name), array)
        _require_capture_array("shape offset input/output", array, device)
    end
    _require_capture_array("captured frame status", frame_status, device)
    (_capture_arrays_overlap(output, current) || _capture_arrays_overlap(current, requested)) &&
        throw(ArgumentError("shape offset readback must not alias commands"))
    output === requested || !_capture_arrays_overlap(output, requested) ||
        throw(ArgumentError("shape offset command must not partially overlap input"))
    _require_capture_workgroup(device, VALIDATION_WORKGROUP_SIZE;
        shared_memory=sizeof(Int32))
    backend = KernelAbstractions.get_backend(requested)
    # Keep parallel publication for larger vectors and unqualified backends.
    publish! = _supports_validation_reuse(backend) &&
        max(length(output), length(current)) <= 16 * VALIDATION_WORKGROUP_SIZE &&
        !any(array -> _capture_arrays_overlap(frame_status, array), (output, current, requested)) ?
        nothing : _publish_vector_combination!(backend, PROJECTION_WORKGROUP_SIZE)
    return VdmShapeOffset(_vdm_shape_offset_candidate!(backend, VALIDATION_WORKGROUP_SIZE),
        publish!, output, current, requested,
        _capture_array(device, prepared.plan.active_offset), _capture_array(device, prepared.plan.shape_offset),
        _capture_array(device, zeros(Float32, length(output))), frame_status,
        _failure_code(node_index, VectorLinearCombinationNonFiniteInput),
        _failure_code(node_index, VectorLinearCombinationNonFiniteOutput),
        all(bits -> iszero(bits & 0x7fffffff), reinterpret(UInt32, prepared.plan.active_offset)))
end

preflight(::VdmShapeOffset) = nothing
enqueue!(c::VdmShapeOffset) = _enqueue_shape_offset!(c, Val(false))

function _enqueue_shape_offset!(c::VdmShapeOffset, first::Val{First}) where {First}
    publication = c.publish! === nothing ?
        (; c.output, current=c.current_offset, offset=c.shape_offset) : nothing
    # For a graph-owned first node the output itself is private candidate
    # storage. Status still gates all readback and state adoption.
    candidate = First ? c.output : c.candidate_output
    c.candidate!(candidate, c.requested, c.active_offset, c.frame_status,
        c.input_failure, c.output_failure, publication, first; ndrange=VALIDATION_WORKGROUP_SIZE)
    if c.publish! !== nothing
        c.publish!(c.output, c.candidate_output, c.current_offset, c.shape_offset, c.frame_status;
            ndrange=max(length(c.output), length(c.current_offset)))
    end
    return nothing
end
function complete!(c::VdmShapeOffset, status::Int32)
    status == c.input_failure && return VectorLinearCombinationNonFiniteInput
    status == c.output_failure && return VectorLinearCombinationNonFiniteOutput
    return nothing
end
function reset!(c::VdmShapeOffset)
    fill!(c.candidate_output, 0.0f0)
    return c
end
preserves_inputs(c::VdmShapeOffset) =
    _supports_validation_reuse(KernelAbstractions.get_backend(c.frame_status)) &&
    !_capture_arrays_overlap(c.output, c.requested)
finite_output(c::VdmShapeOffset, ::Val{1}) =
    _supports_validation_reuse(KernelAbstractions.get_backend(c.frame_status))
finite_output(c::VdmShapeOffset, ::Val{2}) =
    _supports_validation_reuse(KernelAbstractions.get_backend(c.frame_status))
