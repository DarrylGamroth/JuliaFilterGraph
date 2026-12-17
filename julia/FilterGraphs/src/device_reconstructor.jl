# These progressive algorithms already have eager device workspaces. Their
# frame admission, metadata, gain update and rejection belong to the algorithm.
const _ProgressiveReconstructor = Union{
    FilterGraphAlgorithms.PyramidRowReconstructorF32,
    FilterGraphAlgorithms.PyramidReadoutReconstructorF32,
    FilterGraphAlgorithms.ShackHartmannRowReconstructorF32,
    FilterGraphAlgorithms.ShackHartmannReadoutReconstructorF32,
}

mutable struct _DeviceReconstructor{C,A,I,O,F,G,S}
    context::C
    algorithm::A
    input::I
    outputs::O
    input_formats::F
    output_formats::G
    output_metadata_sources::S
    faulted::Bool
end

function _reconstructor_formats(prepared::FilterGraphAlgorithms.PreparedAlgorithm{D},
        direction) where {D<:_ProgressiveReconstructor}
    ports = FilterGraphAlgorithms.algorithm_ports(D)
    formats = FilterGraphAlgorithms.algorithm_formats(prepared)
    return (; (p.name => format for (p, format) in zip(ports, formats)
        if p.role isa FilterGraphAlgorithms.FrameData && p.direction isa direction)...)
end

function _prepare_device_reconstructor(prepared, device)
    inputs = _reconstructor_formats(prepared, FilterGraphAlgorithms.InputPort)
    outputs = _reconstructor_formats(prepared, FilterGraphAlgorithms.OutputPort)
    context, algorithm, input, buffers =
        _device_reconstructor_storage(device, prepared, only(inputs), outputs)
    return _DeviceReconstructor(context, algorithm, input, buffers, inputs, outputs,
        map(_ -> 1, values(outputs)), false)
end

function _device_reconstructor_storage end
function _load_device_block! end
function _store_device_command! end

function _assert_gpu_readout_open(owner::_DeviceReconstructor)
    owner.faulted && error("device reconstruction faulted, prepare a new owner")
end

function _abandon_gpu_readout!(owner::_DeviceReconstructor)
    FilterGraphAlgorithms.discard!(owner.algorithm.workspace)
    return nothing
end

function reset!(owner::_DeviceReconstructor)
    _assert_gpu_readout_open(owner)
    _with_captured_context(owner.context) do
        FilterGraphAlgorithms.reset!(owner.algorithm)
    end
    return owner
end

function _process_reconstructor!(prepared::FilterGraphAlgorithms.PreparedAlgorithm{D},
        outputs, input, sample) where {D}
    result = FilterGraphAlgorithms._process_admitted!(
        values(outputs)..., prepared, input, sample)
    return FilterGraphAlgorithms._finish_checked_process!(D, prepared.workspace, result)
end

function _reconstruct_device_block!(owner::_DeviceReconstructor, block::_DeviceInput,
        sample, frame)
    _assert_gpu_readout_open(owner)
    try
        return _with_captured_context(owner.context) do
            _load_device_block!(owner.context, owner, block)
            result = _process_reconstructor!(owner.algorithm, owner.outputs, owner.input, sample)
            result isa FilterGraphAlgorithms.AlgorithmProcessResult && result.complete ||
                return nothing
            result.has_metadata && result.metadata.terminal && frame isa _DeviceFrame ||
                error("unexpected nonterminal reconstruction")
            _store_device_command!(owner.context, owner, frame)
            return result.metadata
        end
    catch
        owner.faulted = true
        _drain_captured_storage!(owner.context, owner)
        rethrow()
    end
end
