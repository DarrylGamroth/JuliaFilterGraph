"""Ordering state for one detector frame, with offsets in rows or packet ordinals."""
mutable struct DetectorBlockFrame{OffsetUnit}
    active::Bool
    metadata::SampleMetadata
    next_offset::Int
    pending_discontinuity::Bool
    current_discontinuity::Bool
end

DetectorBlockFrame{Unit}() where {Unit} =
    DetectorBlockFrame{Unit}(false, _EMPTY_SAMPLE_METADATA, 0, false, false)

const RowBlockFrame = DetectorBlockFrame{:row}
const DetectorReadoutFrame = DetectorBlockFrame{:ordinal}

function _finish_detector_block_frame!(frame::DetectorBlockFrame; discontinuity::Bool=false)
    frame.active = false
    frame.next_offset = 0
    frame.pending_discontinuity = discontinuity
    frame.current_discontinuity = false
    return frame
end

_abandon_detector_readout!(frame::DetectorReadoutFrame) = _finish_detector_block_frame!(frame; discontinuity=true)
_complete_detector_readout!(frame::DetectorReadoutFrame) = _finish_detector_block_frame!(frame)
_abandon_row_block_frame!(frame::RowBlockFrame) = _finish_detector_block_frame!(frame; discontinuity=true)
_complete_row_block_frame!(frame::RowBlockFrame) = _finish_detector_block_frame!(frame)
_reset_row_block_frame!(frame::RowBlockFrame) = _finish_detector_block_frame!(frame)

function _accept_detector_block!(frame::DetectorBlockFrame, sample::SampleMetadata,
        offset::Integer, stride::Int, extent::Int)
    if sample.corrupted
        _finish_detector_block_frame!(frame; discontinuity=true)
        return false
    end
    first = Int(offset)
    if iszero(first)
        # A new start supersedes an unfinished frame and inherits any prior loss.
        frame.current_discontinuity = frame.active || frame.pending_discontinuity || sample.discontinuity
        frame.active = true
        frame.metadata = sample
        frame.next_offset = 0
        frame.pending_discontinuity = false
    elseif !frame.active || sample.discontinuity || !_same_row_block_metadata(frame.metadata, sample)
        _finish_detector_block_frame!(frame; discontinuity=true)
        return false
    end

    if first != frame.next_offset || first > extent - stride
        _finish_detector_block_frame!(frame; discontinuity=true)
        return false
    end
    next_offset = first + stride
    if sample.terminal != (next_offset == extent)
        _finish_detector_block_frame!(frame; discontinuity=true)
        return false
    end
    frame.next_offset = next_offset
    return true
end

function _accept_row_block!(frame::RowBlockFrame, sample::SampleMetadata,
        first_row::Int, block_rows::Int, image_rows::Int)
    accepted = _accept_detector_block!(frame, sample, first_row, block_rows, image_rows)
    return accepted, frame.next_offset
end

function _accept_detector_readout!(frame::DetectorReadoutFrame, sample::SampleMetadata, block_count::Int)
    if block_count <= 0
        _finish_detector_block_frame!(frame; discontinuity=true)
        return false
    end
    return _accept_detector_block!(frame, sample, sample.offset, 1, block_count)
end
