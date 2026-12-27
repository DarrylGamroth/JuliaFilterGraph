using PipeWireAO

# Callback skeletons and their independent metadata owners share one lease.
struct NativeCallbackStorage{T}
    records::Vector{T}
    metadata::Vector{MetadataSnapshot}
end
Base.pointer(storage::NativeCallbackStorage,index::Int=1)=pointer(storage.records,index)
Base.length(storage::NativeCallbackStorage)=length(storage.records)
Base.eachindex(storage::NativeCallbackStorage)=eachindex(storage.records)
Base.getindex(storage::NativeCallbackStorage,index::Int)=storage.records[index]
Base.vcat(storages::NativeCallbackStorage...)=NativeCallbackStorage(vcat(map(s -> s.records,storages)...),vcat(map(s -> s.metadata,storages)...))
function callback_field(storage::NativeCallbackStorage,::Val{Field},index::Int=1) where {Field}
    T=eltype(storage.records); field=findfirst(==(Field),fieldnames(T))
    return Ptr{fieldtype(T,field)}(Ptr{UInt8}(pointer(storage,index))+fieldoffset(T,field))
end
function native_callback_buffer(data::Vector;
        byte_offset::Int=0, payload_bytes::Int=sizeof(data) - byte_offset,
        header::Union{Nothing,BufferHeader}=nothing,header_available::Bool=true,
        acquisition_sequence::Union{Nothing,UInt64}=nothing,properties_available::Bool=true,
        trigger_state::Union{Nothing,AcquisitionTriggerState}=nothing,
        optical_classification::Union{Nothing,OpticalClassification}=nothing,
        extra_property::Union{Nothing,Int64}=nothing,extra_property_size::Int=8,
        exposure_duration_nanoseconds::Union{Nothing,UInt64}=nothing,
        exposure_start::Union{Nothing,ExposureTiming}=nothing,present::Bool=true)
    native=PipeWireAO.LibPipeWire
    requirements=((header!==nothing || header_available ? (MetadataRequirement(SPA.META_HEADER),) : ())...,MetadataRequirement(SPA.META_ACQUISITION_IDENTITY),
        MetadataRequirement(SPA.META_EXPOSURE_TIMING),MetadataRequirement(SPA.META_REFERENCE_TIMESTAMP),
        MetadataRequirement(SPA.META_OPTICAL_CHOPPING),MetadataRequirement(SPA.META_ELECTRICAL_TRIGGER),MetadataRequirement(0x900,extra_property_size))
    snapshot=MetadataSnapshot(requirements)
    writable=writable_metadata_records(snapshot)
    header===nothing || set_buffer_header!(writable,header)
    acquisition_sequence===nothing || set_acquisition_identity!(writable,AcquisitionIdentity(AcquisitionDomain(ntuple(UInt8,16)),7,acquisition_sequence))
    trigger_state===nothing || set_trigger_classification!(writable,trigger_state)
    optical_classification===nothing || set_optical_classification!(writable,optical_classification)
    if exposure_start!==nothing
        set_exposure_timing!(writable,exposure_start)
    elseif exposure_duration_nanoseconds!==nothing
        set_exposure_timing!(writable,ExposureTiming(;duration_nanoseconds=exposure_duration_nanoseconds))
    end
    extra_property===nothing || set_metadata_bytes!(writable,UInt32(0x900),Tuple(reinterpret(UInt8,[extra_property])))
    0 <= byte_offset <= sizeof(data) && 0 <= payload_bytes <= sizeof(data) - byte_offset ||
        throw(ArgumentError("callback range exceeds mapped storage"))
    address = Ptr{Cvoid}(pointer(data)) + byte_offset
    remaining = sizeof(data) - byte_offset
    buffers=[native.pw_ndarray_filter_buffer(UInt32(sizeof(native.pw_ndarray_filter_buffer)),
        present ? UInt32(0) : native.PW_NDARRAY_FILTER_BUFFER_FLAG_INPUT_UNAVAILABLE,
        present ? address : C_NULL, present ? UInt64(payload_bytes) : UInt64(0),
        present ? UInt64(remaining) : UInt64(0), present ? snapshot.count : UInt32(0),0,
        present ? pointer(snapshot.descriptors) : C_NULL)]
    return NativeCallbackStorage(buffers,[snapshot])
end
function set_native_callback_duration!(storage,duration::UInt64,index::Int=1)
    records=writable_metadata_records(storage.metadata[index])
    current=exposure_timing(records)
    value=current===nothing || !current.has_start ? ExposureTiming(;duration_nanoseconds=duration) :
        ExposureTiming(current.start_nanoseconds;clock=current.clock,duration_nanoseconds=duration)
    set_exposure_timing!(records,value)
    return nothing
end
set_native_callback_flags!(storage,flags::UInt32,index::Int=1)=(unsafe_store!(callback_field(storage,Val(:flags),index),flags);storage)
native_callback_flags(storage,index::Int=1)=unsafe_load(callback_field(storage,Val(:flags),index))
native_callback_metadata_valid(storage,index::Int=1)=UInt32(buffer_header(storage.metadata[index])!==nothing && iszero(native_callback_flags(storage,index)&PipeWireAO.LibPipeWire.PW_NDARRAY_FILTER_BUFFER_FLAG_OUTPUT_UNAVAILABLE))
native_callback_header(storage,index::Int=1)=buffer_header(storage.metadata[index])
function native_callback_acquisition(storage,index::Int=1)
    records=storage.metadata[index]
    timing=exposure_timing(records)
    return (identity=acquisition_identity(records),duration=timing===nothing || !timing.has_duration ? nothing : timing.duration_nanoseconds,
        exposure_start=timing===nothing || !timing.has_start ? nothing : timing,
        trigger=trigger_classification(records),optical=optical_classification(records))
end

function native_callback_custom_value(storage,index::Int=1)
    record=metadata_record(storage.metadata[index],UInt32(0x900))
    record===nothing && return nothing
    raw=metadata_bytes(record)
    value=Int64(sum(UInt64(raw[i]) << (8*(i-1)) for i in eachindex(raw)))
    return iszero(value) ? nothing : value
end
