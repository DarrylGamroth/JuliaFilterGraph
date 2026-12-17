# Resolve scientific obligations at preparation time; no transport identifiers
# enter the numerical Algorithms package.
_fact_type(fact::Symbol)=fact===:acquisition_identity ? PipeWireAO.SPA.META_ACQUISITION_IDENTITY :
    fact===:exposure_duration_nanoseconds ? PipeWireAO.SPA.META_EXPOSURE_TIMING :
    fact===:chopped_image_kind ? PipeWireAO.SPA.META_OPTICAL_CHOPPING :
    throw(ArgumentError("unsupported required sample fact $fact"))

"""
    required_input_metadata(graph; produced=NamedTuple())

Resolve Algorithm-required semantic facts through declared metadata provenance.
Return a NamedTuple of required record tuples for public inputs; Header is implicit.
`produced=(raw=(:chopped_image_kind,),)` explicitly declares facts supplied by an
input adapter instead of an incoming record. Actual facts are still checked after
that adapter and before any Graph Algorithm runs.
"""
function required_input_metadata(graph;produced::NamedTuple=NamedTuple())
    facts=FilterGraphs.required_input_sample_metadata(graph)
    all(name -> haskey(facts,name),keys(produced)) || throw(ArgumentError("produced facts refer to an unknown graph input"))
    for supplied_facts in values(produced), fact in supplied_facts
        _fact_type(fact)
    end
    return map(keys(facts),values(facts)) do name,required
        supplied=haskey(produced,name) ? getproperty(produced,name) : ()
        Tuple(PipeWireAO.MetadataRequirement(_fact_type(fact);required=true) for fact in required if !(fact in supplied))
    end |> result -> NamedTuple{keys(facts)}(result)
end

_synchronized_acquisition_sources(::Val{:sequence}, graph) = nothing
function _synchronized_acquisition_sources(::FilterGraphs.SynchronizedAcquisitionMatch, graph)
    return NamedTuple{keys(FilterGraphs.output_formats(graph))}(FilterGraphs.output_metadata_source_inputs(graph))
end

_acquisition_port_settings(settings, port, ::Nothing) = settings
_is_acquisition_record(record::PipeWireAO.MetadataRequirement) = record.type == PipeWireAO.SPA.META_ACQUISITION_IDENTITY
_is_acquisition_record(record) = false

function _acquisition_port_settings(settings, port, sources::NamedTuple)
    port.parameter && return settings
    # Optional input identity lets the join retire windows on unidentified arrivals.
    required = false
    if port.direction == PipeWireAO.DIRECTION_OUTPUT
        propagation = get(settings, :propagation, :produce)
        # Native :preserve reserves all input layouts. A sourced :produce
        # output also preserves in Julia, so explicitly require identity storage.
        required = propagation === :produce && !iszero(getproperty(sources, Symbol(port.name)))
        (propagation === :preserve || required) || return settings
    end

    metadata = Tuple(get(settings, :metadata, ()))
    if !any(_is_acquisition_record, metadata)
        identity = PipeWireAO.MetadataRequirement(PipeWireAO.SPA.META_ACQUISITION_IDENTITY; required)
        metadata = (metadata..., identity)
    elseif required
        metadata = map(metadata) do record
            _is_acquisition_record(record) && !record.required || return record
            return PipeWireAO.MetadataRequirement(record.type, record.size; required=true)
        end
    end
    return merge(settings, (; metadata))
end

_prepare_required_facts!(owner)=nothing
function _prepare_required_facts!(owner::Union{PreparedGraphOwner,PreparedCapturedGraphOwner})
    return _prepare_required_facts!(owner.input_records, owner.graph)
end

_prepare_required_facts!(owner::CapturedWorkerOwner) =
    _prepare_required_facts!(owner.input_records, owner.worker.graph)

function _prepare_required_facts!(records::NamedTuple, graph)
    facts=FilterGraphs.required_input_sample_metadata(graph)
    for (name,snapshot) in pairs(records)
        snapshot.required_facts=collect(Symbol,getproperty(facts,name))
    end
    return nothing
end

function _prepare_required_facts!(slot::PreparedCapturedGraphSlot)
    _prepare_required_facts!(slot.first)
    _prepare_required_facts!(slot.second)
    return nothing
end

@inline _check_input_facts!(::Tuple{},::Tuple{})=nothing
@inline function _check_input_facts!(snapshots::Tuple,metadata::Tuple)
    required=first(snapshots).required_facts
    sample=first(metadata)
    for fact in required
        valid=sample.present && (fact===:acquisition_identity ? sample_acquisition_identity(sample.value)!==nothing :
            fact===:exposure_duration_nanoseconds ? sample_exposure_duration_nanoseconds(sample.value)!==nothing :
            fact===:chopped_image_kind ? (sample_chopped_image_kind(sample.value)!==nothing &&
                sample_chopped_image_kind(sample.value)!=FilterGraphAlgorithms.ChoppedImageAbsent) : false)
        valid || throw(InvalidStateException("required input sample fact $fact is unavailable",:metadata))
    end
    return _check_input_facts!(Base.tail(snapshots),Base.tail(metadata))
end
_preflight_input_facts!(owner,inputs)=nothing
function _preflight_input_facts!(owner::PreparedGraphOwner,inputs)
    owner.join===nothing && owner.feedback===nothing && return nothing
    facts = _checked_input_facts(values(owner.input_records), inputs, 1)
    return owner.join isa FilterGraphs.PreparedComposition ? facts : nothing
end

@inline function _preflight_input_facts!(snapshots::Tuple, inputs, index)
    _checked_input_facts(snapshots, inputs, index)
    return nothing
end

# Reuse the decoded facts within this callback only. Keep unchecked ports
# lazy so an optional record cannot change the order of preflight failures.
@inline _checked_input_facts(::Tuple{}, inputs, index) = ()
@inline function _checked_input_facts(snapshots::Tuple, inputs, index)
    sample = FilterGraphAlgorithms._NO_SAMPLE_METADATA
    if !isempty(first(snapshots).required_facts) && PipeWireAO.input_available(inputs[index])
        sample = _buffer_metadata(inputs[index])
        _check_input_facts!((first(snapshots),), (sample,))
    end
    return (sample, _checked_input_facts(Base.tail(snapshots), inputs, index + 1)...)
end

_preflight_input_facts!(owner::PreparedCapturedGraphOwner,inputs)=
    _preflight_input_facts!(values(owner.input_records),inputs,1)

required_input_metadata(slot::PreparedCapturedGraphSlot;produced::NamedTuple=NamedTuple())=
    required_input_metadata(slot.first.graph;produced)
