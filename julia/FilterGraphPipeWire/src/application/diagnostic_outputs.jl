# A diagnostic observes a node's accepted value. Its publisher owns the copies;
# it never owns the graph's working buffers.
struct ServiceDiagnostic{P,R}
    publisher::P
    route::R
    source_input::Int
end

struct CapturedDiagnosticPort{Name} end

function _diagnostic_channel_options(spec, options)
    name = String(spec.port)
    haskey(options.channel_units, name) || return (;)
    return (; channel_units=(; spec.port => options.channel_units[name]))
end

function _synchronous_units(options, outputs)
    isempty(options.diagnostics) && return options.channel_units
    observed = map(spec -> spec.port, options.diagnostics)
    return filter(options.channel_units) do (name, _)
        port = Symbol(name)
        return port in outputs || port ∉ observed
    end
end

function _prepare_service_diagnostic(graph::PreparedGraph, spec, options, index)
    route = graph.output_routes[index]
    publisher = DiagnosticPublisher(options.name * ".diagnostic." * String(spec.port),
        spec.port, graph.output_formats[spec.port], spec.rate; remote=options.remote,
        base_rate=options.rate, boundary_layout=options.boundary_layout, capacity=spec.capacity,
        _diagnostic_channel_options(spec, options)...)
    return publisher, route
end

function _prepare_service_diagnostic(graph::PreparedCapturedGraph, spec, options, index)
    publisher = DiagnosticPublisher(options.name * ".diagnostic." * String(spec.port),
        spec.port, graph.output_formats[spec.port], spec.rate; remote=options.remote,
        base_rate=options.rate, capacity=spec.capacity, _diagnostic_channel_options(spec, options)...,
        prepare_transfer=dst -> FilterGraphs.prepare_output_snapshot(graph, spec.port, dst),
        ready=FilterGraphs.snapshot_ready)
    return publisher, CapturedDiagnosticPort{spec.port}()
end

_diagnostic_inputs(graph::PreparedCapturedGraph, feedback) = keys(graph.input_formats)
function _diagnostic_inputs(graph::PreparedGraph, feedback)
    inputs = keys(graph.input_formats)
    return isnothing(feedback) ? inputs : Tuple(name for name in inputs if name !== first(feedback))
end

function _close_service_diagnostics(bindings)
    errors = Exception[]
    for binding in bindings
        try
            close(binding.publisher)
        catch error
            push!(errors, error)
        end
    end
    isempty(errors) || throw(CompositeException(errors))
    return nothing
end

function _prepare_service_diagnostics(graph, options)
    isempty(options.diagnostics) && return ()
    sources = FilterGraphs.output_metadata_source_inputs(graph)
    inputs = keys(graph.input_formats)
    public_inputs = _diagnostic_inputs(graph, options.feedback)
    bindings = ServiceDiagnostic[]
    try
        for spec in options.diagnostics
            index = something(findfirst(==(spec.port), keys(graph.output_formats)))
            source = sources[index]
            public_index = iszero(source) ? 0 : something(findfirst(==(inputs[source]), public_inputs), 0)
            publisher, route = _prepare_service_diagnostic(graph, spec, options, index)
            push!(bindings, ServiceDiagnostic(publisher, route, public_index))
        end
        return Tuple(bindings)
    catch
        _close_service_diagnostics(bindings)
        rethrow()
    end
end

@inline _diagnostic_available(route, graph::PreparedGraph) =
    FilterGraphs._route_available(route, graph.node_output_available)
@inline _diagnostic_available(::CapturedDiagnosticPort, ::PreparedCapturedGraph) = true
@inline _diagnostic_sample(route, graph::PreparedGraph) =
    FilterGraphs._route_metadata(route, (), graph.node_output_metadata)
@inline _diagnostic_sample(::CapturedDiagnosticPort{Name}, graph::PreparedCapturedGraph) where {Name} =
    FilterGraphs._admitted_metadata(getproperty(graph.published_metadata, Name))

@inline function _copy_diagnostic!(slot, route, graph::PreparedGraph)
    copyto!(slot.payload, FilterGraphs._route_value(route, (), graph.node_outputs))
    return true
end
@inline _copy_diagnostic!(slot, ::CapturedDiagnosticPort, ::PreparedCapturedGraph) =
    FilterGraphs.try_snapshot!(slot.transfer)

@inline function _observe_service_output!(binding, owner)
    _diagnostic_available(binding.route, owner.graph) || return nothing
    slot = _acquire_diagnostic!(binding.publisher)
    isnothing(slot) && return nothing
    try
        source = iszero(binding.source_input) ? nothing : getfield(values(owner.input_records), binding.source_input)
        sample = _diagnostic_sample(binding.route, owner.graph)
        _cache_output_metadata!(slot.snapshot, source, sample)
        if _copy_diagnostic!(slot, binding.route, owner.graph)
            _complete_diagnostic!(binding.publisher, slot)
        else
            _cancel_diagnostic!(binding.publisher, slot)
        end
    catch
        # A partially submitted transfer keeps its storage until service shutdown.
        _cancel_diagnostic!(binding.publisher, slot; failed=true)
    end
    return nothing
end

@inline _observe_service_outputs!(::Tuple{}, owner) = nothing
@inline function _observe_service_outputs!(bindings::Tuple, owner)
    _observe_service_output!(first(bindings), owner)
    return _observe_service_outputs!(Base.tail(bindings), owner)
end

_reset_diagnostics!(bindings) = foreach(binding -> _reset_diagnostic!(binding.publisher), bindings)

function _synchronous_graph(graph::PreparedGraph, options)
    isempty(options.diagnostics) && return graph
    observed = map(spec -> spec.port, options.diagnostics)
    ports = _service_output_ports(graph.output_formats, options.feedback, options.outputs, observed)
    private = isnothing(options.feedback) ? nothing : last(options.feedback)
    names = Tuple(name for name in keys(graph.output_formats) if name in ports.synchronous || name === private)
    return FilterGraphs._select_execution_outputs(graph, names)
end
_synchronous_graph(graph, options) = graph
