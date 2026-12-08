function _qualified_property_name(name::Union{Symbol,AbstractString})
    text = String(name)
    separator = findfirst(':', text)
    separator === nothing && throw(
        ArgumentError("Graph Property '$text' must use the qualified name 'node:property'"),
    )
    separator == firstindex(text) && throw(
        ArgumentError("Graph Property '$text' has no Node name"),
    )
    separator == lastindex(text) && throw(
        ArgumentError("Graph Property '$text' has no algorithm-local Property name"),
    )
    return Symbol(SubString(text, firstindex(text), prevind(text, separator))),
    Symbol(SubString(text, nextind(text, separator), lastindex(text)))
end

_qualified_property_name(name) = throw(
    ArgumentError("Graph Property name must be a Symbol or string, received $(typeof(name))"),
)

function _property_node_index(graph::PreparedGraph, name::Symbol)
    for index in eachindex(graph.nodes)
        graph.nodes[index].name === name && return index
    end
    throw(ArgumentError("Graph has no Node '$name'"))
end

function _named_property_assignment(plan, node::Symbol, name::Symbol, value)
    plan isa FilterGraphAlgorithms.AbstractAlgorithmPlan || throw(
        ArgumentError("Node '$node' has no scalar Property contract"),
    )
    for info in FilterGraphAlgorithms.property_infos(plan)
        info.name === name || continue
        value isa FilterGraphAlgorithms.PropertyScalar || throw(
            FilterGraphAlgorithms.PropertyTypeError(
                info.id, typeof(info.default_value), typeof(value),
            ),
        )
        return FilterGraphAlgorithms.PropertyAssignment(info.id, value)
    end
    throw(ArgumentError("Node '$node' has no Property '$name'"))
end

function _prepare_property_transaction(graph::PreparedGraph, updates::Pair...)
    isempty(updates) && throw(ArgumentError("Property transaction must not be empty"))
    assignments = [FilterGraphAlgorithms.PropertyAssignment[] for _ in graph.nodes]
    names = Set{Tuple{Symbol,Symbol}}()
    for update in updates
        name = _qualified_property_name(first(update))
        name in names && throw(
            ArgumentError("Graph Property '$(name[1]):$(name[2])' is assigned more than once"),
        )
        push!(names, name)
        node_index = _property_node_index(graph, name[1])
        plan = graph.nodes[node_index].prepared.plan
        push!(assignments[node_index], _named_property_assignment(plan, name..., last(update)))
    end

    active_plans = map(node -> node.prepared.plan, graph.nodes)
    # This checked control-plane operation prepares all replacements before
    # touching active Plans or any in-flight publication unit.
    plans = map(active_plans, Tuple(assignments)) do plan, updates
        isempty(updates) ? plan : FilterGraphAlgorithms.prepare_properties(plan, updates)
    end
    typeof(plans) === typeof(active_plans) || error(
        "prepared Property transaction changed a Plan type",
    )
    return (; plans, touched=map(updates -> !isempty(updates), Tuple(assignments)))
end

"""
    replace_properties!(graph::PreparedGraph, updates::Pair...) -> graph

Replace scalar runtime Properties as one transaction. Keys are qualified Node
and Property names, such as `"controller:gain"` or `Symbol("controller:pole")`.
Values must have the exact scalar types declared by each Algorithm's Property
schema; for a Float32 controller, use `0.2f0` rather than `0.2`.

All assignments, including each Algorithm's cross-property constraints, are
validated together before active Plans or in-flight work change. On acceptance,
the Graph discards in-flight publication units and reconciles affected Workspaces
using the same non-failing lifecycle hook as Parameter replacement. This hook
is Algorithm-specific: a leaky integrator retains committed state, while other
Algorithms may reset their state after a Plan change.

This checked control-plane call may allocate and throw. Serialize it with
`process!`, `reset!`, and other control-plane calls. Capacity-one captured
Graphs support live `closed` updates through their own method.

# Example

```julia
replace_properties!(graph, "controller:gain" => 0.2f0, "controller:pole" => 0.95f0)
```
"""
function replace_properties!(graph::PreparedGraph, updates::Pair...)
    transaction = _prepare_property_transaction(graph, updates...)
    _discard_inflight!(graph)
    _adopt_parameter_plans!(graph.nodes, transaction.plans, transaction.touched)
    return graph
end

mutable struct CapturedClosedProperty{D,H}
    const node::Symbol
    const id::UInt32
    const device::D
    const host::H
    value::Bool
end

function _prepare_captured_closed_properties(context, nodes::Tuple, captured::Tuple)
    properties = map(nodes, captured) do node, captured_node
        buffer = FilterGraphAlgorithms.captured_closed_buffer(captured_node.adapter)
        buffer === nothing && return nothing
        plan = node.prepared.plan
        infos = plan isa FilterGraphAlgorithms.AbstractAlgorithmPlan ?
            FilterGraphAlgorithms.property_infos(plan) : ()
        index = findfirst(info -> info.name === :closed, infos)
        if index === nothing || !(infos[index].update isa FilterGraphAlgorithms.RuntimeProperty) ||
                !(infos[index].default_value isa Bool) || size(buffer) != (1,) || eltype(buffer) !== Bool
            throw(GraphConfigurationError("Node '$(node.name)' has an invalid captured 'closed' Property contract"))
        end
        id = infos[index].id
        host = _allocate_captured_host_buffer(context, (element_type=Bool, shape=(1,)))
        value = FilterGraphAlgorithms.property_value(plan, id)
        return CapturedClosedProperty(node.name, id, buffer, host, value)
    end
    return filter(!isnothing, properties)
end

"""
    captured_loop_properties(graph::PreparedCapturedGraph) -> Tuple

Return the qualified `node:closed` Properties supported by this captured Graph
and their last accepted `Bool` values. The tuple follows prepared Node order.
Serialize this query with other control-plane calls.
"""
function captured_loop_properties(graph::PreparedCapturedGraph)
    return map(graph.closed_properties) do property
        "$(property.node):closed" => property.value
    end
end

@inline _captured_loop_values(graph) = map(property -> property.value, graph.closed_properties)

# Both buffers belong to the graph. Native backends may use their pinned
# staging directly on the retained stream.
@inline _copy_captured_closed!(context, device, host) = _copy_to_captured!(context, device, host)

@inline _copy_captured_loop_values!(context, ::Tuple{}, ::Tuple{}, force) = nothing

@inline function _copy_captured_loop_values!(context, properties::Tuple, values::Tuple, force)
    property = first(properties)
    value = first(values)
    if force || value !== property.value
        property.host[1] = value
        _copy_captured_closed!(context, property.device, property.host)
    end
    return _copy_captured_loop_values!(context, Base.tail(properties), Base.tail(values), force)
end

# PipeWire validates the requested batch before publishing a typed tuple to
# the serialized owner. Force an upload during startup to warm the transfer
# without changing loop state.
function _set_captured_loop_values!(
    graph::PreparedCapturedGraph, values::NTuple{N,Bool}, force::Bool=false,
) where {N}
    _throw_unavailable_captured_graph(graph)
    properties = graph.closed_properties
    N == length(properties) || throw(ArgumentError("wrong number of captured loop Properties"))
    isempty(properties) && return graph
    !force && values == _captured_loop_values(graph) && return graph

    graph.state = CapturedGraphRunning
    try
        _with_captured_context(graph.context) do
            try
                _copy_captured_loop_values!(graph.context, properties, values, force)
                _synchronize_captured_graph!(graph.context)
            catch
                _drain_captured_storage!(graph.context, graph)
                rethrow()
            end
        end
    catch error
        graph.snapshot_available = false
        throw(_fault_captured_graph!(graph, :properties, error))
    end
    map(properties, values) do property, value
        property.value = value
    end
    graph.state = CapturedGraphReady
    return graph
end

"""
    replace_properties!(graph::PreparedCapturedGraph, updates::Pair...) -> graph

At a serialized boundary between captured frames, replace one or more of the
qualified `node:closed` Properties listed by [`captured_loop_properties`](@ref).
Each assignment requires a `Bool`. Validate the whole batch before changing any
device setting. A successful update applies to the next frame and preserves
controller history, resident feedback, and the last published frame. An
unexpected transfer failure faults the owner until `reset!` restores the last
accepted settings and resets the captured state.
"""
function replace_properties!(graph::PreparedCapturedGraph, updates::Pair...)
    _throw_unavailable_captured_graph(graph)
    isempty(updates) && throw(ArgumentError("Property transaction must not be empty"))
    properties = graph.closed_properties
    values = _captured_loop_values(graph)
    assigned = Set{Int}()
    for (name, value) in updates
        node, property = _qualified_property_name(name)
        index = findfirst(control -> control.node === node, properties)
        if index === nothing || property !== :closed
            throw(ArgumentError("captured Graph does not support live Property '$name'"))
        end
        index in assigned && throw(ArgumentError("Graph Property '$node:$property' is assigned more than once"))
        push!(assigned, index)
        value isa Bool || throw(FilterGraphAlgorithms.PropertyTypeError(properties[index].id, Bool, typeof(value)))
        values = Base.setindex(values, value, index)
    end
    return _set_captured_loop_values!(graph, values)
end

function replace_properties!(
    owner::Union{
        PreparedCapturedPipeline,
        PreparedCpuProgressiveGraph,
        PreparedGpuProgressiveGraph,
        PreparedGpuReadoutGraph,
    },
    updates::Pair...,
)
    throw(ArgumentError(
        "replace_properties! supports ordinary PreparedGraph owners only; " *
        "stop processing, drain and close the old owner where applicable, " *
        "update the Node's props in the configuration, and prepare a new owner " *
        "with the same preparation function. Do not mutate the owner's retained Graph.",
    ))
end
