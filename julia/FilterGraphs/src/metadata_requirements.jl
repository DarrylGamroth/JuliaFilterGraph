"""
    required_input_sample_metadata(graph)

Resolve mandatory Algorithm sample facts through declared metadata sources to
public Graph inputs. Facts use transport-neutral SampleMetadata field names.
Captured owners retain this cold contract from their checked source Graph.
Acquisition synchronization handles an unidentified arrival by expiring pending
windows. Its matching identity is separate from this pre-admission contract.
"""
function required_input_sample_metadata end

function required_input_sample_metadata(graph::PreparedGraph)
    facts = map(_ -> Symbol[], graph.input_formats)
    foreach(graph.nodes, graph.input_routes) do node, routes
        for (name, route) in zip(node.input_names, routes)
            source_facts = nothing
            for fact in FilterGraphAlgorithms.required_sample_metadata(node.prepared, name)
                if isnothing(source_facts)
                    source = _metadata_source_input(graph, route)
                    iszero(source) && throw(ArgumentError(
                        "required sample fact $fact has no declared external metadata source",
                    ))
                    source_facts = facts[source]
                end
                fact in source_facts || push!(source_facts, fact)
            end
        end
    end
    return map(Tuple, facts)
end

function required_input_sample_metadata(graph::PreparedComposition)
    all_facts=required_input_sample_metadata(graph.graph)
    return NamedTuple{keys(graph.input_formats)}(map(name -> getproperty(all_facts,name),keys(graph.input_formats)))
end
required_input_sample_metadata(graph::PreparedCapturedGraph)=graph.required_sample_metadata


required_input_sample_metadata(owner::Union{PreparedCpuProgressiveGraph,PreparedGpuProgressiveGraph,
    PreparedGpuReadoutGraph,PreparedCapturedPipeline,PreparedLatestHold,PreparedSynchronizedInputs})=
    required_input_sample_metadata(owner.graph)

function required_input_sample_metadata(owner::PreparedScheduledInputs)
    return map(required_input_sample_metadata(owner.graph)) do facts
        :acquisition_identity in facts ? facts : (facts..., :acquisition_identity)
    end
end

output_metadata_source_inputs(graph::PreparedCapturedGraph)=graph.output_metadata_sources
output_metadata_source_inputs(owner::Union{PreparedCpuProgressiveGraph,PreparedGpuProgressiveGraph,
    PreparedGpuReadoutGraph,PreparedCapturedPipeline,PreparedLatestHold,PreparedSynchronizedInputs})=
    output_metadata_source_inputs(owner.graph)
