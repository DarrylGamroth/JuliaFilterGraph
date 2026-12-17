"""
    RDMAExecution(execute, input_formats, output_formats)

Prepare an FD-only device execution from named tuples of negotiated graph
formats. Call the result with a PipeWireAO RDMA pool and named input and output
FilterBuffers after peer completion. The prepared callable receives a
borrowed CUDA stream handle followed by device addresses under the same names and must return a publication decision. Bind
only device implementations that support these shapes, layouts and schemas.
"""
struct RDMAExecution{I,O,F,S,A}
    execute::F
    sizes::S
    alignments::A
end

function RDMAExecution(execute, inputs::NamedTuple, outputs::NamedTuple)
    isempty(inputs) && throw(ArgumentError("RDMA requires inputs"))
    isempty(outputs) && throw(ArgumentError("RDMA requires outputs"))
    formats = (values(inputs)..., values(outputs)...)
    sizes = map(format -> PortBinding(format).bytes, formats)
    alignments = map(format -> Base.datatype_alignment(format.element_type), formats)
    return RDMAExecution{keys(inputs),keys(outputs),typeof(execute),typeof(sizes),
        typeof(alignments)}(execute, sizes, alignments)
end

function (plan::RDMAExecution{I,O})(pool, inputs::NamedTuple{I}, outputs::NamedTuple{O};
        peer_complete::Bool) where {I,O}
    return PipeWireAO.with_rdma_frame(pool, values(inputs), values(outputs),
            plan.sizes, plan.alignments; peer_complete) do stream, sources, targets
        plan.execute(stream, NamedTuple{I}(sources), NamedTuple{O}(targets))
    end
end
