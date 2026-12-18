"""
    ExecutionStrategy

Choose storage at graph preparation. `FilterGraphs.Auto` permits qualified
fusion and reuse of private intermediates. On CPU, a private Shack–Hartmann
centroid output feeding only a full-frame reconstructor stores X/Y pairs
together while retaining logical `[subaperture, axis]` indexing. A tap or
additional reader preserves ordinary storage. `FilterGraphs.Materialized` keeps
the ordinary node buffers and bypasses optional cross-node fusion. Public
ports, numerical order, failure handling and feedback are unchanged.
For a progressive measurement link, preparation selects a private row or
readout projection when eligible. `Materialized` binds the matching measurement,
column and count ports to an incremental projection instead. Inspect the
prepared nodes for this choice. The strategy follows the prepared graph or
composition into device capture.
"""
@enum ExecutionStrategy::UInt8 Auto Materialized

"""
    execution_plan(owner)

Return `(strategy, fused_nodes)` for the primary schedule. On CPU the names
identify a private prefix. A different input layout or an edited selection
can still require the ordinary implementation. On GPU they identify the
adapters replaced by the primary fusion pass. Alternate host input replays,
storage aliases and validation reuse are outside this list. Query outside
the processing loop.
"""
function execution_plan end

# Compare the adapters before and after the optional fusion pass. Keep this
# separate from validation reuse and from the original declaration order.
function _fused_nodes(nodes, before, after)
    return Tuple(nodes[i].name for i in eachindex(nodes) if before[i] !== after[i])
end

# A serial CPU prefix names precisely the nodes handled together. A generic
# process tuple for the shared stage only reuses validation facts.
_fused_nodes(nodes, ::Union{Nothing,Tuple}) = ()
_fused_nodes(nodes, ::Union{Val{:centroid},Val{:windows}}) = (nodes[1].name, nodes[2].name)
_fused_nodes(nodes, ::Base.RefValue{Int}) = ntuple(i -> nodes[i].name, 4)
