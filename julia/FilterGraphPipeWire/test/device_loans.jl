# Run separately with PipeWireAO linked to its CPU driver double.
using FilterGraphAlgorithms, FilterGraphPipeWire, FilterGraphs, PipeWireAO, Test, ForwardDiff

include("data/support/prepare_graph_text.jl")
include("data/support/native_callback.jl")
include("captured_graph.jl")
include("rdma.jl")
include("rdma_captured.jl")
include("composition.jl")
include("rdma_readout.jl")
include("rdma_reconstructor.jl")
include("rdma_composition.jl")
