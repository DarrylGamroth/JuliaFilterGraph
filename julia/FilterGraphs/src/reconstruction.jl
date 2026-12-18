# A detector block carries a counted prefix and a column for each value. Bind
# all three edges together. Never infer a coordinate system from vector length.
function _block_projection(source)
    A = FilterGraphAlgorithms
    source === A.PyramidMeasurementBlockF32 && return A.PyramidRowReconstructorF32
    source === A.PyramidReadoutMeasurementBlockF32 && return A.PyramidReadoutReconstructorF32
    source === A.ShackHartmannMeasurementBlockF32 && return A.ShackHartmannRowReconstructorF32
    source === A.ShackHartmannReadoutMeasurementBlockF32 &&
        return A.ShackHartmannReadoutReconstructorF32
    source === A.ShackHartmannWeightedMeasurementBlockF32 && return nothing
    return missing
end

# An independent pyramid measurement commits the gain before projection.
# Fusing must never roll it back on a finite-input projection overflow.
# For n <= 2^20 sequential FP32 FMAs the worst-case rounding factor is
# (1 + 2^-24)^n < 1.07. Bound every partial absolute sum by 7/8 full scale.
function _bounded_projection(n, values)
    n <= 2^20 || return false
    isnothing(values) && return true
    length(values) % n == 0 || return false
    return all(i -> sum(abs ∘ Float64, @view(values[i:i+n-1])) <= 0.875,
        1:n:length(values))
end

function _select_reconstruction(spec, algorithms, fuse, bindings=Dict{Symbol,DataType}())
    A = FilterGraphAlgorithms
    for link in spec.links
        link.output.port === :measurements && link.input.port === Symbol("ordered-input") ||
            continue
        indices = _node_indices(spec)
        i, j = get(indices, link.output.node, 0), get(indices, link.input.node, 0)
        (iszero(i) || iszero(j)) && continue # ordinary topology diagnostics
        from, to = spec.nodes[i], spec.nodes[j]
        _resolve_algorithm(algorithms, to.label) === A.DenseVectorReconstructorF32 || continue
        source = _resolve_algorithm(algorithms, from.label)
        combined = _block_projection(source)
        ismissing(combined) && continue
        count(l -> l.input.node == to.name, spec.links) == 1 &&
            all(e -> e.node != to.name || e.port === :reconstructor, spec.inputs) ||
            throw(GraphConfigurationError("indexed projection needs one measurement source"))
        block = _prepare_node(source, from)
        values, columns, number = block.output_formats
        config = _prepare_configuration(A.DenseVectorReconstructorF32, to)
        pyramid = source in (A.PyramidMeasurementBlockF32, A.PyramidReadoutMeasurementBlockF32)
        basis = pyramid ? (A.PYRAMID_RECONSTRUCTION_PIXELS_V1, A.PWFS_RECONSTRUCTOR_V1) :
            (A.SHACK_HARTMANN_SLOPES_V1, A.SHWFS_RECONSTRUCTOR_V1)
        (config.input_schema, config.reconstructor_schema) == basis &&
            values.shape == (config.input_count,) ||
            throw(GraphConfigurationError("measurement basis or column count mismatch"))
        initial = config.initial_reconstructor
        if !isnothing(initial)
            initial isa AbstractVector ||
                throw(GraphConfigurationError("indexed coefficients require a row-major vector"))
            initial = _convert_graph_value(initial, Vector{Float32}, "indexed coefficients")
        end
        private = count(l -> l.output.node == from.name, spec.links) == 1 &&
            all(e -> e.node != from.name, spec.outputs)
        fixed = all(spec.inputs) do e
            e.node != to.name && (e.node != from.name ||
                first(_external_input_port(block, e)) === :data)
        end
        # Keep the two owners when a worker needs explicit indexed inputs, a
        # diagnostic observes the block, or readout cannot bind a parameter.
        direct = fuse && private && j == i + 1 && !isnothing(combined) &&
            isempty(to.properties) && config.coefficient_storage == "fp32" &&
            fixed && (!pyramid || _bounded_projection(config.input_count, initial))
        selected = direct ? combined : A.IncrementalDenseReconstructorF32
        # Only this validated pair may use its private execution declaration.
        # Never add the selected label to the caller's registry.
        bindings[to.name] = selected
        fields = Dict{String,Any}(
            "reconstructed_count" => config.output_count,
            "initial_reconstructor" => initial,
            "reconstructed_schema" => config.output_schema,
        )
        if direct
            for (key, value) in from.configuration
                key in ("measurements_schema", "column_indices_schema",
                    "measurement_count_schema") || (fields[key] = value)
            end
        else
            merge!(fields, Dict(
                "measurement_count" => config.input_count,
                "measurement_block_capacity" => only(values.shape),
                "blocks_per_sample" => Int(first(values.rate)),
                "measurements_schema" => values.schema,
                "column_indices_schema" => columns.schema,
                "measurement_count_schema" => number.schema,
                "reconstructor_schema" => config.reconstructor_schema,
                "coefficient_storage" => config.coefficient_storage,
            ))
        end
        nodes = copy(spec.nodes)
        nodes[j] = NodeSpec(to.name, A.algorithm_label(selected), fields, to.properties)
        direct && deleteat!(nodes, i)
        function input(e)
            direct && e.node == from.name || return e
            port = only(block.input_names)
            e.port in (nothing, port) ||
                throw(GraphConfigurationError("invalid measurement block input"))
            return Endpoint(to.name, port, e.external_name)
        end
        function output(e, external=false)
            e.node == to.name || return e
            e.port in (nothing, :output) ||
                throw(GraphConfigurationError("invalid dense projection output"))
            name = external ? something(e.external_name, :output) : nothing
            return Endpoint(to.name, :reconstructed, name)
        end
        links = LinkSpec[LinkSpec(output(l.output), input(l.input)) for l in spec.links
            if l != link]
        if !direct
            for port in (:measurements, :columns, :count)
                push!(links, LinkSpec(Endpoint(from.name, port), Endpoint(to.name, port)))
            end
        end
        lowered = GraphSpec(nodes, links, map(input, spec.inputs),
            [output(e, true) for e in spec.outputs], spec.cpu_execution)
        return _select_reconstruction(lowered, algorithms, fuse, bindings)
    end
    return spec, bindings
end
