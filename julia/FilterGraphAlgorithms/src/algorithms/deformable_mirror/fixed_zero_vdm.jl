struct _FixedZeroVdm <: AbstractAlgorithmPlan
    active::Vector{Int}
    physical_count::Int
end

function _fixed_zero_vdm(config)
    n = config.physical_count
    fixed = config.fixed_sites
    n > length(fixed) && allunique(fixed) && all(i -> 1 <= i <= n, fixed) ||
        throw(ArgumentError("invalid fixed-site partition"))
    return _FixedZeroVdm(setdiff(1:n, fixed), n)
end

function _expand_fixed_zero!(command, plan, active)
    length(command) == plan.physical_count && length(active) == length(plan.active) ||
        throw(DimensionMismatch("VDM partition size"))
    Base.require_one_based_indexing(command, active)
    fill!(command, zero(eltype(command)))
    for (i, site) in enumerate(plan.active)
        command[site] = active[i]
    end
    return nothing
end

"""Scatter active VDM commands in physical order and zero fixed mirror sites."""
@algorithm FixedZeroVdmToPdmF32 begin
    label = "fixed-zero-vdm-to-pdm-f32"

    """Use one-based fixed physical channel numbers. Input and output carry the same units."""
    @configuration FixedZeroVdmToPdmF32Configuration begin
        physical_count::Int => graph_rebuild
        fixed_sites::Vector{Int} => graph_rebuild
        input_schema::String => graph_rebuild
        output_schema::String => graph_rebuild
    end

    ports(configuration) = (
        input(:active, Float32, (configuration.physical_count - length(configuration.fixed_sites),),
            configuration.input_schema),
        output(:demanded, Float32, (configuration.physical_count,), configuration.output_schema;
            metadata_from=:active),
    )
    prepare(configuration) = _fixed_zero_vdm(configuration)
    process!(plan) = _expand_fixed_zero!(demanded, plan, active)
end
