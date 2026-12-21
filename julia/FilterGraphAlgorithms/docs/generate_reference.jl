module AlgorithmReference

import FilterGraphAlgorithms as FGA
import TOML

const destination = joinpath(@__DIR__, "algorithm-reference.md")
const introduction = """
# Algorithm configuration and ports

Every entry describes one declaration. Follow the source link for the scientific
contract and preparation checks. The prepared instance determines dimensions
and schema IDs that depend on geometry, calibration or the model. A catalog
entry alone does not establish backend or transport support.

Fields marked **required** have no default. A construction field is supplied
when creating the node. A rebuild field affects graph construction. Neither
is a streaming update. Parameter inputs carry sparse updates separately from
sample inputs. Runtime properties are listed independently of parameters.

Ports appear in declaration order. Metadata names the source input where one
is declared. Conditional outputs may be absent on a successful step, for
example while assembling a frame. Check processing status and publication
before reading a buffer. A failed call may already have written diagnostics.
A published validity flag can also indicate an unusable measurement.

Regenerate with `julia --project=. docs/generate_reference.jl` from FilterGraphAlgorithms.
Pass `--check` to verify this file.

"""

function sources()
    paths = Dict{String,String}()
    for (dir, _, files) in walkdir(joinpath(@__DIR__, "..", "src"))
        for file in files
            endswith(file, ".jl") || continue
            path = joinpath(dir, file)
            source = read(path, String)
            # The detector declarations generate both pixel types from one definition.
            for m in eachmatch(r"declaration = Symbol\(:(\w+), suffix\)", source)
                for suffix in ("F32", "U16")
                    paths[m[1] * suffix] = relpath(path, @__DIR__)
                end
            end
            for m in eachmatch(r"^@algorithm (\w+) begin"m, source)
                paths[m[1]] = relpath(path, @__DIR__)
            end
        end
    end
    return paths
end

function describe(io, entry, paths)
    name = string(nameof(entry.declaration))
    properties = entry.property_policy isa FGA.RuntimeDeclaredProperties ? "yes" : "no"
    println(io, "\n## ", entry.label, "\n")
    println(io, "[`$name`](", paths[name], ") · `", nameof(entry.configuration_type),
        "` · Runtime properties — ", properties, "\n")
    println(io, "| Field | Default | Update |\n|---|---|---|")
    for field in entry.configuration
        policy = field.update isa FGA.GraphRebuildConfiguration ? "rebuild" : "construction"
        value = isnothing(field.default) ? "**required**" : "`$(repr(something(field.default)))`"
        println(io, "| `", field.name, "` | $value | $policy |")
    end
    println(io, "\n| Port | Role | Element | Metadata | Conditional |\n|---|---|---|---|---|")
    for port in entry.ports
        role = port.direction isa FGA.InputPort ? "input" : "output"
        if port.role isa FGA.SparseParameter
            role = "parameter " * role
        end
        source = something(port.metadata_source, "—")
        conditional = port.conditional ? "yes" : "no"
        println(io, "| `", port.name, "` | $role | ", port.element_type,
            " | $source | $conditional |")
    end
end

function render()
    io = IOBuffer()
    paths = sources()
    print(io, introduction)
    entries = sort!(collect(FGA.algorithm_catalog()); by=entry -> entry.label)
    families = TOML.parsefile(joinpath(@__DIR__, "algorithm-families.toml"))["family"]
    labels = [label for family in families for label in family["labels"]]
    sort!(labels) == [entry.label for entry in entries] ||
        error("Each catalog label must appear in exactly one algorithm family")
    for (i, family) in enumerate(families)
        i > 1 && println(io)
        println(io, "### ", family["name"], "\n")
        println(io, family["guide"], "\n")
        for label in family["labels"]
            println(io, "- [", label, "](#", label, ")")
        end
    end
    for entry in entries
        describe(io, entry, paths)
    end
    return String(take!(io))
end

if abspath(PROGRAM_FILE) == @__FILE__
    if ARGS == ["--check"]
        read(destination, String) == render() || error("Regenerate the algorithm reference")
    elseif isempty(ARGS)
        write(destination, render())
    else
        error("Expected no arguments or --check")
    end
end

end
