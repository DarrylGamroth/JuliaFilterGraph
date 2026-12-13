using Pkg
using TOML

Pkg.setprotocol!(domain="github.com", protocol="https")
Pkg.Registry.add("General")
Pkg.Registry.add(Pkg.RegistrySpec(url="https://github.com/DarrylGamroth/PackageRegistry.git"))

project_file = Base.active_project()
project = TOML.parsefile(project_file)
dependencies = project["deps"]
sources = get!(Dict{String,Any}, project, "sources")
repository = normpath(joinpath(@__DIR__, "..", ".."))
for package in ("FilterGraphAlgorithms", "FilterGraphs", "FilterGraphPipeWire")
    if haskey(dependencies, package)
        sources[package] = Dict("path" => joinpath(repository, "julia", package))
    end
end

# Discard the source override left by earlier runs of this script.
delete!(sources, "AdaptiveOpticsCalibration")
open(io -> TOML.print(io, project), project_file, "w")
Pkg.instantiate()

aoc = Pkg.dependencies()[Base.UUID("3c8b5851-926e-4ebb-af30-f8544b98d45f")]
@assert aoc.is_tracking_registry "CPU tests require registered AdaptiveOpticsCalibration"
@info "Resolved AdaptiveOpticsCalibration" version=aoc.version tree=aoc.tree_hash
