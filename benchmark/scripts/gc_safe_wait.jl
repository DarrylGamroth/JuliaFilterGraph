# Blocking monitor waits must permit collection while other threads enter Julia.
# The PipeWire deployment scripts require Julia 1.13 and Unix hosts.
Sys.isunix() || error("GC-safe PipeWire monitor waits require Unix")

function gc_safe_systemsleep(seconds::Real)
    microseconds = round(Cuint, seconds * 1e6)
    return @ccall gc_safe=true usleep(microseconds::Cuint)::Cint
end

# Parent harnesses create regular stop files. Validate the path once, then use
# public ispath(::String), which avoids isfile's allocated stat buffer per poll.
function validate_stop_marker(path::AbstractString)
    marker = String(path)
    isdir(marker) && throw(ArgumentError("stop marker must not be a directory: $marker"))
    return marker
end
