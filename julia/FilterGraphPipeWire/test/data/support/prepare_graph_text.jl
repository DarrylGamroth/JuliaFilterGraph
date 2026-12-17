function prepare_graph_text(text; algorithms)
    return mktemp() do path, io
        write(io, text)
        flush(io)
        return prepare_graph(path; algorithms)
    end
end
