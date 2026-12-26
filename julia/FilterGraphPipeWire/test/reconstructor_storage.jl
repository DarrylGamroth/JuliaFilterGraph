import LinearAlgebra

function storage_graph(; storage="fp32", rows=3, cols=5)
    return prepare_graph_text("""
    filter.graph = {
        nodes = [
            { type = ndarray name = project label = dense-vector-reconstructor-f32
              config = { input_count = $cols output_count = $rows
                         initial_reconstructor = null coefficient_storage = "$storage"
                         input_schema = test.slopes/1 output_schema = test.error/1
                         reconstructor_schema = test.matrix/1 } }
        ]
        links = []
        inputs = [ "project:ordered-input" { name = matrix endpoint = "project:reconstructor" } ]
        outputs = [ "project:output" ]
    }
    """; algorithms=FilterGraphAlgorithms.algorithms())
end

@testset "Reusable reconstructor storage follows live parameter routes" begin
    api = FilterGraphPipeWire
    for (storage, live, deferred) in (("fp32", false, false), ("fp16", true, false),
            ("structured-fp32", true, false), ("fp32", true, true))
        node = PipeWireNode(storage_graph(; storage); parameter_ports=live,
            defer_first_input=deferred, connect=false)
        try
            @test isempty(node.owner.parameter_storage)
        finally
            close(node)
        end
    end
    graph = storage_graph()
    initial = only(graph.nodes).prepared.plan.matrix
    node = PipeWireNode(graph; connect=false)
    owner = node.owner
    active() = only((@atomic :acquire owner.control_snapshot).plans).matrix
    adopt!() = api._adopt_pending_parameters!(owner)
    update!(m) = replace_parameters!(node, :matrix => m)
    try
        spare = owner.parameter_storage[:matrix].first
        @test size(spare) == size(initial)
        @test !Base.mightalias(spare, initial)
        @test_throws DimensionMismatch update!(zeros(Float32, 5, 3))
        @test_throws ArgumentError update!(zeros(Float64, 3, 5))
        @test_throws ArgumentError update!(spare)
        @test_throws ArgumentError update!(view(spare, :, :))
        @test !adopt!()
        @test active() === initial
        saved = api.retain_parameters!(node)
        a = reshape(Float32.(1:15), 3, 5)
        b = a .+ 50
        c = a .+ 100
        @test update!(a) === node
        @test active() === initial && all(iszero, initial)
        @test_throws InvalidStateException update!(b)
        @test adopt!()
        @test active() === spare && spare == a
        @test_throws InvalidStateException update!(b)
        @test isnothing(owner.parameter_storage[:matrix].second)
        @test api.rollback_parameters!(node, saved) === node
        @test adopt!()
        @test active() === initial
        failed = copy(b)
        failed[end] = NaN32
        @test_throws ArgumentError update!(failed)
        @test active() === initial && all(iszero, initial)
        @test !adopt!()
        @test update!(b) === node && adopt!()
        @test active() === spare && spare == b
        saved = api.retain_parameters!(node)
        @test update!(c) === node && adopt!()
        next = active()
        @test next !== spare && next == c && spare == b
        @test_throws InvalidStateException update!(a)
        @test active() === next && next == c && spare == b
        @test api.rollback_parameters!(node, saved) === node && adopt!()
        @test active() === spare && spare == b
        @test update!(a) === node && adopt!()
        @test active() === next && next == a
        @test update!(c) === node && adopt!()
        @test active() === spare && spare == c
        @test all(iszero, initial)
    finally
        close(node)
    end
end

@testset "Reconstructor storage preserves compact local updates and packed rows" begin
    api = FilterGraphPipeWire
    graph = storage_graph(; rows=3, cols=3)
    node = PipeWireNode(graph; connect=false)
    try
        diagonal = LinearAlgebra.Diagonal(Float32[2, 3, 4])
        replace_parameters!(node, :matrix => diagonal)
        @test api._adopt_pending_parameters!(node.owner)
        @test only(graph.nodes).prepared.plan.matrix isa LinearAlgebra.Diagonal
        @test only(graph.nodes).prepared.plan.matrix == diagonal
    finally
        close(node)
    end
    graph = storage_graph(; rows=130, cols=256)
    node = PipeWireNode(graph; connect=false)
    try
        partial = zeros(Float32, 130, 256)
        partial[2, :] .= 2
        dense = fill(3.0f0, 130, 256)
        for m in (partial, dense, dense)
            replace_parameters!(node, :matrix => m)
            @test api._adopt_pending_parameters!(node.owner)
            plan = only(graph.nodes).prepared.plan
            @test plan.matrix == m
            @test (plan.execution !== nothing) == (m === partial)
        end
        @test only(graph.nodes).prepared.plan.matrix === node.owner.parameter_storage[:matrix].first
    finally
        close(node)
    end
end

@testset "Resident plans alternate by identity with one-use acknowledgements" begin
    api = FilterGraphPipeWire
    node = PipeWireNode(storage_graph(); connect=false)
    other = PipeWireNode(storage_graph(); connect=false)
    adopt!() = api._adopt_pending_parameters!(node.owner)
    status() = api.parameter_status(node, :project)
    current() = only((@atomic :acquire node.owner.control_snapshot).plans).matrix
    try
        replace_parameters!(node, :matrix => fill(1f0, 3, 5))
        @test adopt!()
        a = current()
        token = api.retain_parameters!(node)
        @test_throws InvalidStateException api.switch_parameters!(node, token)
        replace_parameters!(node, :matrix => fill(2f0, 3, 5))
        @test_throws InvalidStateException api.switch_parameters!(node, token)
        @test adopt!()
        b = current()
        @test a !== b
        @test_throws InvalidStateException api.switch_parameters!(other, token)
        for generation in 3:102
            old = token
            token = api.switch_parameters!(node, old)
            @test status().active_parameter_sequence == generation - 1
            @test status().requested_parameter_sequence == generation
            @test_throws InvalidStateException api.switch_parameters!(node, token)
            @test_throws InvalidStateException api.rollback_parameters!(node, old)
            @test adopt!() && !adopt!()
            @test status().active_parameter_sequence == generation
            @test current() === (isodd(generation) ? a : b)
            @test_throws InvalidStateException api.switch_parameters!(node, old)
            @test_throws InvalidStateException replace_parameters!(node, :matrix => zeros(Float32, 3, 5))
        end
        @test api.rollback_parameters!(node, token) === node && adopt!()
        @test current() === a && all(==(1f0), a) && all(==(2f0), b)
        @test_throws InvalidStateException api.switch_parameters!(node, token)
        replace_parameters!(node, :matrix => fill(3f0, 3, 5))
        @test adopt!() && current() === b
    finally
        close(node)
        close(other)
    end
end

@testset "Triple buffering preserves A through failed and successful uploads" begin
    api = FilterGraphPipeWire
    node = PipeWireNode(storage_graph(); connect=false)
    adopt!() = api._adopt_pending_parameters!(node.owner)
    current() = only((@atomic :acquire node.owner.control_snapshot).plans).matrix
    status() = api.parameter_status(node, :project)
    update!(x) = replace_parameters!(node, :matrix => fill(x, 3, 5))
    try
        startup = current()
        @test_throws ArgumentError api.retain_parameters!(node; parameter_buffers=4)
        @test update!(1f0) === node && adopt!()
        a = current()
        token = api.retain_parameters!(node; parameter_buffers=3)
        @test update!(2f0) === node && adopt!()
        b = current()
        storage = node.owner.parameter_storage[:matrix]
        @test isnothing(storage.third)
        @test_throws ArgumentError update!(NaN32)
        c = storage.third
        @test c !== a && c !== b && !isnothing(c)
        @test !adopt!() && current() === b
        @test status().requested_parameter_sequence == 2
        @test all(==(1f0), a) && all(==(2f0), b)
        for i in 3:102
            @test update!(Float32(i)) === node
            @test_throws InvalidStateException api.rollback_parameters!(node, token)
            @test status().active_parameter_sequence == i - 1
            @test status().requested_parameter_sequence == i
            @test adopt!() && !adopt!()
            @test current() === (isodd(i) ? c : b)
            @test all(==(Float32(i)), current()) && all(==(1f0), a)
        end
        old = token
        token = api.switch_parameters!(node, token)
        @test adopt!() && current() === a
        @test_throws InvalidStateException api.rollback_parameters!(node, old)
        @test update!(103f0) === node && adopt!() && current() === c
        @test all(==(102f0), b)
        @test api.rollback_parameters!(node, token) === node && adopt!()
        @test current() === b && status().active_parameter_sequence == 105
        @test all(iszero, startup)
        @test_throws InvalidStateException api.rollback_parameters!(node, token)
    finally
        close(node)
    end
end

@testset "Triple rollback restores all nodes updated since retention" begin
    api = FilterGraphPipeWire
    graph = prepare_graph_text("""
    filter.graph = {
        nodes = [
            { type = ndarray name = left label = dense-vector-reconstructor-f32
              config = { input_count = 5 output_count = 3 initial_reconstructor = null
                         input_schema = test.slopes/1 output_schema = test.error/1
                         reconstructor_schema = test.matrix/1 } }
            { type = ndarray name = right label = dense-vector-reconstructor-f32
              config = { input_count = 3 output_count = 2 initial_reconstructor = null
                         input_schema = test.error/1 output_schema = test.result/1
                         reconstructor_schema = test.matrix/1 } }
        ]
        links = [ { output = "left:output" input = "right:ordered-input" } ]
        inputs = [ "left:ordered-input" { name = a endpoint = "left:reconstructor" }
                   { name = b endpoint = "right:reconstructor" } ]
        outputs = [ "right:output" ]
    }
    """; algorithms=FilterGraphAlgorithms.algorithms())
    node = PipeWireNode(graph; connect=false)
    plans() = map(n -> n.prepared.plan.matrix, graph.nodes)
    try
        original = plans()
        token = api.retain_parameters!(node; parameter_buffers=3)
        for update in (:a => fill(2f0, 3, 5), :b => fill(3f0, 2, 3))
            replace_parameters!(node, update)
            @test api._adopt_pending_parameters!(node.owner)
        end
        changed = plans()
        @test changed != original
        token = api.switch_parameters!(node, token)
        @test api._adopt_pending_parameters!(node.owner)
        @test plans() === original
        for name in (:left, :right)
            @test api.parameter_status(node, name).active_parameter_sequence == 2
        end
        api.rollback_parameters!(node, token)
        @test api._adopt_pending_parameters!(node.owner)
        @test plans() === changed
    finally
        close(node)
    end
end

@testset "Parameter layout is independent of data port layout" begin
    api = FilterGraphPipeWire
    graph = storage_graph()
    layouts = (; matrix=ColumnMajorLayout())
    row = RowMajorLayout()
    @test_throws ArgumentError PipeWireNode(graph; connect=false, parameter_layouts=(; typo=row))
    @test_throws ArgumentError PipeWireNode(graph; connect=false, parameter_layouts=layouts,
        parameter_ports=false)
    @test_throws ArgumentError PipeWireNode(graph; connect=false, parameter_layouts=(; matrix=:row))
    node = PipeWireNode(graph; connect=false, boundary_layout=row, parameter_layouts=layouts)
    try
        ports = api._graph_ports(graph, nothing; boundary_layout=row, parameter_layouts=layouts)
        @test only(filter(p -> p.parameter, ports)).format.layout == NdArray.COLUMN_MAJOR
        @test all(p -> p.parameter || p.format.layout == NdArray.ROW_MAJOR, ports)
        @test node.owner.parameter_bindings.matrix isa api.PortBinding{Float32,2,ColumnMajorLayout}
        @test only(node.owner.input_bindings) isa api.PortBinding{Float32,1,RowMajorLayout}
    finally
        close(node)
    end
end
