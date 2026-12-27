@testset "Flat and background storage follow independent parameter lifetimes" begin
    api = FilterGraphPipeWire
    for transposed in (false, true)
        source = row_major_calibration_graph(; image_size=(2, 3), consumer=:none)
        graph = transposed ? prepare_row_major_calibration(source) : source
        node = PipeWireNode(graph; connect=false)
        owner = node.owner
        adopt!() = api._adopt_pending_parameters!(owner)
        active() = only((@atomic :acquire owner.control_snapshot).plans)
        planes() = transposed ? active().canonical : active()
        try
            @test Set(keys(owner.parameter_storage)) == Set((:flat, :background))
            initial = active()
            flat = Float32[1 2 3; -4 5 6]
            background = Float32[6 5 4; 3 2 1]
            token = api.retain_parameters!(node)
            bad = copy(background)
            bad[end] = NaN32
            @test_throws ArgumentError replace_parameters!(node, :flat => flat, :background => bad)
            @test active() === initial && !adopt!()
            @test_throws DimensionMismatch replace_parameters!(node, :flat => permutedims(flat))
            for i in 1:4
                values = flat .* i
                wire = vec(permutedims(values))
                GC.@preserve wire begin
                    loan = api.RowMajorBorrowedArray{Float32,2,false}(pointer(wire), (2, 3), 6)
                    replace_parameters!(node, :flat => loan, :background => background)
                end
                fill!(wire, 100f0)
                @test active() === initial
                @test adopt!()
                @test planes().flat == values
                @test planes().background == background
                for name in (:flat, :background)
                    slot = owner.parameter_storage[name]
                    @test getfield(planes(), name) === (transposed ? slot.first.canonical : slot.first)
                    @test isnothing(slot.second)
                    if transposed
                        @test getfield(active().transposed, name) === slot.first.transposed
                        @test slot.first.transposed == permutedims(slot.first.canonical)
                    end
                end
                output = zeros(Float32, 2, 3)
                FilterGraphAlgorithms._process_pixel_calibration!(output, planes(), fill(UInt16(7), 2, 3))
                @test output == values .* (7 .- background)
                @test_throws InvalidStateException replace_parameters!(node, :background => background)
                api.rollback_parameters!(node, token)
                @test adopt!() && active() === initial
                token = api.retain_parameters!(node)
            end
            unchanged = planes().background
            replace_parameters!(node, :flat => flat)
            @test adopt!() && planes().background === unchanged
            @test planes().flat == flat
        finally
            close(node)
        end
    end
end

@testset "A renamed reference vector reuses private storage" begin
    graph = prepare_graph_text("""
    filter.graph = {
        nodes = [
            { type = ndarray name = residual label = scc-pixel-residual-f32
              config = { pixel_count = 6 mask = [ true false true true false true ]
                         initial_reference_image = null minimum_valid_fraction = 0.5 } }
        ]
        links = []
        inputs = [ "residual:difference" "residual:difference-validity"
                   "residual:pair-status" { name = baseline endpoint = "residual:reference-image" }
                   "residual:mask" ]
        outputs = [ "residual:selected-residuals" "residual:selected-validity"
                    "residual:valid-fraction" ]
    }
    """; algorithms=FilterGraphAlgorithms.algorithms())
    node = PipeWireNode(graph; connect=false)
    try
        @test collect(keys(node.owner.parameter_storage)) == [:baseline]
        storage = node.owner.parameter_storage[:baseline]
        original = only(graph.nodes).prepared.plan
        for i in 1:4
            values = Float32[1, 2, 3, -4, 5, 6] .* i
            previous = only(graph.nodes).prepared.plan
            invalid = copy(values)
            invalid[end] = -Inf32
            @test_throws ArgumentError replace_parameters!(node, :baseline => invalid)
            @test only(graph.nodes).prepared.plan === previous
            replace_parameters!(node, :baseline => values)
            @test FilterGraphPipeWire._adopt_pending_parameters!(node.owner)
            plan = only(graph.nodes).prepared.plan
            @test plan.reference_image === (isodd(i) ? storage.first : storage.second)
            @test plan.reference_image == values
            @test plan.selected_indices === original.selected_indices
            @test all(iszero, original.reference_image)
        end
    finally
        close(node)
    end
end
