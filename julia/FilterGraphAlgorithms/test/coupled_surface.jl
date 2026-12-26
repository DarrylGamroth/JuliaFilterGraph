module CoupledSurfaceTests

using Test
import FilterGraphAlgorithms as FGA

const Surface = FGA.CoupledSurface

function model(; tail=2.0^-24, screen=2, max_sweeps=32)
    basis = Float64[i == j for i in 1:4, j in 1:4]
    basis[1,4] = basis[4,1] = tail
    return Surface.prepare(reshape(1:16,4,4), basis, [(1,2),(2,3)], 4, 2, 1;
        screen, max_sweeps)
end

@testset "Coupled influence, decision bound and ordered projection" begin
    m = model()
    @test m.narrow == 2 && m.width == 3
    @test model(tail=0.1).narrow == 3
    full = model(screen=nothing)
    prior = zeros(Float32, 16)
    x = similar(prior)
    for tail in (-1,0,1)
        fill!(x, 0)
        x[1], x[4] = 1, tail
        y = copy(x)
        info = Surface.solve!(m, x, prior)
        exact = Surface.solve!(full, y, prior)
        @test info.checks == 1 && exact.checks == 0
        @test info.sweeps == exact.sweeps == (tail > 0)
        @test !info.held && !exact.held && isequal(x, y)
    end
    fill!(x, 0)
    x[1], x[3] = 2, -2
    y = copy(x)
    @test Surface.solve!(model(max_sweeps=1), x, prior).held
    @test x == prior
    @test !Surface.solve!(m, y, prior).held
    @test_throws ArgumentError Surface.solve!(m, x, x)
    @test_throws DimensionMismatch Surface.solve!(m, x[1:end-1], prior)
    x[3] = NaN32
    before = copy(x)
    @test_throws ArgumentError Surface.solve!(m, x, prior)
    @test isequal(before, x)
end


@testset "Fused screen, warp boundary, last row and full retry" begin
    n = 64
    grid = reshape(1:n^2, n, n)
    basis = Float64[i == j for i in 1:n, j in 1:n]
    basis[1,4] = basis[4,1] = 2.0^-24
    edges = [(1,2), (32,33), (32,32+n), (n^2-1,n^2)]
    args = (grid, basis, edges, 4, 2, 1)
    full = FGA.CoupledSurface.prepare(args...; screen=nothing, max_sweeps=1)
    screened = FGA.CoupledSurface.prepare(args...; max_sweeps=1)
    prior = zeros(Float32, n^2)
    plan = Surface.prepare(args...; fused_scan=true, max_sweeps=1)
    @test plan.fused_scan
    for other in (reverse(edges), [edges; edges[end:end]])
        @test !Surface.prepare(grid, basis, other, 4, 2, 1; fused_scan=true).fused_scan
    end
    @test !Surface.prepare(args...; fused_scan=true, screen=nothing).fused_scan
    for (a, b, x, y) in ((1,4,1,-1), (32,33,2,-2), (32,32+n,2,-2),
            (n^2-1,n^2,2,-2), (1,4,1,1), (1,2,0,0))
        request = copy(prior)
        request[a], request[b] = x, y
        expected = copy(request)
        FGA.CoupledSurface.solve!(full, expected, prior)
        checked = copy(request)
        info = FGA.CoupledSurface.solve!(screened, checked, prior)
        @test isequal(checked, expected)
        @test info.checks == (x == 1)
        @test Surface.solve!(plan, request, prior) == info
        @test isequal(request, expected)
    end
end
end
