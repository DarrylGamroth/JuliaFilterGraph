module CoupledSurfaceCUDA
using CUDA, Test
import FilterGraphAlgorithms as FGA

const Device = Base.get_extension(FGA, :FilterGraphAlgorithmsCUDAExt).CoupledSurface

@testset "Cooperative surface projection, threshold, hold and retry" begin
    basis = Float64[i == j for i in 1:4, j in 1:4]
    basis[1,4] = basis[4,1] = 2.0^-24
    args = (reshape(1:16,4,4), basis, [(1,2),(2,3)], 4, 2, 1)
    m = FGA.CoupledSurface.prepare(args...; max_sweeps=1)
    device = Device.prepare(args...; max_sweeps=1)
    prior = zeros(Float32, 16)
    u, previous = CuArray(prior), CuArray(prior)
    @test_throws ArgumentError Device.enqueue!(device, u, u, 2)
    @test_throws DimensionMismatch Device.enqueue!(device, u, CUDA.zeros(Float32, 15), 2)
    Device.enqueue!(device, u, previous, 2)
    CUDA.synchronize()
    graph = CUDA.instantiate(CUDA.capture(() -> Device.enqueue!(device, u, previous, 2)))
    GC.@preserve device u previous begin
        for (a, b, c) in ((1,0,1), (2,-2,0), (1,0,-1), (1,0,0))
            x = copy(prior)
            x[1], x[3], x[4] = a, b, c
            copyto!(u, x)
            info = FGA.CoupledSurface.solve!(m, x, prior)
            @test info.held == (b != 0)
            CUDA.launch(graph, CUDA.stream())
            @test isequal(Array(u), x)
            @test Array(device.info)[[3,4,6]] == [info.sweeps, info.held, info.checks]
        end
    end
end

@testset "Sparse batches, common endpoint and ordered overflow" begin
    n = 24
    basis = Float64[i == j for i in 1:n, j in 1:n]
    starts = vec([1+x+n*y for x in 0:8:16, y in 0:8:16])
    edges = [(a, a+1) for a in starts]
    push!(edges, (2,3))
    args = (reshape(1:n^2,n,n), basis, edges, 4, 2, 1)
    m = FGA.CoupledSurface.prepare(args...)
    device = Device.prepare(args...)
    prior = zeros(Float32, n^2)
    u, previous = CuArray(prior), CuArray(prior)
    for count in 9:-1:1, shared in (true, false)
        x = copy(prior)
        for a in starts[1:count]
            x[a], x[a+1] = 2, -2
        end
        x[3] = shared ? 2 : -2
        copyto!(u, x)
        info = FGA.CoupledSurface.solve!(m, x, prior)
        @test !info.held && info.sweeps >= 1
        Device.enqueue!(device, u, previous, 2)
        @test isequal(Array(u), x)
        @test Array(device.info)[[3,4,6]] == [info.sweeps, info.held, info.checks]
    end
end

@testset "Packed projection and general radii" begin
    n = 16
    grid = reshape(1:n^2, n, n)
    centre = grid[7,7]
    basis = [0.15^((i-j)^2) for i in 1:n, j in 1:n]
    args = (grid, basis, [(centre,centre+1), (centre+1,centre+2)], 4, 2, 1)
    prior = zeros(Float32, n^2)
    request = copy(prior)
    request[centre:centre+2] .= (2,-2,2)
    for radius in (0, 2, 3, 4, 5)
        model = FGA.CoupledSurface.prepare(args...; radius)
        @test (maximum(diff(model.offsets)) > 64) == (radius >= 4)
        expected = copy(request)
        info = FGA.CoupledSurface.solve!(model, expected, prior)
        @test !info.held && info.sweeps > 0
        device = Device.prepare(args...; radius)
        for packed in (true, false)
            u, previous = CuArray(request), CuArray(prior)
            Device.enqueue!(device, u, previous, 2; packed)
            @test isequal(Array(u), expected)
            @test Array(device.info)[[3,4,6]] == [info.sweeps, info.held, info.checks]
        end
    end
end

@testset "A correction moves the violation to a different edge" begin
    n = 24
    grid = reshape(1:n^2,n,n)
    basis = Float64[i == j for i in 1:n, j in 1:n]
    basis[1,4] = basis[4,1] = 2.0^-24
    z = zeros(Float32, n^2)
    for a in (1, grid[11,12], n^2-2), duplicate in (false,true), cap in (1,32)
        b, c = a+1, a+2
        edges = [(b,c), (a,b)]
        duplicate && push!(edges, (b,c))
        args = (grid,basis,edges,4,2,1)
        host = FGA.CoupledSurface.prepare(args...; max_sweeps=cap)
        full = FGA.CoupledSurface.prepare(args...; max_sweeps=cap, screen=nothing)
        gpu = Device.prepare(args...; max_sweeps=cap)
        u, prior = CuArray(z), CuArray(z)
        for value in (-0.5f0,-0.495f0,0f0), sign in (-1,1)
            request = copy(z)
            request[a], request[c] = 2sign, value*sign
            expected, screened = copy(request), copy(request)
            truth = FGA.CoupledSurface.solve!(full, expected, z)
            test = FGA.CoupledSurface.solve!(host, screened, z)
            @test isequal(screened, expected)
            @test (test.sweeps,test.held) == (truth.sweeps,truth.held)
            @test (test.checks > 0) == (value == -0.495f0)
            if value == -0.5f0
                @test test.sweeps == min(cap,2) && test.held == (cap == 1)
            end
            for recheck in (true,false)
                copyto!(u, request)
                Device.enqueue!(gpu, u, prior, 2; recheck)
                @test isequal(Array(u), expected)
                info = Array(gpu.info)
                @test info[[3,4,6]] == [truth.sweeps,truth.held,test.checks]
                if recheck && value == -0.5f0 && cap == 32 && !duplicate
                    @test info[2] == 1
                end
                @test isequal(Array(gpu.temp), host.temp)
                @test isequal(Array(gpu.surface), host.surface)
            end
        end
    end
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
    plan = Device.prepare(args...; fused_scan=true, max_sweeps=1)
    @test plan.fused_scan
    u, previous = CuArray(prior), CuArray(prior)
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
        copyto!(u, request)
        Device.enqueue!(plan, u, previous, 2)
        @test isequal(Array(u), expected)
        @test Array(plan.info)[[3,4,6]] == [info.sweeps, info.held, info.checks]
    end
end
end
