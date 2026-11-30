using CUDA, KernelAbstractions

CUDA.functional() || error("CUDA hardware is required for CUDA modal LQG tests")
CUDA.allowscalar(false)

include("modal_lqg.jl")

run_modal_lqg_device_tests(CUDA.device(), CUDA.CuArray, CUDA.zeros, CUDA.synchronize,
    f -> begin
        executable = CUDA.instantiate(CUDA.capture(f))
        () -> CUDA.launch(executable)
    end)
