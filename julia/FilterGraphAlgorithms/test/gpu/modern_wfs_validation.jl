module ModernWfsValidationTests

using FilterGraphAlgorithms, FilterGraphs, Test

function prepare_graph_text(text; algorithms)
    return mktemp() do path, io
        write(io, text)
        flush(io)
        return prepare_graph(path; algorithms)
    end
end

function pyramid_graph(; calibration=:none, overflow=false)
    flat = calibration === :overflow ? "[3.4028235e38 1 1 1]" : "null"
    calibrate = calibration === :none ? "" : """
        { type = ndarray name = calibrate label = pixel-calibration-u16-f32
          config = { image_size = [2 2] initial_flat = $flat initial_background = null } }
        """
    link = calibration === :none ? "" :
        """{ output = "calibrate:calibrated" input = "measure:image" }"""
    image_inputs = calibration === :none ? "\"measure:image\"" :
        "\"calibrate:raw\" \"calibrate:flat\" \"calibrate:background\""
    coefficient = overflow ? "3.4028235e38" : "0.25"
    return prepare_graph_text("""
        filter.graph = {
            nodes = [ $calibrate
                { type = ndarray name = measure label = pyramid-image-f32
                  config = { image_size = [2 2] pupil_size = [1 1]
                      pupil_origins = [ [0 0] [1 0] [1 1] [0 1] ]
                      normalization_policy = mean-valid-flux incidence_flux = 0.0
                      i4q_support = [true] initial_optical_gain = null
                      initial_reference_signal = [-2 -1] } }
                { type = ndarray name = reconstruct label = dense-vector-reconstructor-f32
                  config = { output_count = 1 input_count = 2
                      input_schema = pipewireao/pyramid-i4q-signal-f32/1
                      reconstructor_schema = pipewireao/pyramid-i4q-reconstructor-f32/1
                      initial_reconstructor = [$coefficient 0.5]
                      output_schema = pipewireao/controller-residual-error-f32/1 } }
            ]
            links = [ $link { output = "measure:signal" input = "reconstruct:ordered-input" } ]
            inputs = [ $image_inputs "measure:pupil-origins" "measure:i4q-support"
                "measure:reference-signal" "measure:optical-gain" "reconstruct:reconstructor" ]
            outputs = [ "reconstruct:output" "measure:signal" "measure:normalization-divisor" ]
        }
        """; algorithms=(PixelCalibrationU16F32, PyramidImageF32, DenseVectorReconstructorF32))
end

function shack_graph(; overflow=false)
    coefficient = overflow ? "3.4028235e38" : "0.25"
    return prepare_graph_text("""
        filter.graph = {
            nodes = [
                { type = ndarray name = measure label = shack-hartmann-image-f32
                  config = { image_size = [2 2] subaperture_size = [2 2] subaperture_count = 1
                      image_schema = pipewireao/calibrated-pixels-f32/1
                      initial_subaperture_origins = [ [0 0] ] reference_slopes = [-2 0]
                      coordinate_scale = 1.0 pixel_threshold = 0.0 flux_threshold = 0.0
                      active = [true] } }
                { type = ndarray name = reconstruct label = dense-vector-reconstructor-f32
                  config = { output_count = 1 input_count = 2
                      input_schema = pipewireao/shack-hartmann-slopes-f32/1
                      reconstructor_schema = pipewireao/shwfs-reconstructor-f32/1
                      initial_reconstructor = [$coefficient 0.5]
                      output_schema = pipewireao/controller-residual-error-f32/1 } }
            ]
            links = [ { output = "measure:slopes" input = "reconstruct:ordered-input" } ]
            inputs = [ "measure:image" "measure:subaperture-origins" "measure:coordinates"
                "measure:reference-slopes" "measure:thresholds" "measure:active" "reconstruct:reconstructor" ]
            outputs = [ { name = reconstructed endpoint = "reconstruct:output" } "measure:slopes" "measure:flux" "measure:validity" ]
        }
        """; algorithms=(ShackHartmannImageF32, DenseVectorReconstructorF32))
end

buffers(graph) = map(format -> zeros(format.element_type, format.shape), graph.output_formats)

function check_frames(device, graph, frames)
    cpu = graph()
    gpu = prepare_captured_graph(graph(), device)
    expected, actual = buffers(cpu), buffers(gpu)
    for frame in frames
        cpu_result = FilterGraphs.process!(expected, cpu, frame)
        @test FilterGraphs.process!(actual, gpu, frame) === cpu_result
        for (a, b) in zip(actual, expected)
            @test all(isequal.(a, b)) || (eltype(a) == Float32 && a ≈ b)
        end
    end
    return gpu
end

function run_tests(device, extension)
    @testset "captured modern WFS finite proofs" begin
        finite = extension._FiniteInput
        images = ((image=Float32[1 3; 2 4],), (image=fill(2.0f0, 2, 2),))
        raw = map(frame -> (raw=UInt16.(frame.image),), images)
        invalid = (image=Float32[NaN 3; 2 4],)
        uncalibrated = check_frames(device, pyramid_graph, (images..., invalid, first(images)))
        @test !(uncalibrated.nodes[1].adapter.validate! isa finite)
        @test uncalibrated.nodes[2].adapter.validate_input! isa finite

        calibrated = check_frames(device, () -> pyramid_graph(calibration=:finite), raw)
        @test calibrated.nodes[2].adapter.validate! isa finite
        @test calibrated.nodes[3].adapter.validate_input! isa finite

        bad_raw = (raw=UInt16[2 3; 2 4],)
        good_raw = (raw=UInt16[0 3; 2 4],)
        unsafe_calibration = check_frames(device, () -> pyramid_graph(calibration=:overflow),
            (bad_raw, good_raw, bad_raw, good_raw))
        @test !(unsafe_calibration.nodes[2].adapter.validate! isa finite)
        outputs = buffers(unsafe_calibration)
        @test FilterGraphs.process!(outputs, unsafe_calibration, bad_raw) === PyramidImageNonFiniteInput
        @test all(values(FilterGraphs.process!(outputs, unsafe_calibration, good_raw)))
        @test FilterGraphs.process!(outputs, unsafe_calibration, bad_raw) === PyramidImageNonFiniteInput

        shack = check_frames(device, shack_graph, (images..., invalid, first(images)))
        @test shack.nodes[2].adapter.validate_input! isa finite
        @test FilterGraphAlgorithms.finite_output(shack.nodes[1].adapter, Val(1))
        @test !FilterGraphAlgorithms.finite_output(shack.nodes[1].adapter, Val(2))

        for make_graph in (pyramid_graph, shack_graph)
            overflow = prepare_captured_graph(make_graph(overflow=true), device)
            @test overflow.nodes[end].adapter.validate_input! isa finite
            @test FilterGraphs.process!(buffers(overflow), overflow, last(images)) ===
                DenseReconstructionNonFiniteOutput
        end
    end
end

end
