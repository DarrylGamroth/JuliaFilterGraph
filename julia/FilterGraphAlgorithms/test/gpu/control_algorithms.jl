using FilterGraphAlgorithms, Test, TOML
import FilterGraphAlgorithms: PreparedAlgorithm, process!, reset!, prepare_capture, enqueue!, complete!, replace_parameter!

function run_control_algorithm_tests(device, to_device, device_zeros, synchronize;
        record=nothing, replay=nothing, supports_uint128=true)
    function capture(cpu::PreparedAlgorithm{D}) where {D}
        formats = zip(algorithm_ports(D), algorithm_formats(cpu))
        input_format = [format for (port, format) in formats if
            port.direction isa FilterGraphAlgorithms.InputPort && port.role isa FilterGraphAlgorithms.FrameData]
        output_format = [format for (port, format) in formats if
            port.direction isa FilterGraphAlgorithms.OutputPort]
        inputs = Tuple(device_zeros(f.element_type, f.shape...) for f in input_format)
        expected = Tuple(fill(convert(f.element_type, one(Int)), f.shape) for f in output_format)
        outputs = map(to_device, expected)
        status = device_zeros(Int32, 1)
        adapter = prepare_capture(CompleteTransition(), device, cpu, outputs, inputs, status, Int32(2))
        step!() = (fill!(status, Int32(0)); enqueue!(adapter); nothing)
        fill!(status, Int32(1))
        enqueue!(adapter)
        synchronize()
        @test map(Array, outputs) == expected
        @test Array(status) == Int32[1]
        step!()
        synchronize()
        executable = record === nothing ? nothing : record(step!)
        reset!(adapter)
        foreach(copyto!, outputs, expected)
        synchronize()
        execute! = executable === nothing ? step! : () -> replay(executable)
        return (; cpu, inputs, outputs, expected, status, adapter, execute!)
    end
    function check(case, values...)
        saved = map(Array, case.outputs)
        foreach(copyto!, case.inputs, values)
        expected_result = process!(case.expected..., case.cpu, values...)
        case.execute!()
        synchronize()
        @test complete!(case.adapter, only(Array(case.status))) === expected_result
        for (actual, expected) in zip(case.outputs, isnothing(expected_result) ? case.expected : saved)
            values = Array(actual)
            if eltype(values) === Float32 && isnothing(expected_result)
                @test values ≈ expected rtol=4f-6 atol=3f-8
            else
                @test isequal(values, expected)
            end
        end
        return expected_result
    end

    @testset verbose=true "Resident control Algorithms on $device" begin
        @testset "Optical gain device transitions" begin
            correction = capture(prepare_algorithm(OpticalGainCorrectionF32,
                OpticalGainCorrectionF32Configuration(optical_gains=Float32[floatmin(Float32), 0.5])))
            @test check(correction, Float32[0.25, 2]) === nothing
            @test check(correction, Float32[10, NaN32]) === OpticalGainCorrectionNonFiniteOutput
            @test check(correction, Float32[0, Inf32]) === OpticalGainCorrectionNonFiniteInput

            modes = [OpticalGainDitherMode(0.5f0, 4, 2), OpticalGainDitherMode(0.25f0, 8, 1)]
            dither = capture(prepare_algorithm(OpticalGainDitherF32,
                OpticalGainDitherF32Configuration(; modes)))
            estimator = capture(prepare_algorithm(OpticalGainEstimatorF32,
                OpticalGainEstimatorF32Configuration(; modes, initial_calibration_responses=Float32[1, 0.5])))
            criteria = fill(OpticalGainUpdateCriteria(0.1f0, 0.05f0, 0.1f0, 1f0, 0.5f0), 2)
            assignments = [OpticalGainAssignment(0, 0.5f0), OpticalGainAssignment{Float32}(),
                OpticalGainAssignment(1, 1f0)]
            update = capture(prepare_algorithm(OpticalGainUpdateF32, OpticalGainUpdateF32Configuration(;
                criteria, assignments, initial_optical_gains=Float32[1, 0.4, 1])))
            for tick in 1:17
                @test check(dither) === nothing
                command, frame, phases, complete = dither.expected
                response = command .* Float32[0.5, 0.25]
                if tick == 1
                    @test check(estimator, command, response, UInt64[typemax(UInt64)], phases, complete) ===
                        OpticalGainEstimatorWindowFrameOutOfRange
                    @test check(estimator, command, response, frame .+ UInt64(1), phases, complete) ===
                        OpticalGainEstimatorWindowFrameMismatch
                    @test check(estimator, command, response, frame, phases, Bool[!only(complete)]) ===
                        OpticalGainEstimatorWindowCompletionMismatch
                    @test check(estimator, command, response, frame, phases .+ UInt64(1), complete) ===
                        OpticalGainEstimatorPhaseIndexMismatch
                    @test check(estimator, command, Float32[Inf32, 1], frame, phases, complete) ===
                        OpticalGainEstimatorNonFiniteResponse
                end
                @test check(estimator, command, response, frame, phases, complete) === nothing
                @test check(update, estimator.expected...) === nothing
            end
            @test update.expected[1] ≈ Float32[0.625, 0.4, 0.5]
            @test check(update, Float32[0.5, NaN], Float32[0.25, 0.25], Float32[0.5, 0.5],
                zeros(Float32, 2), Bool[true, true], Bool[true]) === OpticalGainUpdateNonFiniteInput

            function estimate_frame(frame, gain)
                phases = UInt64[frame % mode.frames_per_period for mode in modes]
                command = Float32[mode.amplitude * cospi(2 * phase / mode.frames_per_period)
                    for (mode, phase) in zip(modes, phases)]
                response = gain .* command .* Float32[1, 0.5]
                return check(estimator, command, response, UInt64[frame], phases, Bool[frame == 7])
            end
            @test estimate_frame(3, 1f0) === OpticalGainEstimatorWindowFrameMismatch
            @test estimate_frame(1, 3f0) === OpticalGainEstimatorWindowFrameMismatch
            @test estimate_frame(0, NaN32) === OpticalGainEstimatorNonFiniteResponse
            @test estimate_frame(1, 3f0) === OpticalGainEstimatorWindowFrameMismatch
            for frame in 0:7
                @test estimate_frame(frame, 3f0) === nothing
                @test Array(estimator.outputs[6]) == Bool[frame == 7]
            end
            @test Array(estimator.outputs[3]) ≈ Float32[3, 3]
            @test Array(estimator.outputs[5]) == Bool[true, true]
            @test estimate_frame(0, 1f0) === nothing
            @test check(estimator, Float32[0, 0], Float32[0, 0], UInt64[0],
                UInt64[1, 0], Bool[false]) === OpticalGainEstimatorPhaseIndexMismatch
            @test estimate_frame(1, 3f0) === OpticalGainEstimatorWindowFrameMismatch

            for case in (dither, estimator, update)
                reset!(case.cpu)
                reset!(case.adapter)
            end
            @test check(dither) === nothing
            @test dither.expected[2] == UInt64[0]
            @test check(update, fill(NaN32, 2), fill(NaN32, 2), fill(NaN32, 2),
                fill(NaN32, 2), Bool[true,true], Bool[false]) === nothing
            @test update.expected[1] == Float32[1, 0.4, 1]
        end

        @testset "Corrector allocation and pseudo-open-loop reconstruction" begin
            allocation = capture(prepare_algorithm(CorrectorAllocationF32,
                CorrectorAllocationF32Configuration(
                    controller_command_count=1, stage_command_counts=[1, 1], update_periods=[2, 1],
                    command_projection=Float32[1, 4], realization_projection=Float32[1, 0.5],
                    section_count=1, initial_coefficients=Float32[0.25, 1, 0, 0, 0, 1, 0, 0, 0, 0],
                    command_limits=(Float32[-2, -4], Float32[2, 4]), slew_limits=Float32[0.125, 1],
                    command_schema="test.allocated-command/1")))
            for x in (0.2f0, 0.5f0, 1f0, floatmax(Float32), -0.3f0, -2f0)
                result = check(allocation, Float32[x])
                @test result === (x == floatmax(Float32) ? CorrectorAllocationNonFiniteOutput : nothing)
            end
            reset!(allocation.cpu)
            reset!(allocation.adapter)
            @test check(allocation, Float32[0.2]) === nothing

            compact = capture(prepare_algorithm(CorrectorAllocationF32,
                CorrectorAllocationF32Configuration(
                    controller_command_count=2, stage_command_counts=[2], update_periods=[1],
                    command_projection=Float32[0, 1, 0, 1],
                    realization_projection=Float32[nextfloat(0f0), -0.0, 0, 0],
                    section_count=1, initial_coefficients=nothing, slew_limits=nothing,
                    command_schema="test.allocated-command/1",
                    command_limits=(fill(-1f0, 2), fill(1f0, 2)))))
            @test check(compact, Float32[NaN, 0.25]) === CorrectorAllocationNonFiniteInput
            @test check(compact, Float32[-0.0, 0.25]) === nothing
            @test isequal(Array(compact.outputs[2]), Float32[0, 0.25])

            # The demand is longer than the filter state. Its tail must be
            # validated and committed even on a held tick.
            wide = capture(prepare_algorithm(CorrectorAllocationF32,
                CorrectorAllocationF32Configuration(
                    controller_command_count=35, stage_command_counts=[1], update_periods=[2],
                    command_projection=Float32[2; -1; zeros(32); 0.5],
                    realization_projection=fill(0.5f0, 35), section_count=1,
                    initial_coefficients=Float32[1, 0, 0, 0, 0], slew_limits=nothing,
                    command_schema="test.allocated-command/1",
                    command_limits=(Float32[-2], Float32[2]))))
            demand = fill(0.25f0, 35)
            @test check(wide, demand) === nothing
            demand[1] = floatmax(Float32)
            demand[end] = NaN32
            @test check(wide, demand) === CorrectorAllocationNonFiniteInput
            demand[end] = 0.5f0
            @test check(wide, demand) === CorrectorAllocationNonFiniteOutput
            demand[1] = -0.5f0
            @test check(wide, demand) === nothing
            @test check(wide, demand) === nothing

            # Exercise both single-block and distributed dense projections.
            # The unit term after 2^24 rounds away in the ordered FP32 sum.
            for n in (41, 201)
                dense = capture(prepare_algorithm(CorrectorAllocationF32,
                    CorrectorAllocationF32Configuration(
                        controller_command_count=n, stage_command_counts=[n], update_periods=[1],
                        command_projection=ones(Float32, n * n),
                        realization_projection=fill(0.5f0, n * n), section_count=1,
                        initial_coefficients=nothing, slew_limits=nothing,
                        command_schema="test.allocated-command/1",
                        command_limits=(fill(-4f0, n), fill(4f0, n)))))
                frame = zeros(Float32, n)
                frame[31:33] .= (2f0^24, 1f0, -2f0^24)
                frame[(end - 1):end] .= (1f0, 2f0)
                @test check(dense, frame) === nothing
                @test Array(dense.outputs[1]) == fill(3f0, n)
                @test Array(dense.outputs[2])[1] == -1.5f0 * n
                frame[end] = NaN32
                @test check(dense, frame) === CorrectorAllocationNonFiniteInput
                frame[end] = -1f0
                @test check(dense, frame) === nothing
                @test all(iszero, Array(dense.outputs[1]))
                @test Array(dense.outputs[2]) == frame
            end

            slew = capture(prepare_algorithm(CorrectorAllocationF32,
                CorrectorAllocationF32Configuration(
                    controller_command_count=1, stage_command_counts=[1], update_periods=[1],
                    command_projection=Float32[1], realization_projection=Float32[1],
                    section_count=1, initial_coefficients=nothing,
                    command_limits=(Float32[-2], Float32[2]), slew_limits=Float32[1],
                    command_schema="test.allocated-command/1")))
            for direction in (1f0, -1f0)
                reset!(slew.cpu)
                reset!(slew.adapter)
                @test check(slew, Float32[direction * prevfloat(1f0)]) === nothing
                @test check(slew, Float32[direction * 2f0]) === nothing
                @test only(Array(slew.outputs[1])) == direction * prevfloat(2f0)
                @test check(slew, Float32[direction * 2f0]) === nothing
                @test only(Array(slew.outputs[1])) == direction * 2f0
            end

            fixture = TOML.parsefile(joinpath(@__DIR__, "..", "data", "algorithms",
                "pseudo_open_loop_reconstruction.toml"))["cases"][1]
            pseudo = capture(prepare_algorithm(PseudoOpenLoopReconstructionF32,
                PseudoOpenLoopReconstructionF32Configuration(
                    measurement_count=fixture["measurement_count"],
                    corrector_shape_count=fixture["corrector_shape_count"],
                    residual_error_count=fixture["residual_error_count"],
                    initial_interaction_matrix=Float32.(fixture["interaction_matrix"]),
                    initial_reconstructor=Float32.(fixture["reconstructor"]),
                    initial_corrector_to_error=Float32.(fixture["corrector_to_error"]),
                    residual_measurements_schema=SHACK_HARTMANN_SLOPES_V1,
                    corrector_shape_schema=REQUESTED_PDM_COMMAND_V1,
                    pseudo_open_loop_measurements_schema=SHACK_HARTMANN_SLOPES_V1,
                    residual_error_schema=CONTROLLER_RESIDUAL_ERROR_V1)))
            residual = fill(0.125f0, fixture["measurement_count"])
            shape = fill(0.25f0, fixture["corrector_shape_count"])
            @test check(pseudo, residual, shape) === nothing
            @test check(pseudo, fill(Inf32, length(residual)), fill(Inf32, length(shape))) ===
                PseudoOpenLoopNonFiniteResidualMeasurements
            @test check(pseudo, residual, fill(Inf32, length(shape))) === PseudoOpenLoopNonFiniteCorrectorShape
        end

        @testset "PDM limits, stroke optimization and physical offset reference" begin
            smallest = nextfloat(0f0)
            largest = floatmax(Float32)
            stroke = capture(prepare_algorithm(InterActuatorStrokeLimitF32,
                InterActuatorStrokeLimitF32Configuration(actuator_count=3, edges=[[0, 1], [1, 2]],
                    max_differences=Float32[3smallest, smallest])))
            @test check(stroke, Float32[largest, -largest, -largest]) === nothing
            stroke_result = Array(only(stroke.outputs))
            @test any(!iszero, stroke_result)
            @test abs(Float64(stroke_result[1]) - Float64(stroke_result[2])) <= Float64(3smallest)
            @test abs(Float64(stroke_result[2]) - Float64(stroke_result[3])) <= Float64(smallest)
            @test check(stroke, Float32[Inf32, 0, 0]) === InterActuatorStrokeLimitNonFiniteInput

            # A same-sign edge needs correction after rounding. Place it
            # on either side of a warp boundary and in the partial tail.
            edges = [[2i, 2i + 1] for i in 0:256]
            bound = 0.8027746f0
            limits = InterActuatorStrokeLimitF32Configuration(
                actuator_count=514, edges=edges, max_differences=fill(bound, 257))
            chain = capture(prepare_algorithm(InterActuatorStrokeLimitF32, limits))
            for edge in (1, 32, 33, 64, 65, 256, 257)
                command = zeros(Float32, 514)
                command[2edge - 1] = -9.891732f0
                command[2edge] = -9.086007f0
                @test check(chain, command) === nothing
                actual = Array(only(chain.outputs))
                @test isequal(actual, only(chain.expected))
                @test abs(Float64(actual[2edge - 1]) - Float64(actual[2edge])) <= bound
                command[end] = Inf32
                @test check(chain, command) === InterActuatorStrokeLimitNonFiniteInput
            end

            # Adjacent Float64 ratios can round to equality in the ordered
            # comparison. An unconnected actuator exposes the last bit of gain.
            a, bound = 1.6559954f0, 0.30083629f0
            lower = 3f0 * bound
            for (first, last, expected) in ((1, 2, nextfloat(lower)), (2, 1, lower))
                edges = [[2i, 2i + 1] for i in 2:256]
                pushfirst!(edges, [0, first])
                push!(edges, [0, last])
                limits = InterActuatorStrokeLimitF32Configuration(
                    actuator_count=514, edges=edges, max_differences=fill(bound, 257))
                chain = capture(prepare_algorithm(InterActuatorStrokeLimitF32, limits))
                command = zeros(Float32, 514)
                command[1:4] .= (a, Float32(eps(Float64)), 0f0, 3f0 * a)
                @test check(chain, command) === nothing
                actual = Array(only(chain.outputs))
                @test isequal(actual, only(chain.expected))
                @test actual[4] == expected
            end

            edges = [[2i, 2i + 1] for i in 0:256]
            limits = InterActuatorStrokeLimitF32Configuration(actuator_count=515,
                edges=edges, max_differences=[1f0 - i / 512f0 for i in 1:257])
            chain = capture(prepare_algorithm(InterActuatorStrokeLimitF32, limits))
            command = zeros(Float32, 515)
            command[1:2:513] .= 1f0
            @test check(chain, command) === nothing
            @test isequal(Array(only(chain.outputs)), only(chain.expected))
            command[end] = Inf32
            @test check(chain, command) === InterActuatorStrokeLimitNonFiniteInput

            # A rounded difference of 1 hides the residual from the negative
            # subnormal. The final edge must still vote for correction at unit gain.
            for bound in (1f0, 0f0)
                limits = InterActuatorStrokeLimitF32Configuration(actuator_count=515,
                    edges=edges, max_differences=fill(bound, 257))
                chain = capture(prepare_algorithm(InterActuatorStrokeLimitF32, limits))
                command = zeros(Float32, 515)
                command[513:514] .= (1f0, -smallest)
                @test check(chain, command) === nothing
                actual = Array(only(chain.outputs))
                @test isequal(actual, only(chain.expected))
                @test actual[513] == (iszero(bound) ? 0f0 : prevfloat(1f0))
            end

            if supports_uint128
                power = capture(prepare_algorithm(PdmCommandPowerLimitF32,
                    PdmCommandPowerLimitF32Configuration(actuator_count=3, max_command_power=1f0)))
                @test check(power, Float32[1, smallest, -0.0]) === nothing
                @test check(power, Float32[largest, -largest, largest]) === nothing
                @test sum(x -> abs2(Rational{BigInt}(x)), Array(only(power.outputs))) <= 1
                @test check(power, Float32[NaN32, 0, 0]) === PdmCommandPowerLimitNonFiniteInput

                for n in (256, 257, 2304)
                    plan = prepare_algorithm(PdmCommandPowerLimitF32,
                        PdmCommandPowerLimitF32Configuration(actuator_count=n, max_command_power=1f0))
                    limited = capture(plan)
                    ramp = Float32[(7i % 29 - 13) / 8 for i in 0:(n - 1)]
                    boundary = zeros(Float32, n)
                    boundary[1] = 1
                    boundary[end] = smallest
                    # 3 Σ 4^-j = 1 - 2^-48. Two or five quarter units
                    # straddle the limit and force exact comparison.
                    near = zeros(Float32, n)
                    near[1:72] .= repeat(Float32[2.0f0^(-j) for j in 1:24], inner=3)
                    near[end-1:end] .= 2.0f0^(-25)
                    over = copy(near)
                    over[end-4:end] .= 2.0f0^(-25)
                    for values in (ramp, fill(NaN32, n), boundary, near, over, fill(largest, n),
                            fill(-0.0f0, n), [prevfloat(1f0); zeros(Float32, n - 1)],
                            [1f0; zeros(Float32, n - 1)], [nextfloat(1f0); zeros(Float32, n - 1)])
                        failure = all(isfinite, values) ? nothing : PdmCommandPowerLimitNonFiniteInput
                        @test check(limited, values) === failure
                        actual = Array(only(limited.outputs))
                        @test isequal(actual, only(limited.expected))
                        @test sum(x -> abs2(Rational{BigInt}(x)), actual) <= 1
                    end
                end
            end

            optimization = capture(prepare_algorithm(PdmStrokeOptimizationF32,
                PdmStrokeOptimizationF32Configuration(actuator_count=2, null_mode_count=1,
                    preferred_command=Float32[1, 0.5], command_to_null_modes=Float32[1, 0],
                    null_modes_to_command=Float32[1, 1])))
            @test check(optimization, Float32[3, 2]) === nothing
            @test check(optimization, Float32[3, NaN32]) === PdmStrokeOptimizationNonFiniteInput

            @testset "PDM null-mode lane order, tail and rejection" begin
                # Pair lanes 0 and 16 before adding the unit residual in lane 1.
                # The second mode reads the last column of a partial block.
                h = zeros(Float32, 130)
                h[1], h[2], h[17], h[end] = 2f0^54, 1f0, -(2f0^54), 3f0
                j = zeros(Float32, 130)
                j[1] = j[4] = 1f0
                prepared = prepare_algorithm(PdmStrokeOptimizationF32,
                    PdmStrokeOptimizationF32Configuration(actuator_count=65, null_mode_count=2,
                        preferred_command=ones(Float32, 65), command_to_null_modes=h,
                        null_modes_to_command=j))
                expected = fill(2f0, 65)
                expected[1:2] .= (1f0, -1f0)
                overflow = fill(2f0, 65)
                overflow[end] = floatmax(Float32)
                modes = capture(prepared)
                for _ in 1:2
                    @test check(modes, fill(2f0, 65)) === nothing
                    @test Array(only(modes.outputs)) == expected
                    @test check(modes, overflow) === PdmStrokeOptimizationNonFiniteOutput
                end
            end

            offset = prepare_algorithm(PhysicalOffsetReferenceF32, PhysicalOffsetReferenceF32Configuration(
                residual_count=2, physical_count=3, mode_count=1, reference_sign=-1f0,
                residual_schema="test.residual/1", physical_schema="test.offset/1",
                physical_to_modes_schema="test.offset-to-modes/1", modes_to_reference_schema="test.modes-to-residual/1"))
            replace_parameter!(offset, Symbol("physical-to-modes"), reshape(Float32[1, 2, 3], 1, 3))
            replace_parameter!(offset, Symbol("modes-to-reference"), reshape(Float32[1, -2], 2, 1))
            replace_parameter!(offset, :offset, Float32[1, 3, -2])
            captured = capture(offset)
            @test check(captured, Float32[3, 2]) === nothing
            @test check(captured, Float32[3, NaN32]) === VectorLinearCombinationNonFiniteInput
            replace_parameter!(offset, :offset, Float32[-1, 1, 0])
            @test check(capture(offset), Float32[3, 2]) === nothing
        end

        @testset "SCC device exposure admission and correction" begin
            cal = SccCalibration(; frame_shape=(2, 2), reference_difference=zeros(Float32, 2, 2),
                correction_mask=Bool[true false; false true], reconstructor=Float32[1 0; 0 2],
                coordinate_order=(1, 2), command_unit="normalized",
                fringed_response=Float32[0.5 0; 0 0.3], unfringed_response=Float32[0.2 0; 0 0.6],
                reconstructor_sign=:correction, exposure_duration_nanoseconds=1000,
                image_schema="test.scc-frame/1", bias_command=Float32[0.01, -0.01],
                lower_limits=fill(-0.5f0, 2), upper_limits=fill(0.5f0, 2))
            cpu = prepare_algorithm(SccCorrectionF32, SccCorrectionF32Configuration(cal; gain=0.5f0, pole=0.8f0))
            gpu = prepare_algorithm(cpu, device)
            frame = device_zeros(Float32, 2, 2)
            output = to_device(Float32[4, 4])
            reference = Float32[4, 4]
            domain = ntuple(UInt8, 16)
            function step(sequence, kind; pixels=fill(0.1f0, 2, 2), duration=1000, discontinuity=false)
                sample = SampleMetadata(sequence; discontinuity, chopped_image_kind=kind,
                    exposure_duration_nanoseconds=duration,
                    acquisition_identity=SampleAcquisitionIdentity(domain, 1, sequence))
                copyto!(frame, pixels)
                result = process!(reference, cpu, pixels, (frame=sample,))
                @test process!(output, gpu, frame, (frame=sample,)) === result
                @test Array(output) ≈ reference rtol=4f-6 atol=3f-8
                return result
            end
            @test process!(output, gpu, frame) === SccMetadataMissing
            @test Array(output) == reference
            @test step(1, ChoppedImageFringed) === nothing
            @test step(2, ChoppedImageUnfringed; duration=900) === SccExposureMismatch
            @test step(2, ChoppedImageUnfringed; pixels=fill(NaN32, 2, 2)) === SccNonFiniteInput
            @test step(2, ChoppedImageUnfringed; pixels=fill(-5f0, 2, 2)) === SccCommandOutOfBounds
            @test step(2, ChoppedImageUnfringed; pixels=fill(0f0, 2, 2)) === nothing
            for prepared in (cpu, gpu)
                prepared.plan = FilterGraphAlgorithms.prepare_properties(prepared.plan,
                    (PropertyAssignment(0, 0.2f0), PropertyAssignment(1, 0.5f0)))
            end
            @test step(3, ChoppedImageFringed; pixels=fill(0.15f0, 2, 2)) === nothing
            @test step(3, ChoppedImageUnfringed) === SccSequenceInvalid
            @test step(4, ChoppedImageMixed) === nothing
            @test step(5, ChoppedImageUnfringed) === nothing
            @test step(7, ChoppedImageFringed) === nothing
            @test step(8, ChoppedImageUnfringed; discontinuity=true) === nothing
            reset!(cpu)
            reset!(gpu)
            @test step(1, ChoppedImageFringed) === nothing
            @test Array(output) == cal.bias_command
        end
    end
end
