using FilterGraphAlgorithms, KernelAbstractions, Test

function test_resident_statistics(device, upload, synchronize, record)
    F = FilterGraphAlgorithms
    @testset "Resident statistics on $device" begin
        for mode in ("finite", "exponential", "sliding"), shape in ((2,3), (1,1))
            cfg = ArrayStatisticsF32Configuration(size=collect(shape), mode=mode, window_samples=3,
                max_state_bytes=prod(shape) * (mode == "sliding" ? 80 : 52),
                input_schema="sample/1", mean_schema="mean/1", variance_schema="variance/1", stddev_schema="stddev/1")
            cpu = prepare_algorithm(ArrayStatisticsF32,cfg)
            outputs = (zeros(Float32,shape), zeros(Float32,shape), zeros(Float32,shape),
                UInt64[0], Bool[false], Bool[false])
            out, sample, status = map(upload, outputs), upload(zeros(Float32,shape)), upload(Int32[0])
            adapter = F.prepare_capture(CompleteTransition(),device,cpu,out,(sample,),status,Int32(2))
            replay = resident_replay(adapter, record, status, synchronize)
            for t in (1,2,0,4,5,8,12,20)
                # Introduce a rejection in the partially filled window and after wrap/freeze.
                t == 12 && (F.reset!(adapter); F.reset!(cpu))
                values = reshape(Float32.(1:prod(shape)) .* t .- t^2,shape)
                t in (0,8) && (values[end] = NaN32)
                copyto!(sample, values)
                fill!(status, Int32(0))
                expected = F.process!(outputs...,cpu,values)
                replay()
                synchronize()
                @test F.complete!(adapter,only(Array(status))) === expected
                @test all(map((a,b)->isapprox(a,Array(b);rtol=2eps(Float32)),outputs,out))
            end
        end
    end
end

function test_resident_llowfs(device, upload, synchronize, record)
    F = FilterGraphAlgorithms
    SC = F.SimpleChains
    @testset "Resident LLOWFS with a supplied model on $device" begin
        model = MlLlowfsModel(SC.SimpleChain((4, 6, 1), SC.Conv(tanh, (2, 1), 2),
            SC.MaxPool((1, 2)), SC.Flatten(3), SC.TurboDense(tanh, 3), SC.TurboDense(identity, 2)))
        cpu = prepare_algorithm(MlLlowfsF32, MlLlowfsF32Configuration(;
            model, modes_schema="test/llowfs-modes/1", parameters_schema="test/llowfs-parameters/1"))
        status, output = upload(Int32[0]), upload(fill(75f0, 2))
        cpu_modes = fill(75f0, 2)
        values = Float32[mod(19*(r-1) + 23*(c-1),101)+1 for _ in 1:1, r in 1:4, c in 1:6]
        pixels = upload(values)
        cancelling = zeros(Float32, size(values))
        cancelling[[1, 4, 5]] .= Float32[1f8, -1f8, 1]
        for test_model in (:missing, :synthetic, :bias, :overflow)
            count = model.parameter_count
            if test_model === :synthetic
                params = Float32[(mod((i - 1) * 37, 257) - 128) / 4096f0 for i in 1:count]
            elseif test_model === :bias
                params = zeros(Float32, count)
                params[end-1] = 1f0
            elseif test_model === :overflow
                params = zeros(Float32, count)
                layers = SC.params(model.chain, params)
                layers[end-1][2] .= 1f0
                layers[end][1][1, :] .= floatmax(Float32)
                layers[end][2][1] = floatmax(Float32)
            end
            if test_model !== :missing
                F.replace_parameter!(cpu, Symbol("model-parameters"), params)
            end
            adapter = F.prepare_capture(CompleteTransition(), device, cpu, (output,), (pixels,), status, Int32(1))
            if test_model === :synthetic
                # Pool reuses normalization storage. Flatten keeps pool live until
                # the hidden dense layer, which can reuse the convolution buffer.
                normalized, convolved, pooled, hidden =
                    map(k -> first(k.arguments), adapter.kernels[1:4])
                @test pointer(normalized) == pointer(pooled)
                @test pointer(convolved) == pointer(hidden)
                @test pointer(normalized) != pointer(convolved)
            end
            replay = resident_replay(adapter, record, status, synchronize)
            for data in (values, cancelling, fill(0f0, size(values)), fill(1f0, size(values)),
                         fill(NaN32, size(values)), values)
                fill!(status, Int32(0))
                copyto!(pixels, data)
                expected = F.process!(cpu_modes, cpu, data)
                valid_frame = data === values || data === cancelling
                if test_model === :bias && valid_frame
                    @test expected === nothing
                    @test cpu_modes[1] === 1f0
                elseif test_model === :overflow && valid_frame
                    @test expected === MlLlowfsNonFiniteOutput
                end
                replay()
                synchronize()
                @test F.complete!(adapter, only(Array(status))) === expected
                @test Array(output) ≈ cpu_modes atol=5f-7 rtol=0
            end
        end
    end
end

function test_resident_llowfs_normalization(device, upload, synchronize, record)
    F = FilterGraphAlgorithms
    @testset "LLOWFS normalization on $device" begin
        SC = F.SimpleChains
        model = MlLlowfsModel(SC.SimpleChain((20, 20, 1), SC.Flatten(3), SC.TurboDense(identity, 2)))
        prepared = prepare_algorithm(MlLlowfsF32, MlLlowfsF32Configuration(;
            model, modes_schema="test/llowfs-modes/1", parameters_schema="test/llowfs-parameters/1"))
        shape = (1, model.image_size...)
        pixels = upload(zeros(Float32, shape))
        modes, status = upload(zeros(Float32, model.mode_count)), upload(Int32[0])
        cpu_input = similar(prepared.workspace.input)

        missing = F.prepare_capture(CompleteTransition(), device, prepared, (modes,), (pixels,), status, Int32(3))
        missing_replay = resident_replay(first(missing.kernels), record, status, synchronize)
        fill!(pixels, NaN32)
        missing_replay()
        synchronize()
        @test F.complete!(missing, only(Array(status))) === MlLlowfsParametersMissing

        replace_parameter!(prepared, "model-parameters", zero(prepared.plan.parameters))
        adapter = F.prepare_capture(CompleteTransition(), device, prepared, (modes,), (pixels,), status, Int32(3))
        normalize = first(adapter.kernels)
        normalized = first(normalize.arguments)
        replay = resident_replay(normalize, record, status, synchronize)

        fill!(normalized, 97f0)
        fill!(status, Int32(1))
        replay()
        synchronize()
        @test only(Array(status)) == 1
        @test all(==(97f0), Array(normalized))

        cancellation = zeros(Float32, shape)
        cancellation[[2, 161, 400]] .= Float32[2^25, 1, -2^25]
        # The ordered compensation loses the unit term when adding ±2^60.
        rounded_correction = zeros(Float32, shape)
        rounded_correction[[1, 33, 65, 97, 129, 161]] .=
            Float32[2.0^120, -1, 2.0^60, -2.0^60, -2.0^120, 0.5]
        overflowing_division = zeros(Float32, shape)
        overflowing_division[[1, 129, 400]] .= Float32[4, -4, nextfloat(0f0)]
        subnormal = fill(nextfloat(0f0), shape)
        subnormal[[1, 33, 400]] .= Float32[-0.0, 0.0, -nextfloat(0f0)]
        signed_zero = zeros(Float32, shape)
        signed_zero[1:3] .= 15_000_002f0
        signed_zero[4:6] .= -15_000_001f0
        signed_zero[7] = -0f0
        near_constant = ones(Float32, shape)
        near_constant[400] = nextfloat(1f0)
        nonfinite = fill(-1f0, shape)
        nonfinite[400] = Inf32
        signed = reshape(Float32[mod(i * 19, 101) - 29 for i in 1:prod(shape)], shape)

        for (data, failure) in (
            (signed, nothing),
            (nonfinite, MlLlowfsNonFiniteInput),
            (fill(NaN32, shape), MlLlowfsNonFiniteInput),
            (zeros(Float32, shape), MlLlowfsInvalidFlux),
            (fill(-1f0, shape), MlLlowfsInvalidFlux),
            (fill(floatmax(Float32), shape), MlLlowfsInvalidFlux),
            (ones(Float32, shape), MlLlowfsInvalidStandardDeviation),
            (near_constant, nothing),
            (cancellation, nothing),
            (subnormal, nothing),
            (signed_zero, nothing),
            (overflowing_division, MlLlowfsInvalidStandardDeviation),
            (rounded_correction, nothing),
            (-rounded_correction, MlLlowfsInvalidFlux),
            (signed, nothing),
        )
            @test F._normalize_llowfs!(cpu_input, data) === failure
            copyto!(pixels, data)
            fill!(status, Int32(0))
            replay()
            synchronize()
            @test F.complete!(adapter, only(Array(status))) === failure
            if failure === nothing
                actual = Array(normalized)
                @test isequal(cpu_input, actual)
                if data === signed_zero
                    @test actual[7] === -0f0
                    @test actual[8] === 0f0
                end
            end
        end

        extension = parentmodule(typeof(normalize))
        backend = KernelAbstractions.get_backend(status)
        failures = (nonfinite=Int32(11), flux=Int32(12), deviation=Int32(13))
        @test_throws ArgumentError extension._capture_crop_normalization(
            backend, pixels, pixels, status, Int32(0), failures,
        )
        @test_throws DimensionMismatch extension._capture_crop_normalization(
            backend, upload(zeros(Float32, 2)), pixels, status, Int32(0), failures,
        )
        for n in (2, 4, 31, 32, 33, 63, 64, 65, 255, 256, 257, 399, 400, 401)
            cpu_output = zeros(Float32, n, 1, 1)
            # The four-pixel variance is near a Float32 rounding boundary.
            values = n == 4 ? Float32[1, 1, 1, nextfloat(-1f0)] :
                Float32[mod(i * 19, 31) - 8 for i in 1:n]
            data = reshape(values, 1, n, 1)
            gpu_output, gpu_pixels = upload(vec(cpu_output)), upload(data)
            launch = extension._capture_crop_normalization(
                backend, gpu_output, gpu_pixels, status, Int32(0), failures,
            )
            execute = resident_replay(launch, record, status, synchronize)
            @test F._normalize_llowfs!(cpu_output, data) === nothing
            execute()
            synchronize()
            @test only(Array(status)) == 0
            @test isequal(Array(gpu_output), vec(cpu_output))

            data[end] = NaN32
            copyto!(gpu_pixels, data)
            execute()
            synchronize()
            @test only(Array(status)) == failures.nonfinite
        end
    end
end

# Round once per FMA and once for the separate bias, using the normalized
# Float32 input as the boundary between the two stages.
function reference_llowfs_dense(weights, bias, input)
    return setprecision(BigFloat, 256) do
        map(axes(weights, 1)) do row
            value = 0f0
            for j in axes(weights, 2)
                value = Float32(fma(BigFloat(weights[row, j]), BigFloat(input[j]), BigFloat(value)))
            end
            Float32(BigFloat(value) + BigFloat(bias[row]))
        end
    end
end

function test_resident_llowfs_dense(device, upload, synchronize, record; fused_readout=false)
    @testset "LLOWFS ordered dense readout and atomic rejection on $device" begin
        F = FilterGraphAlgorithms
        SC = F.SimpleChains
        for (n, count) in ((15, 1), (16, 32), (33, 33), (400, 14))
            model = MlLlowfsModel(SC.SimpleChain((n, 1, 1), SC.Flatten(3),
                SC.TurboDense(identity, count)))
            cpu = prepare_algorithm(MlLlowfsF32, MlLlowfsF32Configuration(;
                model, modes_schema="test/llowfs-modes/1", parameters_schema="test/llowfs-parameters/1"))
            params = Float32[mod(17i, 59) / 13 - 2 for i in 1:model.parameter_count]
            weights, bias = last(SC.params(model.chain, params))
            # Only the final mode overflows when the last pixel is an outlier.
            weights[end, end] = 0.4f0 * floatmax(Float32)
            F.replace_parameter!(cpu, Symbol("model-parameters"), params)
            image = reshape(Float32.(1:n), 1, n, 1)
            pixels = upload(image)
            output = upload(fill(75f0, count))
            status = upload(Int32[0])
            adapter = F.prepare_capture(CompleteTransition(), device, cpu,
                (output,), (pixels,), status, Int32(3))
            @test length(adapter.kernels) == (fused_readout && count <= 32 ? 2 : 4)
            replay = resident_replay(adapter, record, status, synchronize)
            fill!(status, Int32(1))
            replay()
            synchronize()
            @test only(Array(status)) == 1
            @test all(==(75f0), Array(output))

            outlier = ones(Float32, size(image))
            outlier[end] = 10f0
            retained = Array(output)
            for data in (image, outlier, reverse(image; dims=2))
                input = similar(cpu.workspace.input)
                @test isnothing(F._normalize_llowfs!(input, data))
                reference = reference_llowfs_dense(weights, bias, input)
                if data === outlier
                    @test findall(!isfinite, reference) == [count]
                    expected = MlLlowfsNonFiniteOutput
                else
                    @test all(isfinite, reference)
                    retained = reference
                    expected = nothing
                end
                copyto!(pixels, data)
                fill!(status, Int32(0))
                replay()
                synchronize()
                @test F.complete!(adapter, only(Array(status))) === expected
                @test isequal(Array(output), retained)
            end
        end
    end
end

function test_resident_detector_chop(device, upload, synchronize)
    F = FilterGraphAlgorithms
    @testset "Resident chopped detector on $device" begin
        cfg = ChoppedDetectorDifferenceF32Configuration(image_size=(2,3),input_schema="raw-f32/1")
        cpu = prepare_algorithm(ChoppedDetectorDifferenceF32,cfg)
        gpu = prepare_algorithm(ChoppedDetectorDifferenceF32,cfg,device)
        independent = prepare_algorithm(gpu, device)
        @test independent.plan === gpu.plan
        outputs = (zeros(Float32,2,3),UInt8[0])
        out = map(upload,outputs)
        raw = upload(zeros(Float32,2,3))
        domain = ntuple(UInt8,16)
        for (sequence, kind) in ((1,ChoppedImageFringed),(2,ChoppedImageUnfringed),
                (2,ChoppedImageFringed),(4,ChoppedImageFringed),(5,ChoppedImageMixed),
                (6,ChoppedImageFringed),(7,ChoppedImageUnfringed),(8,ChoppedImageFringed),
                (8,ChoppedImageUnfringed),(9,ChoppedImageUnfringed),(10,ChoppedImageFringed),
                (0,ChoppedImageFringed))
            if sequence == 8 && kind == ChoppedImageUnfringed
                F.recover!(gpu.workspace)
                F.recover!(cpu.workspace)
            elseif iszero(sequence)
                F.reset!(gpu)
                F.reset!(cpu)
            end
            data = Float32[3 6 9; 4 0 7] .* sequence
            data[sequence % 6 + 1] = NaN32
            copyto!(raw,data)
            sample = SampleMetadata(sequence; terminal=true,chopped_image_kind=kind,
                exposure_duration_nanoseconds=10,acquisition_identity=SampleAcquisitionIdentity(domain,1,sequence))
            if sequence == 1
                @test_throws ArgumentError F.process!(out...,gpu,gpu.workspace.candidate,(image=sample,))
            end
            expected = F.process!(outputs...,cpu,data,(image=sample,))
            if sequence == 2 && kind == ChoppedImageUnfringed
                # This workspace sees its first frame while the original already has a pair.
                @test F.process!(out...,independent,raw,(image=sample,)).complete
                synchronize()
                @test only(Array(out[2])) == UInt8(ChoppedImagePriming)
                @test all(isnan, Array(out[1]))
            end
            # An in-place difference must retain the raw exposure for the next pair.
            destination = sequence == 7 ? (raw, out[2]) : out
            actual = F.process!(destination..., gpu, raw, (image=sample,))
            synchronize()
            @test isequal(actual, expected)
            @test all(map((a, b) -> isequal(Array(a), b), destination, outputs))
            if sequence == 8 && kind == ChoppedImageUnfringed
                @test actual === ChoppedImageSequenceInvalid
            elseif sequence in (9, 0)
                @test actual.complete && only(outputs[2]) == UInt8(ChoppedImagePriming)
            elseif sequence == 10
                @test only(outputs[2]) == UInt8(ChoppedImageComplete)
            end
        end
    end
end
