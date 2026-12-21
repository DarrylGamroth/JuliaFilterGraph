# Calibrated aperture photometry on a chopped camera. Predictions and carrier
# coordinates are (column, row), in one-based detector pixels. The numerical
# contract follows AdaptiveOpticsCalibration.SatelliteSpots. Each square has
# four consecutive predictions. Only the immediately preceding F can serve U.
struct SatelliteOrdersPlan{T} <: AbstractAlgorithmPlan
    apertures::AperturePhotometryPlan{T}
    interval::UInt64
end

mutable struct SatelliteHistory{P}
    retained::Matrix{P}
    pending::Matrix{P}
    previous::Union{Nothing,SampleMetadata}
    candidate::Union{Nothing,SampleMetadata}
end

function commit!(w::SatelliteHistory)
    if !isnothing(w.candidate)
        if w.candidate.chopped_image_kind == ChoppedImageFringed
            w.retained, w.pending = w.pending, w.retained
        end
        w.previous = w.candidate
        w.candidate = nothing
    end
    return w
end
discard!(w::SatelliteHistory) = (w.candidate = nothing; w)
reset!(w::SatelliteHistory) = (w.previous = nothing; discard!(w))

function _satellite_orders(c, ::Type{P}) where {P}
    length(c.predictions_xy) % 8 == 0 && (P !== UInt16 || c.saturation > 0) ||
        throw(ArgumentError("incomplete satellite squares or missing ADC saturation"))
    apertures = AperturePhotometryPlan(c.image_size, c.predictions_xy; c.search_px,
        c.aperture_px, c.background_px, c.min_snr, c.min_minor_px, c.saturation, c.carrier_xy)
    plan = SatelliteOrdersPlan(apertures, c.max_interval_ns)
    rows, cols = c.image_size
    image = Matrix{P}(undef, rows, cols)
    return (; plan, workspace=SatelliteHistory(image, similar(image), nothing, nothing))
end

function _satellite_exposure!(orders, event, w, p, image, sample)
    isnothing(sample) && return ChoppedImageMetadataMissing
    id = sample_acquisition_identity(sample)
    (isnothing(id) || !sample.has_exposure_duration) && return ChoppedImageMetadataMissing
    role = sample_chopped_image_kind(sample)
    isnothing(role) && return ChoppedImageTriggerMissing
    old = w.previous
    pair = false
    if !isnothing(old) && old.acquisition_identity.domain == id.domain
        prev = old.acquisition_identity
        id.generation < prev.generation && return ChoppedImageSequenceInvalid
        if id.generation == prev.generation
            id.sequence <= prev.sequence && return ChoppedImageSequenceInvalid
            pair = old.chopped_image_kind == ChoppedImageFringed && !old.corrupted &&
                !sample.discontinuity && id.sequence - prev.sequence == 1 &&
                old.exposure_duration_nanoseconds == sample.exposure_duration_nanoseconds &&
                !all(iszero, p.apertures.carrier) && (iszero(p.interval) || (old.has_timestamp &&
                    sample.has_timestamp && 0 <= old.timestamp_nanoseconds < sample.timestamp_nanoseconds &&
                    sample.timestamp_nanoseconds - old.timestamp_nanoseconds <= p.interval))
        end
    end
    observe = !sample.corrupted && role == ChoppedImageUnfringed
    event[1] = observe ? (pair ? 2 : 1) : !sample.corrupted && role == ChoppedImageFringed ? 0 : 3
    iszero(event[1]) && copyto!(w.pending, image)
    _measure_apertures!(orders, p.apertures, observe ? image : nothing,
        pair ? w.retained : nothing)
    w.candidate = sample
    return nothing
end

for (suffix, label, pixel) in ((:F32, "satellite-orders-f32", Float32),
        (:U16, "satellite-orders-u16", UInt16))
    declaration = Symbol(:SatelliteOrders, suffix)
    configuration_type = Symbol(declaration, :Configuration)
    @eval begin
        """Associate consecutive F then U and measure four orders per calibrated square."""
        @algorithm $declaration begin
            label = $label
            failure = ChoppedImageDifferenceFailure

            """One-based x,y predictions and carrier in cycles/pixel. Empty carrier disables
            fringes. Zero interval disables timing. Only F32 permits zero saturation (unbounded)."""
            @configuration $configuration_type begin
                image_size::NTuple{2,Int} => graph_rebuild
                input_schema::String => graph_rebuild
                predictions_xy::Vector{Float64} => graph_rebuild
                carrier_xy::Vector{Float64} => graph_rebuild
                search_px::Float64 => graph_rebuild
                aperture_px::Float64 => graph_rebuild
                background_px::Float64 => graph_rebuild
                min_snr::Float64 => graph_rebuild
                min_minor_px::Float64 => graph_rebuild
                saturation::Float64 => graph_rebuild
                max_interval_ns::UInt64 => graph_rebuild
            end

            ports(configuration) = (
                input(:image, $pixel, configuration.image_size, configuration.input_schema;
                    sample=:image_sample),
                output(:orders, Float64, (5 * length(configuration.predictions_xy),),
                    SATELLITE_ORDERS_V1; metadata_from=:image),
                output(:event, UInt8, (1,), SATELLITE_EVENT_V1; metadata_from=:image),
            )
            prepare(configuration) = begin
                _satellite_orders(configuration, $pixel)
            end
            process!(plan, workspace) = begin
                _satellite_exposure!(orders, event, workspace, plan, image, image_sample)
            end
        end

        required_sample_metadata(::PreparedAlgorithm{$declaration}, name::Symbol) =
            name === :image ? (:acquisition_identity, :exposure_duration_nanoseconds,
                :chopped_image_kind) : ()
    end
end

function _satellite_grid!(grid, p, orders)
    fill!(grid, NaN)
    for k in eachindex(p.radii)
        offset = 40(k-1)
        i = 9(k-1)
        grid[i+1] = 1
        all(j -> iszero(orders[offset+10j+1]), 0:3) || continue
        z = ntuple(j -> complex(orders[offset+10(j-1)+2], orders[offset+10(j-1)+3]), 4)
        center = sum(z)/4
        axis = ((z[1]-z[3]) - im*(z[2]-z[4]))/4
        rms = sqrt(sum(j -> abs2(z[j]-center-axis*im^(j-1)), 1:4)/4)
        flux = sum(j -> orders[offset+10(j-1)+4]/4, 1:4)
        all(isfinite, (center, axis, rms, flux)) && flux > 0 && !iszero(axis) || continue
        grid[i+6] = rms
        if rms > p.limit
            grid[i+1] = 2
            continue
        end
        scale = abs(axis)/p.radii[k]
        isfinite(scale) && scale > 0 &&
            (iszero(p.fractions[k]) || isfinite(flux/p.fractions[k])) &&
            isfinite(p.lod/scale) || continue
        grid[i+1], grid[i+2], grid[i+3] = 0, real(center), imag(center)
        grid[i+4], grid[i+5], grid[i+7] = scale, rad2deg(angle(axis)), flux
        p.fractions[k] > 0 && (grid[i+8] = flux/p.fractions[k])
        p.lod > 0 && (grid[i+9] = p.lod/scale)
    end
    return nothing
end

"""Fit the translation and common complex scale of each ordered satellite square."""
@algorithm SatelliteGridF64 begin
    label = "satellite-grid-f64"
    """Radii in lambda/D and single-order flux fractions per square. Zero disables
    a flux or angular calibration. Reject inconsistent geometry by RMS in pixels."""
    @configuration SatelliteGridF64Configuration begin
        radii_lod::Vector{Float64} => graph_rebuild
        spot_fractions::Vector{Float64} => graph_rebuild
        max_residual_px::Float64 => graph_rebuild
        lambda_over_d_mas::Float64 => graph_rebuild
    end
    ports(configuration) = (
        input(:orders, Float64, (40 * length(configuration.radii_lod),), SATELLITE_ORDERS_V1),
        output(:grid, Float64, (9 * length(configuration.radii_lod),), SATELLITE_GRID_V1;
            metadata_from=:orders),
    )
    prepare(configuration) = begin
        radii = configuration.radii_lod
        fractions = configuration.spot_fractions
        limit, lod = configuration.max_residual_px, configuration.lambda_over_d_mas
        !isempty(radii) && length(fractions) == length(radii) &&
            all(x -> 0 < x < Inf, radii) && all(x -> 0 <= x < 1, fractions) &&
            0 < limit < Inf && 0 <= lod < Inf || throw(ArgumentError("invalid satellite grid"))
        (; radii=copy(radii), fractions=copy(fractions), limit, lod)
    end
    process!(plan) = begin
        _satellite_grid!(grid, plan, orders)
    end
end

_satellite_inner(a, b) = sum(i -> real(conj(a[i])*b[i]), 1:4)
_satellite_complex(v) = ntuple(i -> complex(v[2i-1], v[2i]), 4)

function _satellite_reference(c)
    n = length(c.healthy_excursion)
    all(v -> length(v) == 8 && all(isfinite, v), (c.cosine, c.sine, c.intensity)) &&
        n == length(c.healthy_residual) && 1/(n+1) <= c.probability < 1 &&
        all(v -> issorted(v) && all(x -> 0 <= x < Inf, v),
            (c.healthy_excursion, c.healthy_residual)) && 0 < c.families <= typemax(Int) ÷ 40 ||
        throw(ArgumentError("invalid reference calibration"))
    u, v, d = _satellite_complex.((c.cosine, c.sine, c.intensity))
    cc, cs, ss = _satellite_inner(u,u), _satellite_inner(u,v), _satellite_inner(v,v)
    det = cc*ss - cs^2
    det > sqrt(eps())*cc*ss || throw(ArgumentError("degenerate quadratures"))
    contraction = 2sqrt(_satellite_inner(d,d))/sqrt(2det/(cc+ss+hypot(cc-ss, 2cs)))
    contraction < 1 || throw(ArgumentError("ambiguous reference field"))
    return (; u, v, d, cc, cs, ss, det, contraction, c.probability,
        excursions=copy(c.healthy_excursion), residuals=copy(c.healthy_residual))
end

function _satellite_reference!(health, p, orders, grid)
    fill!(health, NaN)
    health[1] = 0
    iszero(grid[1]) && all(i -> iszero(orders[10i+8]), 0:3) || return nothing
    z = ntuple(i -> complex(orders[10i-1], orders[10i]), 4)
    a = b = 0.0
    for _ in 1:64
        target = z .- (a^2+b^2) .* p.d
        x, y = _satellite_inner(p.u, target), _satellite_inner(p.v, target)
        previous = (a, b)
        a, b = (x*p.ss-y*p.cs)/p.det, (y*p.cc-x*p.cs)/p.det
        hypot(a-previous[1], b-previous[2]) < 1e-10 || continue
        gain = hypot(a,b)
        if gain <= eps(Float32)
            gain = a = b = 0.0
        end
        phase = iszero(gain) ? NaN : atan(b,a)
        r = z .- (gain^2 .* p.d .+ a .* p.u .+ b .* p.v)
        residual = sqrt(_satellite_inner(r,r)/p.cc)
        excursion = iszero(gain) ? 1.0 : abs(gain*cis(phase)-1)
        isfinite(residual) && isfinite(excursion) || return nothing
        tail(v, t) = (length(v)+2-searchsortedfirst(v,t))/(length(v)+1)
        fp, rp = tail(p.excursions, excursion), tail(p.residuals, residual)
        health[1] = rp <= p.probability ? 3 : fp <= p.probability ? 2 : 1
        health[2], health[3], health[4] = gain, phase, residual
        health[5], health[6], health[7], health[8] = p.contraction, excursion, fp, rp
        break
    end
    return nothing
end

"""Fit a passive complex SCC reference and score against independent healthy data."""
@algorithm SatelliteReferenceF64 begin
    label = "satellite-reference-f64"
    """Four interleaved real, imaginary coefficients per probe and sorted empirical scores."""
    @configuration SatelliteReferenceF64Configuration begin
        families::Int => graph_rebuild
        cosine::Vector{Float64} => graph_rebuild
        sine::Vector{Float64} => graph_rebuild
        intensity::Vector{Float64} => graph_rebuild
        healthy_excursion::Vector{Float64} => graph_rebuild
        healthy_residual::Vector{Float64} => graph_rebuild
        probability::Float64 => graph_rebuild
    end
    ports(configuration) = (
        input(:orders, Float64, (40 * configuration.families,), SATELLITE_ORDERS_V1),
        input(:grid, Float64, (9 * configuration.families,), SATELLITE_GRID_V1),
        output(:health, Float64, (8,), SATELLITE_REFERENCE_V1; metadata_from=:grid),
    )
    prepare(configuration) = begin
        _satellite_reference(configuration)
    end
    process!(plan) = begin
        _satellite_reference!(health, plan, orders, grid)
    end
end
