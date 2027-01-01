"""
    AperturePhotometryPlan(image_size, predictions_xy; search_px, aperture_px,
                           background_px, min_snr, min_minor_px, saturation, carrier_xy=())

Prepare any nonempty set of disjoint apertures at one-based x,y pairs in a
flat vector. Radii and minimum RMS width are pixels. Saturation is in camera
units (zero disables the cut). An optional carrier uses cycles per pixel.
"""
struct AperturePhotometryPlan{T<:AbstractFloat} <: AbstractAlgorithmPlan
    shape::Tuple{Int,Int}
    predictions::Vector{NTuple{2,T}}
    carrier::NTuple{2,T}
    search::T
    aperture::T
    background::T
    snr::T
    minor::T
    saturation::T
end

function AperturePhotometryPlan(image_size, predictions_xy; search_px, aperture_px,
        background_px, min_snr, min_minor_px, saturation, carrier_xy=())
    rows, cols = image_size
    Base.require_one_based_indexing(predictions_xy)
    s, a, b, snr, minor, sat = promote(float(search_px), float(aperture_px),
        float(background_px), float(min_snr), float(min_minor_px), float(saturation))
    T = typeof(s)
    all(isfinite, (s, a, b, snr, minor, sat)) && s >= 1 && a >= 1 && b >= a+1 &&
        snr > 0 && 0 <= minor < a && sat >= 0 &&
        !isempty(predictions_xy) && iseven(length(predictions_xy)) ||
        throw(ArgumentError("invalid photometry apertures"))
    predictions = [(T(predictions_xy[i]), T(predictions_xy[i+1]))
        for i in 1:2:length(predictions_xy)]
    for (i, (x, y)) in enumerate(predictions)
        1+s+b <= x <= cols-(s+b) && 1+s+b <= y <= rows-(s+b) ||
            throw(ArgumentError("clipped photometry aperture"))
        for j in 1:i-1
            u, v = predictions[j]
            hypot(x-u, y-v) > 2(s+b) || throw(ArgumentError("overlapping apertures"))
        end
    end
    isempty(carrier_xy) || length(carrier_xy) == 2 || throw(ArgumentError("invalid carrier"))
    carrier = isempty(carrier_xy) ? (zero(T), zero(T)) : Tuple(T.(carrier_xy))
    isempty(carrier_xy) || 0 < maximum(abs, carrier) < 0.5 ||
        throw(ArgumentError("unresolved carrier"))
    return AperturePhotometryPlan(image_size, predictions, carrier,
        s, a, b, snr, minor, iszero(sat) ? T(Inf) : sat)
end

_aperture_span(x, r) = ceil(Int, x-r):floor(Int, x+r)

# Fit F-U on DC, U, cosine and sine in that order. Remove the first two
# columns by centering and a Schur complement. Keep the signed sine convention.
function _aperture_carrier!(out, i, p::AperturePhotometryPlan{T}, u, f, x, y, flux, bg) where {T}
    isnothing(f) && return 8
    n = 0
    sc = ss = sd = cc = cs = s2 = cd = sd2 = tt = tc = ts = td = zero(T)
    kx, ky = p.carrier
    for j in _aperture_span(x, p.aperture), r in _aperture_span(y, p.aperture)
        (j-x)^2 + (r-y)^2 <= p.aperture^2 || continue
        value = T(f[r,j])
        isfinite(value) || return 1
        value < p.saturation || return 2
        d = value - T(u[r,j])
        t = T(u[r,j]) - bg
        s, c = sincospi(2 * (kx*(j-1) + ky*(r-1)))
        n += 1
        sc += c
        ss += s
        sd += d
        cc += c*c
        cs += c*s
        s2 += s*s
        cd += c*d
        sd2 += s*d
        tt += t*t
        tc += t*c
        ts += t*s
        td += t*d
    end
    cc -= sc*sc/n
    cs -= sc*ss/n
    s2 -= ss*ss/n
    cd -= sc*sd/n
    sd2 -= ss*sd/n
    tc -= flux*sc/n
    ts -= flux*ss/n
    td -= flux*sd/n
    variance = tt - flux^2/n
    variance > eps(T)*tt || return 5
    cc -= tc*tc/variance
    cs -= tc*ts/variance
    s2 -= ts*ts/variance
    cd -= tc*td/variance
    sd2 -= ts*td/variance
    det = cc*s2 - cs^2
    det > sqrt(eps(T))*n^2 || return 5
    z = complex(cd*s2 - sd2*cs, cd*cs - sd2*cc) / det * (n/flux)
    isfinite(z) || return 1
    out[i+9], out[i+10] = real(z), imag(z)
    return 0
end

# Iterate in column order so tied peaks and the online variance are reproducible.
@inline function _aperture_pixels(image, x, y, radius)
    return ((j, r, image[r,j], (j-x)^2 + (r-y)^2)
        for j in _aperture_span(x, radius) for r in _aperture_span(y, radius)
        if (j-x)^2 + (r-y)^2 <= radius^2)
end

@inline function _aperture_peak(u, p, px, py)
    T = typeof(p.search)
    x, y, peak = px, py, T(-Inf)
    for (j, r, pixel, _) in _aperture_pixels(u, px, py, p.search)
        v = T(pixel)
        isfinite(v) || return 1, x, y
        v < p.saturation || return 2, x, y
        if v > peak
            x, y, peak = T(j), T(r), v
        end
    end
    return 0, x, y
end

@inline function _aperture_background(u, p, x, y)
    T = typeof(p.search)
    bg = moment = zero(T)
    nbg = 0
    for (_, _, pixel, d2) in _aperture_pixels(u, x, y, p.background)
        v = T(pixel)
        isfinite(v) || return 1, bg, moment, nbg
        v < p.saturation || return 2, bg, moment, nbg
        d2 > p.aperture^2 || continue
        nbg += 1
        delta = v - bg
        bg += delta/nbg
        moment += delta*(v-bg)
    end
    return 0, bg, moment, nbg
end

@inline function _add_aperture_pixel(sums, v, dx, dy)
    flux, w, sx, sy, xx, yy, xy = sums
    weight = max(zero(v), v)
    return (flux + v, w + weight, sx + weight*dx, sy + weight*dy,
        xx + weight*dx^2, yy + weight*dy^2, xy + weight*dx*dy)
end

@inline function _aperture_moments(u, p, x, y, bg)
    n = 0
    sums = ntuple(_ -> zero(bg), Val(7))
    for (j, r, pixel, _) in _aperture_pixels(u, x, y, p.aperture)
        n += 1
        sums = _add_aperture_pixel(sums, typeof(bg)(pixel) - bg, j-x, r-y)
    end
    return n, sums
end

@inline function _aperture_statistics(u, p, x, y)
    code, bg, moment, nbg = _aperture_background(u, p, x, y)
    if !iszero(code)
        return code, bg, moment, nbg, 0, ntuple(_ -> zero(bg), Val(7))
    end
    n, sums = _aperture_moments(u, p, x, y, bg)
    return code, bg, moment, nbg, n, sums
end

function _measure_aperture!(out, i, p, u, f, (px, py), ::Val{carrier}=Val(true), publish=true) where {carrier}
    T = typeof(p.search)
    code, x, y = _aperture_peak(u, p, px, py)
    iszero(code) || return code
    for iteration in 1:4
        code, bg, moment, nbg, n, sums = _aperture_statistics(u, p, x, y)
        iszero(code) || return code
        flux, w, sx, sy, xx, yy, xy = sums
        err = sqrt(max(zero(T), moment/(nbg-1)) * n * (1 + T(n)/nbg))
        all(isfinite, (flux, w, err)) || return 1
        flux > p.snr*err && w > 0 || return 3
        dx, dy = sx/w, sy/w
        cx, cy = x+dx, y+dy
        hypot(cx-px, cy-py) <= p.search || return 4
        if iteration == 4 || hypot(dx, dy) < 1e-4
            a, b, c = xx/w-dx^2, yy/w-dy^2, xy/w-dx*dy
            mid, half = (a+b)/2, hypot((a-b)/2, c)
            isfinite(mid) && mid > half || return 5
            minor = sqrt(mid-half)
            minor >= p.minor || return 6
            publish || return 0
            out[i+2], out[i+3], out[i+4], out[i+5] = cx, cy, flux, err
            out[i+6], out[i+7] = sqrt(mid+half), minor
            if carrier
                out[i+8] = _aperture_carrier!(out, i, p, u, f, x, y, flux, bg)
            end
            return 0
        end
        x, y = cx, cy
    end
    return 5
end

"""
    measure_apertures!(out, plan, image, paired=nothing)

Measure calibrated apertures independently of square geometry and camera
history. Each ten-element block holds status, x, y, flux, flux error, major
and minor RMS widths, carrier status and the real and imaginary parts of
the normalized harmonic of paired minus image. Status codes follow
SATELLITE_ORDERS_V1. Unavailable values are NaN.
"""
function measure_apertures!(out::AbstractVector{T}, p::AperturePhotometryPlan{T},
        image::AbstractMatrix, paired::Union{Nothing,AbstractMatrix}=nothing) where {T}
    Base.require_one_based_indexing(out, image)
    length(out) == 10length(p.predictions) && size(image) == p.shape ||
        throw(DimensionMismatch("photometry buffer shape"))
    Base.mightalias(out, image) && throw(ArgumentError("output aliases image"))
    if !isnothing(paired)
        Base.require_one_based_indexing(paired)
        size(paired) == p.shape || throw(DimensionMismatch("paired image shape"))
        Base.mightalias(out, paired) && throw(ArgumentError("output aliases paired image"))
    end
    _measure_apertures!(out, p, image, paired)
    return out
end

function _measure_apertures!(out, p, image, paired)
    fill!(out, NaN)
    f = all(iszero, p.carrier) ? nothing : paired
    for (k, prediction) in enumerate(p.predictions)
        i = 10(k-1)
        out[i+8] = 7
        out[i+1] = isnothing(image) ? 7 : _measure_aperture!(out, i, p, image, f, prediction)
    end
    return nothing
end

# Predict in one-based detector coordinates. Properties are absolute relative to
# the frozen configuration, so repeated updates cannot accumulate rounding drift.
struct WindowedPhotometry{T} <: AbstractAlgorithmPlan
    initial::AperturePhotometryPlan{T}
    active::AperturePhotometryPlan{T}
    transform::NamedTuple{(:dx,:dy,:cosine,:sine),NTuple{4,T}}
end

function property_schema(::Type{WindowedPhotometry{T}}) where {T}
    return (
        runtime_property(0, :dx, T; default=zero(T), description="Column intercept", unit="px"),
        runtime_property(1, :dy, T; default=zero(T), description="Row intercept", unit="px"),
        runtime_property(2, :cosine, T; default=one(T), description="Scale times cosine", unit="1"),
        runtime_property(3, :sine, T; default=zero(T), description="Scale times sine", unit="1"),
    )
end
property_values(plan::WindowedPhotometry) = plan.transform

function replace_properties(plan::WindowedPhotometry{T},
        values::NamedTuple{(:dx,:dy,:cosine,:sine),NTuple{4,T}}) where {T}
    (; dx, dy, cosine, sine) = values
    0 < hypot(cosine, sine) < Inf || throw(ArgumentError("degenerate aperture transform"))
    base = plan.initial
    xy = Vector{T}(undef, 2length(base.predictions))
    for (k, (x,y)) in enumerate(base.predictions)
        xy[2k-1] = fma(cosine, x, fma(-sine, y, dx))
        xy[2k] = fma(sine, x, fma(cosine, y, dy))
    end
    updated = AperturePhotometryPlan(base.shape, xy; search_px=base.search,
        aperture_px=base.aperture, background_px=base.background, min_snr=base.snr,
        min_minor_px=base.minor, saturation=isfinite(base.saturation) ? base.saturation : zero(T))
    return WindowedPhotometry(base, updated, values)
end

function _image_apertures(c, pixel)
    pixel === UInt16 && !(c.saturation > 0) &&
        throw(ArgumentError("declare the ADC saturation threshold"))
    base = AperturePhotometryPlan(c.image_size, c.predictions_xy; c.search_px, c.aperture_px,
        c.background_px, c.min_snr, c.min_minor_px, c.saturation)
    return WindowedPhotometry(base, base, (; dx=0.0, dy=0.0, cosine=1.0, sine=0.0))
end

function _image_photometry!(out, p, image)
    fill!(out, NaN)
    for (k, prediction) in enumerate(p.predictions)
        i = 7(k-1)
        out[i+1] = _measure_aperture!(out, i, p, image, nothing, prediction, Val(false))
    end
    return nothing
end

for (suffix, label, pixel) in ((:F32, "aperture-photometry-f32", Float32),
        (:U16, "aperture-photometry-u16", UInt16))
    declaration = Symbol(:AperturePhotometry, suffix)
    configuration_type = Symbol(declaration, :Configuration)
    @eval begin
        """Measure centroid, flux, background error and RMS widths per aperture on one image."""
        @algorithm $declaration begin
            label = $label
            properties = :runtime
            """One-based x,y predictions, search and aperture radii, background outer radius
            and minor width in pixels. Saturation is in camera units. Zero disables it on Float32."""
            @configuration $configuration_type begin
                image_size::NTuple{2,Int} => graph_rebuild
                input_schema::String => graph_rebuild
                predictions_xy::Vector{Float64} => graph_rebuild
                search_px::Float64 => graph_rebuild
                aperture_px::Float64 => graph_rebuild
                background_px::Float64 => graph_rebuild
                min_snr::Float64 => graph_rebuild
                min_minor_px::Float64 => graph_rebuild
                saturation::Float64 => graph_rebuild
            end
            ports(configuration) = (
                input(:image, $pixel, configuration.image_size, configuration.input_schema),
                output(:apertures, Float64, (7 * div(length(configuration.predictions_xy), 2),),
                    APERTURE_PHOTOMETRY_V1; metadata_from=:image),
            )
            prepare(configuration) = begin
                _image_apertures(configuration, $pixel)
            end
            process!(plan) = begin
                _image_photometry!(apertures, plan.active, image)
            end
        end
    end
end
