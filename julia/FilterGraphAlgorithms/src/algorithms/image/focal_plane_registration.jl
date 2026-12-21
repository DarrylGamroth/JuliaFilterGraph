# Reference coordinates are ordered, known correspondences in λ/D. Centering
# allows off-axis and asymmetric constellations. No reflection or shear is fit.
function _registration_plan(c)
    xy = c.reference_xy_lod
    length(xy) >= 4 && iseven(length(xy)) && all(isfinite, xy) &&
        0 < c.max_residual_px < Inf && 0 <= c.spot_fraction < 1 &&
        0 <= c.lambda_over_d_mas < Inf || throw(ArgumentError("invalid registration calibration"))
    points = [complex(xy[i], xy[i+1]) for i in 1:2:length(xy)]
    allunique(points) || throw(ArgumentError("repeated reference point"))
    origin = sum(points)/length(points)
    offsets = points .- origin
    power = sum(abs2, offsets)
    0 < power < Inf || throw(ArgumentError("degenerate reference pattern"))
    return (; origin, offsets, power, c.max_residual_px, c.spot_fraction, c.lambda_over_d_mas)
end

function _registration!(out, p, apertures)
    fill!(out, NaN)
    out[1] = 1
    n = length(p.offsets)
    center = zero(p.origin)
    flux = zero(real(center))
    for k in eachindex(p.offsets)
        i = 7(k-1)
        iszero(apertures[i+1]) && apertures[i+4] > 0 || return nothing
        center += complex(apertures[i+2], apertures[i+3])
        flux += apertures[i+4]
    end
    center /= n
    flux /= n
    cross = zero(center)
    for k in eachindex(p.offsets)
        i = 7(k-1)
        point = complex(apertures[i+2], apertures[i+3])
        cross += conj(p.offsets[k]) * (point-center)
    end
    axis = cross / p.power
    scale = abs(axis)
    origin = center - axis * p.origin
    isfinite(origin) && 0 < scale < Inf && isfinite(flux) || return nothing
    residual = zero(scale)
    for k in eachindex(p.offsets)
        i = 7(k-1)
        point = complex(apertures[i+2], apertures[i+3])
        residual += abs2((point-center) - axis * p.offsets[k])
    end
    rms = sqrt(residual/n)
    isfinite(rms) && isfinite(p.lambda_over_d_mas/scale) &&
        (iszero(p.spot_fraction) || isfinite(flux/p.spot_fraction)) || return nothing
    out[6] = rms
    if rms > p.max_residual_px
        out[1] = 2
        return nothing
    end
    out[1], out[2], out[3] = 0, real(origin), imag(origin)
    out[4], out[5], out[7] = scale, rad2deg(angle(axis)), flux
    p.spot_fraction > 0 && (out[8] = flux/p.spot_fraction)
    p.lambda_over_d_mas > 0 && (out[9] = p.lambda_over_d_mas/scale)
    return nothing
end

"""Fit translation, isotropic scale and rotation to two or more measured aperture centroids."""
@algorithm FocalPlaneRegistrationF64 begin
    label = "focal-plane-registration-f64"
    """Ordered x,y pairs in λ/D relative to the star. Zero disables either the common
    single-spot flux calibration or the angular calibration. RMS tolerance is in pixels."""
    @configuration FocalPlaneRegistrationF64Configuration begin
        reference_xy_lod::Vector{Float64} => graph_rebuild
        max_residual_px::Float64 => graph_rebuild
        spot_fraction::Float64 => graph_rebuild
        lambda_over_d_mas::Float64 => graph_rebuild
    end
    ports(configuration) = (
        input(:apertures, Float64, (7 * div(length(configuration.reference_xy_lod), 2),),
            APERTURE_PHOTOMETRY_V1),
        output(:registration, Float64, (9,), FOCAL_PLANE_REGISTRATION_V1; metadata_from=:apertures),
    )
    prepare(configuration) = begin
        _registration_plan(configuration)
    end
    process!(plan) = begin
        _registration!(registration, plan, apertures)
    end
end
