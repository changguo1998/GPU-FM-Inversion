module MT

"""
    sdr_to_mt(strike::Float64, dip::Float64, rake::Float64) -> Vector{Float64}

Convert strike/dip/rake (degrees) to a pure double-couple 6-component moment tensor
`[Mxx, Myy, Mzz, Mxy, Mxz, Myz]`. Angle domains: strike ∈ [0,360), dip ∈ [0,90],
rake ∈ [-90,90].
"""
function sdr_to_mt(strike::Float64, dip::Float64, rake::Float64)::Vector{Float64}
    return sdr_to_mt(strike, dip, rake, 0.0, 0.0)
end

"""
    sdr_to_mt(strike::Float64, dip::Float64, rake::Float64, iso::Float64, clvd::Float64) -> Vector{Float64}

Convert SDR (degrees) and dimensionless Zhu & Ben-Zion (2013) non-DC parameters
`iso` (ζ ∈ [-1, 1]) and `clvd` (χ ∈ [-0.5, 0.5]) to a 6-component NED moment tensor.
"""
function sdr_to_mt(
    strike::Float64,
    dip::Float64,
    rake::Float64,
    iso::Float64,
    clvd::Float64,
)::Vector{Float64}
    (!isfinite(iso) || iso < -1.0 || iso > 1.0) &&
        throw(ArgumentError("iso must be finite and in [-1.0, 1.0], got $iso"))
    (!isfinite(clvd) || clvd < -0.5 || clvd > 0.5) &&
        throw(ArgumentError("clvd must be finite and in [-0.5, 0.5], got $clvd"))

    s = deg2rad(strike)
    d = deg2rad(dip)
    r = deg2rad(rake)

    sin_s = sin(s)
    cos_s = cos(s)
    sin_d = sin(d)
    cos_d = cos(d)
    sin_r = sin(r)
    cos_r = cos(r)

    sin_2s = sin(2s)
    cos_2s = cos(2s)
    sin_2d = sin(2d)
    cos_2d = cos(2d)

    dc_xx = -(sin_2s * sin_d * cos_r + sin_s^2 * sin_2d * sin_r)
    dc_yy = sin_2s * sin_d * cos_r - cos_s^2 * sin_2d * sin_r
    dc_zz = sin_2d * sin_r
    dc_xy = cos_2s * sin_d * cos_r + 0.5 * sin_2s * sin_2d * sin_r
    dc_xz = -(cos_s * cos_d * cos_r + sin_s * cos_2d * sin_r)
    dc_yz = -(sin_s * cos_d * cos_r - cos_s * cos_2d * sin_r)

    if iso == 0.0 && clvd == 0.0
        return [dc_xx, dc_yy, dc_zz, dc_xy, dc_xz, dc_yz]
    end

    # Null axis b = n × u in NED.
    bx = cos_d * cos_r * sin_s - sin_r * cos_s
    by = -cos_d * cos_r * cos_s - sin_r * sin_s
    bz = -sin_d * cos_r

    sqrt3 = sqrt(3.0)
    inv_sqrt3 = 1.0 / sqrt3
    clvd_xx = (1.0 - 3.0 * bx * bx) * inv_sqrt3
    clvd_yy = (1.0 - 3.0 * by * by) * inv_sqrt3
    clvd_zz = (1.0 - 3.0 * bz * bz) * inv_sqrt3
    clvd_xy = -sqrt3 * bx * by
    clvd_xz = -sqrt3 * bx * bz
    clvd_yz = -sqrt3 * by * bz

    w_dev = sqrt(max(0.0, 1.0 - iso * iso))
    w_dc = w_dev * sqrt(max(0.0, 1.0 - clvd * clvd))
    w_clvd = w_dev * clvd
    w_iso = iso * sqrt(2.0 / 3.0)

    Mxx = w_dc * dc_xx + w_clvd * clvd_xx + w_iso
    Myy = w_dc * dc_yy + w_clvd * clvd_yy + w_iso
    Mzz = w_dc * dc_zz + w_clvd * clvd_zz + w_iso
    Mxy = w_dc * dc_xy + w_clvd * clvd_xy
    Mxz = w_dc * dc_xz + w_clvd * clvd_xz
    Myz = w_dc * dc_yz + w_clvd * clvd_yz

    return [Mxx, Myy, Mzz, Mxy, Mxz, Myz]
end

"""
    sdr_to_mt_batch(strikes::Vector{Float64}, dips::Vector{Float64}, rakes::Vector{Float64}) -> Matrix{Float64}

Convert multiple strike/dip/rake combinations (degrees) to pure DC moment tensors.
Returns a `[6, N]` matrix, one `[Mxx, Myy, Mzz, Mxy, Mxz, Myz]` column per input.
"""
function sdr_to_mt_batch(
    strikes::Vector{Float64},
    dips::Vector{Float64},
    rakes::Vector{Float64},
)::Matrix{Float64}
    n = length(strikes)
    @assert length(dips) == n && length(rakes) == n "All input vectors must have the same length"
    result = Matrix{Float64}(undef, 6, n)
    for i in 1:n
        result[:, i] .= sdr_to_mt(strikes[i], dips[i], rakes[i])
    end
    return result
end

"""
    sdr_to_mt_batch(strikes, dips, rakes, isos, clvds) -> Matrix{Float64}

Convert multiple SDR (degrees) and `(iso, clvd)` combinations to moment tensors.
Returns a `[6, N]` matrix, one `[Mxx, Myy, Mzz, Mxy, Mxz, Myz]` column per input.
"""
function sdr_to_mt_batch(
    strikes::Vector{Float64},
    dips::Vector{Float64},
    rakes::Vector{Float64},
    isos::Vector{Float64},
    clvds::Vector{Float64},
)::Matrix{Float64}
    n = length(strikes)
    @assert length(dips) == n && length(rakes) == n && length(isos) == n && length(clvds) == n "All input vectors must have the same length"
    result = Matrix{Float64}(undef, 6, n)
    for i in 1:n
        result[:, i] .= sdr_to_mt(strikes[i], dips[i], rakes[i], isos[i], clvds[i])
    end
    return result
end

export sdr_to_mt, sdr_to_mt_batch

end # module
