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

const MAGNITUDE_METHODS = ("rms_median", "rms_mean", "lsq_median", "lsq_global")

function _mean(vals::Vector{Float64})::Float64
    return sum(vals) / length(vals)
end

function _median(vals::Vector{Float64})::Float64
    s = sort(vals)
    n = length(s)
    mid = fld(n, 2)
    return isodd(n) ? s[mid + 1] : 0.5 * (s[mid] + s[mid + 1])
end

function _sample_std(vals::Vector{Float64})::Float64
    n = length(vals)
    n >= 2 || return 0.0
    mu = _mean(vals)
    acc = 0.0
    for v in vals
        d = v - mu
        acc += d * d
    end
    return sqrt(acc / (n - 1))
end

"""
    scalar_moment(mt::AbstractVector{<:Real}) -> Float64

Compute Silver & Jordan (1982) scalar seismic moment from a 6-component symmetric
moment tensor `[Mxx, Myy, Mzz, Mxy, Mxz, Myz]`: `sqrt(sum(M_ij^2) / 2)`.
"""
function scalar_moment(mt::AbstractVector{<:Real})::Float64
    length(mt) == 6 ||
        throw(ArgumentError("moment tensor must have 6 components, got $(length(mt))"))
    m1 = Float64(mt[1])
    m2 = Float64(mt[2])
    m3 = Float64(mt[3])
    m4 = Float64(mt[4])
    m5 = Float64(mt[5])
    m6 = Float64(mt[6])
    return sqrt(0.5 * (m1 * m1 + m2 * m2 + m3 * m3 + 2.0 * (m4 * m4 + m5 * m5 + m6 * m6)))
end

"""
    moment_to_mw(m0::Real) -> Float64

Convert scalar seismic moment `m0` (N·m) to moment magnitude Mw via Hanks & Kanamori (1979).
"""
function moment_to_mw(m0::Real)::Float64
    val = Float64(m0)
    (isfinite(val) && val > 0.0) ||
        throw(ArgumentError("scalar moment must be finite and positive, got $m0"))
    return (2.0 / 3.0) * (log10(val) - 9.1)
end

"""
    mw_to_moment(mw::Real) -> Float64

Convert moment magnitude `mw` to scalar seismic moment M0 (N·m) via Hanks & Kanamori (1979).
"""
function mw_to_moment(mw::Real)::Float64
    val = Float64(mw)
    isfinite(val) || throw(ArgumentError("moment magnitude must be finite, got $mw"))
    return 10.0^(1.5 * val + 9.1)
end

"""
    normalize_magnitude_method(method::Union{AbstractString, Symbol}) -> String

Normalize and validate a magnitude estimation method name against `MAGNITUDE_METHODS`.
"""
function normalize_magnitude_method(method::Union{AbstractString, Symbol})::String
    m = lowercase(strip(string(method)))
    m in MAGNITUDE_METHODS || throw(
        ArgumentError("unknown magnitude method '$method'; expected one of $MAGNITUDE_METHODS"),
    )
    return m
end

"""
    estimate_magnitude(obs_energy, syn_energy, dot_obs_syn; method="rms_median", gf_moment=1.0)

Estimate scalar seismic moment (N·m) and moment magnitude Mw from lag-aligned phase
energies and inner products relative to a unit-MT synthetic generated with reference
moment `gf_moment` (N·m). Supported methods: `rms_median`, `rms_mean`, `lsq_median`,
`lsq_global`.
"""
function estimate_magnitude(
    obs_energy::AbstractVector{<:Real},
    syn_energy::AbstractVector{<:Real},
    dot_obs_syn::AbstractVector{<:Real};
    method::Union{AbstractString, Symbol} = "rms_median",
    gf_moment::Real = 1.0,
)
    n = length(obs_energy)
    (length(syn_energy) == n && length(dot_obs_syn) == n) ||
        throw(ArgumentError("obs_energy, syn_energy, and dot_obs_syn must have equal lengths"))
    ref = Float64(gf_moment)
    (isfinite(ref) && ref > 0.0) ||
        throw(ArgumentError("gf_moment must be finite and positive, got $gf_moment"))
    m = normalize_magnitude_method(method)
    log10_ref = log10(ref)

    if m == "rms_median" || m == "rms_mean"
        log10_scales = Float64[]
        mws = Float64[]
        for i in 1:n
            oe = Float64(obs_energy[i])
            se = Float64(syn_energy[i])
            (isfinite(oe) && isfinite(se) && oe > 0.0 && se > 0.0) || continue
            ls = 0.5 * (log10(oe) - log10(se))
            push!(log10_scales, ls)
            push!(mws, (2.0 / 3.0) * (log10_ref + ls - 9.1))
        end
        if isempty(log10_scales)
            return (
                scalar_moment = NaN,
                magnitude = NaN,
                magnitude_std = NaN,
                n_used = 0,
                method = m,
            )
        end
        agg_ls = m == "rms_median" ? _median(log10_scales) : _mean(log10_scales)
        log10_m0 = log10_ref + agg_ls
        return (
            scalar_moment = 10.0^log10_m0,
            magnitude = (2.0 / 3.0) * (log10_m0 - 9.1),
            magnitude_std = _sample_std(mws),
            n_used = length(log10_scales),
            method = m,
        )
    elseif m == "lsq_median"
        log10_scales = Float64[]
        mws = Float64[]
        for i in 1:n
            oe = Float64(obs_energy[i])
            se = Float64(syn_energy[i])
            d = Float64(dot_obs_syn[i])
            (isfinite(oe) && isfinite(se) && isfinite(d) && oe > 0.0 && se > 0.0 && d > 0.0) ||
                continue
            ls = log10(d) - log10(se)
            push!(log10_scales, ls)
            push!(mws, (2.0 / 3.0) * (log10_ref + ls - 9.1))
        end
        if isempty(log10_scales)
            return (
                scalar_moment = NaN,
                magnitude = NaN,
                magnitude_std = NaN,
                n_used = 0,
                method = m,
            )
        end
        log10_m0 = log10_ref + _median(log10_scales)
        return (
            scalar_moment = 10.0^log10_m0,
            magnitude = (2.0 / 3.0) * (log10_m0 - 9.1),
            magnitude_std = _sample_std(mws),
            n_used = length(log10_scales),
            method = m,
        )
    else # "lsq_global"
        sum_dot = 0.0
        sum_se = 0.0
        n_used = 0
        pos_mws = Float64[]
        for i in 1:n
            oe = Float64(obs_energy[i])
            se = Float64(syn_energy[i])
            d = Float64(dot_obs_syn[i])
            (isfinite(oe) && isfinite(se) && isfinite(d) && oe > 0.0 && se > 0.0) || continue
            sum_dot += d
            sum_se += se
            n_used += 1
            if d > 0.0
                push!(pos_mws, (2.0 / 3.0) * (log10_ref + log10(d) - log10(se) - 9.1))
            end
        end
        if n_used == 0 || !isfinite(sum_dot) || !isfinite(sum_se) || sum_se <= 0.0 || sum_dot <= 0.0
            return (
                scalar_moment = NaN,
                magnitude = NaN,
                magnitude_std = NaN,
                n_used = n_used,
                method = m,
            )
        end
        log10_m0 = log10_ref + log10(sum_dot) - log10(sum_se)
        return (
            scalar_moment = 10.0^log10_m0,
            magnitude = (2.0 / 3.0) * (log10_m0 - 9.1),
            magnitude_std = isempty(pos_mws) ? NaN : _sample_std(pos_mws),
            n_used = n_used,
            method = m,
        )
    end
end

export sdr_to_mt, sdr_to_mt_batch
export MAGNITUDE_METHODS, scalar_moment, moment_to_mw, mw_to_moment
export normalize_magnitude_method, estimate_magnitude

end # module
