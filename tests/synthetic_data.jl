#!/usr/bin/env julia
#
# synthetic_data.jl — Generate synthetic test data as plain files.
#
# Far-field P/S waves in a two-layer half-space (upper 0–20 km vp=6/vs=4,
# lower vp=8/vs=6). GF = delta impulses at direct + interface-reflected
# arrivals, scaled by A_const / r² / v³ with full MT radiation pattern and
# normal-incidence reflection coefficients. Observed = (GF * MT) ⊗ STF + noise whose
# standard deviation is 1% of the clean direct-P window RMS,
# STF a Gaussian (configurable σ, default 0.2 s). Source at origin, depth =
# 10 km; stations placed randomly around it.
#
# Outputs: stations.txt (station_id lat lon), {net}.{sta}.{ch}.dat (one column
# per waveform), phases.txt (station_id P_time S_time).
#
# Usage: julia tests/synthetic_data.jl [outdir] [--strike 30 --dip 60 --rake 90
# --nsta 6 --stf-sigma 0.0(delta)]. Deterministic (seed 42); overwrites files.

using Random
using Dates

# Key constants

const DEFAULT_N_STATION = 12
const DEFAULT_NPTS = 2000
const DEFAULT_DT = 0.01
const DEFAULT_STRIKE = 30.0
const DEFAULT_DIP = 60.0
const DEFAULT_RAKE = 90.0
const DEFAULT_EVENT_LAT = 0.0
const DEFAULT_EVENT_LON = 0.0
const DEFAULT_EVENT_DEPTH = 10.0  # km
const DEFAULT_ISO = 0.0
const DEFAULT_CLVD = 0.0
const DEFAULT_ORIGIN_SHIFT = 0.0  # s
const AMPLITUDE_SCALE = 1.0e6    # A_const
const DEFAULT_STF_SIGMA = 0.2   # Gaussian source time function σ (seconds), 0 to disable
const DEFAULT_NOISE_RATIO = 0.01  # noise σ relative to clean direct-P window RMS

# CLI parsing

_outdir = "."
_n_station = DEFAULT_N_STATION
_npts = DEFAULT_NPTS
_dt = DEFAULT_DT
_strike = DEFAULT_STRIKE
_dip = DEFAULT_DIP
_rake = DEFAULT_RAKE
_event_lat = DEFAULT_EVENT_LAT
_event_lon = DEFAULT_EVENT_LON
_event_depth = DEFAULT_EVENT_DEPTH
_iso = DEFAULT_ISO
_clvd = DEFAULT_CLVD
_origin_shift = DEFAULT_ORIGIN_SHIFT
_stf_sigma = DEFAULT_STF_SIGMA
_moment_scale = nothing

let
    local i = 1
    local od = _outdir
    local ns = _n_station
    local np = _npts
    local d = _dt
    local sk = _strike
    local dp = _dip
    local rk = _rake
    local elat = _event_lat
    local elon = _event_lon
    local edep = _event_depth
    local iso = _iso
    local clvd = _clvd
    local oshift = _origin_shift
    local ssig = _stf_sigma
    local mscale = _moment_scale
    while i <= length(ARGS)
        if ARGS[i] == "--nsta"
            ns = parse(Int, ARGS[i + 1])
            i += 2
        elseif ARGS[i] == "--npts"
            np = parse(Int, ARGS[i + 1])
            i += 2
        elseif ARGS[i] == "--dt"
            d = parse(Float64, ARGS[i + 1])
            i += 2
        elseif ARGS[i] == "--strike"
            sk = parse(Float64, ARGS[i + 1])
            i += 2
        elseif ARGS[i] == "--dip"
            dp = parse(Float64, ARGS[i + 1])
            i += 2
        elseif ARGS[i] == "--rake"
            rk = parse(Float64, ARGS[i + 1])
            i += 2
        elseif ARGS[i] == "--lat"
            elat = parse(Float64, ARGS[i + 1])
            i += 2
        elseif ARGS[i] == "--lon"
            elon = parse(Float64, ARGS[i + 1])
            i += 2
        elseif ARGS[i] == "--depth"
            edep = parse(Float64, ARGS[i + 1])
            i += 2
        elseif ARGS[i] == "--iso"
            iso = parse(Float64, ARGS[i + 1])
            i += 2
        elseif ARGS[i] == "--clvd"
            clvd = parse(Float64, ARGS[i + 1])
            i += 2
        elseif ARGS[i] == "--origin-shift"
            oshift = parse(Float64, ARGS[i + 1])
            i += 2
        elseif ARGS[i] == "--stf-sigma"
            ssig = parse(Float64, ARGS[i + 1])
            i += 2
        elseif ARGS[i] == "--moment-scale"
            mscale = parse(Float64, ARGS[i + 1])
            i += 2
        elseif startswith(ARGS[i], "--")
            error("Unknown flag: $(ARGS[i])")
        else
            od = ARGS[i]
            i += 1
        end
    end
    global _outdir = od
    global _n_station = ns
    global _npts = np
    global _dt = d
    global _strike = sk
    global _dip = dp
    global _rake = rk
    global _event_lat = elat
    global _event_lon = elon
    global _event_depth = edep
    global _iso = iso
    global _clvd = clvd
    global _origin_shift = oshift
    global _stf_sigma = ssig
    global _moment_scale = mscale
end

outdir = _outdir
n_station = _n_station
npts = _npts
dt = _dt
strike = _strike
dip = _dip
rake = _rake
event_lat = _event_lat
event_lon = _event_lon
event_depth = _event_depth
iso = _iso
clvd = _clvd
origin_shift = _origin_shift
stf_sigma = _stf_sigma
moment_scale = _moment_scale

mkpath(outdir)

# Deterministic RNG

Random.seed!(42)

# 1. Source parameters: SDR (+ ISO/CLVD) → MT

function sdr_to_mt(s, d, r, iso = 0.0, clvd = 0.0)
    sd = sind(d)
    cd = cosd(d)
    ss = sind(s)
    cs = cosd(s)
    sr = sind(r)
    cr = cosd(r)
    dc_xx = -(sd * cr * sind(2s) + sind(2d) * sr * ss^2)
    dc_yy = sd * cr * sind(2s) - sind(2d) * sr * cs^2
    dc_zz = sind(2d) * sr
    dc_xy = sd * cr * cosd(2s) + 0.5 * sind(2d) * sr * sind(2s)
    dc_xz = -(cd * cr * cs + cosd(2d) * sr * ss)
    dc_yz = -(cd * cr * ss - cosd(2d) * sr * cs)
    if iso == 0.0 && clvd == 0.0
        return [dc_xx, dc_yy, dc_zz, dc_xy, dc_xz, dc_yz]
    end

    bx = cd * cr * ss - sr * cs
    by = -cd * cr * cs - sr * ss
    bz = -sd * cr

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

    return [
        w_dc * dc_xx + w_clvd * clvd_xx + w_iso,
        w_dc * dc_yy + w_clvd * clvd_yy + w_iso,
        w_dc * dc_zz + w_clvd * clvd_zz + w_iso,
        w_dc * dc_xy + w_clvd * clvd_xy,
        w_dc * dc_xz + w_clvd * clvd_xz,
        w_dc * dc_yz + w_clvd * clvd_yz,
    ]
end

mt_true = sdr_to_mt(strike, dip, rake, iso, clvd)
if moment_scale === nothing
    norm_mt = sqrt(sum(mt_true .^ 2))
    if norm_mt > 1e-12
        mt_true ./= norm_mt
    end
else
    (isfinite(moment_scale) && moment_scale > 0.0) ||
        error("--moment-scale must be finite and positive, got $moment_scale")
    mt_true .*= moment_scale
end

# 2. Two-layer velocity model

const INTERFACE_DEPTH = 20.0  # km
const VP_UPPER = 6.0   # km/s
const VS_UPPER = 4.0   # km/s
const VP_LOWER = 8.0   # km/s
const VS_LOWER = 6.0   # km/s

# Normal-incidence reflection coefficients (assume equal density)
const R_PP = (VP_LOWER - VP_UPPER) / (VP_LOWER + VP_UPPER)  # ≈ 0.143
const R_SS = (VS_LOWER - VS_UPPER) / (VS_LOWER + VS_UPPER)  # ≈ 0.2

# 3. Station geometry — random around origin

sta_ids = String[]
lats = Float64[]
lons = Float64[]

dist_km_vals = 10.0 .+ rand(n_station) .* 90.0
az_deg_vals = rand(n_station) .* 360.0

for i in 1:n_station
    az_rad = deg2rad(az_deg_vals[i])
    dist_deg = dist_km_vals[i] / 111.0
    lat = dist_deg * cos(az_rad)
    lon = dist_deg * sin(az_rad)
    push!(sta_ids, "NET.ST$i")
    push!(lats, round(lat, digits = 5))
    push!(lons, round(lon, digits = 5))
end

# 4. Travel times + ray geometry

origin_dt = DateTime(2024, 1, 1, 0, 0, 0)

P_times = String[]
S_times = String[]

r_km = Float64[]         # horizontal distance (km)
tp_dir_sec = Float64[]   # direct P travel time
ts_dir_sec = Float64[]   # direct S travel time
tp_ref_sec = Float64[]   # reflected P travel time
ts_ref_sec = Float64[]   # reflected S travel time

# Direction cosines for direct wave (source → station)
γd_E = Float64[]
γd_N = Float64[]
γd_D = Float64[]

# Direction cosines for reflected wave (source → interface, downward leg)
# Using image source at depth (2*INTERFACE_DEPTH - event_depth) = 30 km
γr_E = Float64[]
γr_N = Float64[]
γr_D = Float64[]

for i in 1:n_station
    # Horizontal distance (haversine relative to (event_lat, event_lon), matching config.jl)
    dlat_deg = lats[i] - event_lat
    dlon_deg = lons[i] - event_lon
    dlat = deg2rad(dlat_deg)
    dlon = deg2rad(dlon_deg)
    a = sin(dlat / 2)^2 + cos(deg2rad(event_lat)) * cos(deg2rad(lats[i])) * sin(dlon / 2)^2
    d_km = 2 * 6371.0 * asin(sqrt(a))
    d_km = max(d_km, 0.001)
    push!(r_km, d_km)

    # Direct wave: hypocentral distance + origin shift
    rh_dir = sqrt(d_km^2 + event_depth^2)
    push!(tp_dir_sec, rh_dir / VP_UPPER + origin_shift)
    push!(ts_dir_sec, rh_dir / VS_UPPER + origin_shift)

    # Direct wave direction cosines (matching examples/synthetic/config.jl)
    avg_lat = (event_lat + lats[i]) / 2 * pi / 180
    ve = dlon_deg * 111.0 * 1000.0 * cos(avg_lat)
    vn = dlat_deg * 111.0 * 1000.0
    vd = -event_depth * 1000.0
    vnorm = sqrt(ve^2 + vn^2 + vd^2)
    if vnorm < 1.0
        push!(γd_E, 0.0)
        push!(γd_N, 0.0)
        push!(γd_D, -1.0)
    else
        push!(γd_E, ve / vnorm)
        push!(γd_N, vn / vnorm)
        push!(γd_D, vd / vnorm)
    end

    # Reflected wave: image source at depth (2*INTERFACE_DEPTH - event_depth)
    z_image = 2 * INTERFACE_DEPTH - event_depth
    rh_ref = sqrt(d_km^2 + z_image^2)
    push!(tp_ref_sec, rh_ref / VP_UPPER + origin_shift)
    push!(ts_ref_sec, rh_ref / VS_UPPER + origin_shift)

    # Reflected wave direction cosines: same horizontal as the direct wave,
    # D = +z_image (image-source convention, positive down)
    vr_ve = dlon_deg * 111.0 * 1000.0 * cos(avg_lat)
    vr_vn = dlat_deg * 111.0 * 1000.0
    vr_vd = z_image * 1000.0  # positive down
    vr_norm = sqrt(vr_ve^2 + vr_vn^2 + vr_vd^2)
    if vr_norm < 1.0
        push!(γr_E, 0.0)
        push!(γr_N, 0.0)
        push!(γr_D, 1.0)
    else
        push!(γr_E, vr_ve / vr_norm)
        push!(γr_N, vr_vn / vr_norm)
        push!(γr_D, vr_vd / vr_norm)
    end

    # Phase picks: unshifted theoretical arrivals (so origin_shift shows up as lag = +origin_shift/dt)
    p_time = origin_dt + Millisecond(round(Int, (tp_dir_sec[i] - origin_shift) * 1000))
    s_time = origin_dt + Millisecond(round(Int, (ts_dir_sec[i] - origin_shift) * 1000))
    push!(P_times, Dates.format(p_time, "yyyy-mm-ddTHH:MM:SS"))
    push!(S_times, Dates.format(s_time, "yyyy-mm-ddTHH:MM:SS"))
end

# 5. Green's functions: delta at direct + reflected arrivals

# MT pair indices (j,k) in NED: 1=N, 2=E, 3=D; GF channels [N, E, D]
MT_PAIRS = [(1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3)]

function add_phase!(gf, nt, dt, idx, r_km, γ, scale, v)
    if r_km < 0.001 || idx < 1 || idx > nt
        return
    end
    amp = scale / r_km / v^3
    for (m, (j, k)) in enumerate(MT_PAIRS)
        for i in 1:3
            # Off-diagonal MT components represent both symmetric tensor entries.
            pair_weight = j == k ? 1.0 : 2.0
            gf[idx, m, i] += amp * pair_weight * γ[i] * γ[j] * γ[k]
        end
    end
end

function add_reflected_phase!(gf, nt, dt, idx, r_km, γ, scale, v, R)
    add_phase!(gf, nt, dt, idx, r_km, γ, scale * R, v)
end

# Build GF for each station
gf_dict = Dict{Int, Array{Float64, 3}}()

for si in 1:n_station
    gf = zeros(Float64, npts, 6, 3)
    d_km = r_km[si]

    # Direct P
    tp_d = tp_dir_sec[si]
    tp_d_idx = max(1, min(npts, round(Int, tp_d / dt)))
    γd = [γd_N[si], γd_E[si], γd_D[si]]  # [N, E, D] order for pipeline convention
    add_phase!(gf, npts, dt, tp_d_idx, d_km, γd, AMPLITUDE_SCALE, VP_UPPER)

    # Direct S
    if d_km >= 0.001
        ts_d = ts_dir_sec[si]
        ts_d_idx = max(1, min(npts, round(Int, ts_d / dt)))
        s_scale = AMPLITUDE_SCALE / d_km / VS_UPPER^3
        for (m, (j, k)) in enumerate(MT_PAIRS)
            for i in 1:3
                δ_ij = i == j ? 1.0 : 0.0
                coeff = (δ_ij - γd[i] * γd[j]) * γd[k]
                if j != k
                    δ_ik = i == k ? 1.0 : 0.0
                    coeff += (δ_ik - γd[i] * γd[k]) * γd[j]
                end
                gf[ts_d_idx, m, i] += s_scale * coeff
            end
        end
    end

    # Reflected P
    tp_r = tp_ref_sec[si]
    tp_r_idx = max(1, min(npts, round(Int, tp_r / dt)))
    γr = [γr_N[si], γr_E[si], γr_D[si]]  # [N, E, D] order
    add_reflected_phase!(gf, npts, dt, tp_r_idx, d_km, γr, AMPLITUDE_SCALE, VP_UPPER, R_PP)

    # Reflected S
    if d_km >= 0.001
        ts_r = ts_ref_sec[si]
        ts_r_idx = max(1, min(npts, round(Int, ts_r / dt)))
        r_scale = AMPLITUDE_SCALE * R_SS / d_km / VS_UPPER^3
        for (m, (j, k)) in enumerate(MT_PAIRS)
            for i in 1:3
                δ_ij = i == j ? 1.0 : 0.0
                coeff = (δ_ij - γr[i] * γr[j]) * γr[k]
                if j != k
                    δ_ik = i == k ? 1.0 : 0.0
                    coeff += (δ_ik - γr[i] * γr[k]) * γr[j]
                end
                gf[ts_r_idx, m, i] += r_scale * coeff
            end
        end
    end

    gf_dict[si] = gf
end

# 6. Synthetic observed waveforms: obs = GF * MT + noise

CH_NAMES = ["E", "N", "Z"]
# For each output channel (E,N,Z), GF index 1=N, 2=E, 3=D
const _CH_TO_GF = [2, 1, 3]

# Gaussian source time function convolution
# Builds normalized Gaussian kernel, convolves with `x`, returns same length
function _convolve_stf(x::Vector{Float64}, sigma::Float64, dt::Float64)::Vector{Float64}
    sigma <= 0.0 && return copy(x)
    halfwidth = 3.0 * sigma
    nk = 2 * round(Int, halfwidth / dt) + 1
    nk = max(nk, 1)
    t = range(-halfwidth, halfwidth, length = nk)
    kernel = exp.(-t .^ 2 / (2.0 * sigma^2))
    kernel ./= sum(kernel)
    nx = length(x)
    result = zeros(Float64, nx)
    nh = div(nk, 2)
    for i in 1:nx
        s = 0.0
        for j in (-nh):nh
            idx = i + j
            (1 <= idx <= nx) || continue
            s += x[idx] * kernel[j + nh + 1]
        end
        result[i] = s
    end
    return result
end

waveforms = Dict{String, Vector{Float64}}()
noise_rng = Random.MersenneTwister(999)
realized_p_noise_ratios = Float64[]

for si in 1:n_station
    gf = gf_dict[si]
    for (oci, ch_name) in enumerate(CH_NAMES)
        gf_ch = _CH_TO_GF[oci]
        ch_id = sta_ids[si] * "." * ch_name
        syn = zeros(Float64, npts)
        p_syn = zeros(Float64, npts)
        p_idx = max(1, min(npts, round(Int, tp_dir_sec[si] / dt)))
        for m in 1:6
            syn .+= gf[:, m, gf_ch] .* mt_true[m]
            p_syn[p_idx] += gf[p_idx, m, gf_ch] * mt_true[m]
        end
        # Z channel: output positive up (seismic convention), flip from GF D-down
        if ch_name == "Z"
            syn .= -syn
            p_syn .= -p_syn
        end
        # Convolve with Gaussian source time function
        if stf_sigma > 0.0
            syn = _convolve_stf(syn, stf_sigma, dt)
            p_syn = _convolve_stf(p_syn, stf_sigma, dt)
        end
        p_halfwidth = stf_sigma > 0.0 ? round(Int, 3.0 * stf_sigma / dt) : 0
        p_range = max(1, p_idx - p_halfwidth):min(npts, p_idx + p_halfwidth)
        p_rms = sqrt(sum(abs2, p_syn[p_range]) / length(p_range))
        noise = randn(noise_rng, Float64, npts) .* (p_rms * DEFAULT_NOISE_RATIO)
        p_rms > 0.0 && push!(
            realized_p_noise_ratios,
            sqrt(sum(abs2, noise[p_range]) / length(p_range)) / p_rms,
        )
        waveforms[ch_id] = syn .+ noise
    end
end

# 7. Write output files

# 7a. Station list
open(joinpath(outdir, "stations.txt"), "w") do f
    write(f, "# station_id  lat  lon\n")
    for i in 1:n_station
        write(f, "$(sta_ids[i])  $(lats[i])  $(lons[i])\n")
    end
end

# 7b. Waveform files
for ch_id in sort(collect(keys(waveforms)))
    data = waveforms[ch_id]
    fn = ch_id * ".dat"
    open(joinpath(outdir, fn), "w") do f
        for v in data
            write(f, "$v\n")
        end
    end
end

# 7c. Phase picks
open(joinpath(outdir, "phases.txt"), "w") do f
    write(f, "# station_id  P_time  S_time\n")
    for i in 1:n_station
        write(f, "$(sta_ids[i])  $(P_times[i])  $(S_times[i])\n")
    end
end

# Summary

println("Synthetic test data generated in: $(realpath(outdir))")
println("  stations.txt  — $(n_station) stations")
println("  phases.txt    — phase picks")
for ch_id in sort(collect(keys(waveforms)))
    println("  $(ch_id).dat  — waveform ($npts samples)")
end
println("  SDR  strike=$(strike)  dip=$(dip)  rake=$(rake)  iso=$(iso)  clvd=$(clvd)")
mt_str = join(round.(mt_true, digits = 4), ", ")
println("  MT   [$mt_str]")
println(
    "  event  lat=$(event_lat)  lon=$(event_lon)  depth=$(event_depth) km  origin_shift=$(origin_shift) s",
)
println(
    "  velocity model: upper(0–20 km) vp=$(VP_UPPER) vs=$(VS_UPPER), lower vp=$(VP_LOWER) vs=$(VS_LOWER)",
)
println("  reflection coeff: P=$(round(R_PP, digits=4)) S=$(round(R_SS, digits=4))")
ratio_range = 100.0 .* collect(extrema(realized_p_noise_ratios))
println("  noise: σ=$(100 * DEFAULT_NOISE_RATIO)% of clean direct-P window RMS")
println("  realized P-window noise RMS: $(round.(ratio_range, digits=3))% of clean P RMS")
if stf_sigma > 0.0
    fwhm = round(2.35482 * stf_sigma, digits = 3)
    println("  source time function: Gaussian σ=$(stf_sigma) s, FWHM=$(fwhm) s")
else
    println("  source time function: delta (none)")
end
