#
# config_sample.jl — Sample pipeline configuration
#
# Copy this file and edit the return values for your dataset.
# Each function MUST be implemented — if one is missing, you'll
# get a ConfigError at startup telling you exactly what to define.
#
# The Config module is loaded by input.jl (via `using Config`) before this file.
# When running standalone for validation, uncomment the using block.
#
# Usage:
#   julia --project=. scripts/input.jl config_sample.jl

# (Uncomment only for standalone validation)
# using Config

# Objective functions - compiled into pipeline operators by input.jl
using Misfit

p_observed = observed(P; band = (0.5, 2.0), window = (-2, 8), filter_order = 4)
p_synthetic = synthetic(P; band = (0.5, 2.0), window = (-2, 8), filter_order = 4)
s_observed = observed(S; band = (0.5, 2.0), window = (-2, 8), filter_order = 4)
s_synthetic = synthetic(S; band = (0.5, 2.0), window = (-2, 8), filter_order = 4)

Config.@objective XcorrP = 1 - maxCC(p_observed, p_synthetic; maxlag = 3)
Config.@objective XcorrS = 1 - maxCC(s_observed, s_synthetic; maxlag = 3)
Config.@objective LagP = lagCC(p_observed, p_synthetic; maxlag = 3)
Config.@objective LagS = lagCC(s_observed, s_synthetic; maxlag = 3)
Config.@objective Psr =
    abs2(log(rms(s_observed) / rms(p_observed)) - log(rms(s_synthetic) / rms(p_synthetic)))
p_observed_signed = ampScale(p_observed) * signScale(p_observed)
p_synthetic_signed = ampScale(p_synthetic) * signScale(p_synthetic)
Config.@objective PolarityP = abs(
    p_observed_signed / energy(p_observed_signed)^0.5 -
    p_synthetic_signed / energy(p_synthetic_signed)^0.5,
)

Config.freq_bands() = [(0.5, 2.0)]
Config.durations() = [0.1, 0.2, 0.3]  # Gaussian STF σ (s)

# Optional target inversion sampling rate in Hz (default nothing = keep native station dt).
# When set, input.jl resamples observed waveforms and Green's functions to 1 / sample_rate().
# Config.sample_rate() = 20.0

# 3D hypocenter candidates: (latitude°, longitude°, depth km)
# Legacy Config.depths() fallback remains supported when locations() is omitted.
Config.locations() = [(30.0, 120.0, 5.0), (30.0, 120.0, 10.0), (30.0, 120.0, 15.0)]

# Moment tensor grid: SDR (deg) + Zhu & Ben-Zion (2013) non-DC ζ ∈ [-1, 1], χ ∈ [-0.5, 0.5]
# Partial overrides are supported; omitted axes fall back to the 5° pure-DC defaults.
Config.mt_grid() = (strike = 0:5:355, dip = 0:5:90, rake = -90:5:90, iso = [0.0], clvd = [0.0])

# Optional post-inversion magnitude estimation settings (defaults shown):
# gf_moment: reference scalar moment (N·m) of unit-norm GFs (1.0 SI; e.g. 1.0e13 for FK 1e20 dyn·cm)
# magnitude_method: "rms_median" | "rms_mean" | "lsq_median" | "lsq_global"
# Config.gf_moment() = 1.0
# Config.magnitude_method() = "rms_median"

# 震相字段映射 (PhasePick struct 字段名 → 震相类型)
# phase_fields: 走时字段; polarity_fields: 极性字段 (仅含极性数据的震相)
Config.phase_fields() = Dict("P" => :P_time, "S" => :S_time)
Config.polarity_fields() = Dict("P" => :P_polarity)

# ── Data interface ──

# Event information
Config.load_event() = begin
    # Return IO.EventInfo(longitude, latitude, depth, magnitude, origintime)
    # Example: read from your own data format
    error("Implement load_event() in your config file")
end

# Station metadata
Config.load_stations() = begin
    # Return Vector{IO.StationInfo}
    error("Implement load_stations() in your config file")
end

# Phase arrival picks
Config.load_phase_picks() = begin
    # Return Vector{IO.PhasePick}
    error("Implement load_phase_picks() in your config file")
end

# Raw waveform for a given phase identifier
Config.load_waveform(phase_id::String) = begin
    # Return Vector{Float64}
    # Phase key format: {network}.{station}.{channel}.{phase_type}
    error("Implement load_waveform() in your config file")
end

# Green's functions for a source-station pair
# Return nothing if no GF available for this combination.
Config.load_gf(src_lat, src_lon, src_depth, sta_lat, sta_lon) = begin
    # Return (gf_array::Array{Float64,3}, dt::Float64, tp::Float64, ts::Float64) or nothing
    # gf_array shape: (nt, 6, 3) — channels in [N, E, D] order
    error("Implement load_gf() in your config file")
end
