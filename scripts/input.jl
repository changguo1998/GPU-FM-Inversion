#!/usr/bin/env julia
#
# input.jl - Data ingestion and initialization stage.
# Loads event/station/waveform/Green's-function data from the user config,
# preprocesses waveforms, and writes database.h5 plus the initial strategy.
#
# Usage:
#   julia scripts/input.jl <config.jl>

# === 1. Import dependencies ===
using HDF5
using LinearAlgebra
using Dates

using StageLog

using IO, Signal, Config, Search, Misfit

# === 2. Parse arguments and configure logging ===
config_jl = ARGS[1]
data_dir = dirname(abspath(config_jl))

StageLog.setup_logger!("input", joinpath(data_dir, "input.log"))

@info "="^70
@info "input stage started"
@info "  config   = $config_jl"
@info "  data dir = $data_dir"

# === 3. Load user configuration (config.jl) ===
# The config registers objectives and defines the external data interface.
include(abspath(config_jl))
Config.compile_objectives!()

# Read pipeline parameters from the configuration.
misfit_modules = Config.misfit_modules()
freq_bands = Config.freq_bands()
locations = Tuple{Float64, Float64, Float64}[
    (Float64(lat), Float64(lon), Float64(d)) for (lat, lon, d) in Config.locations()
]
mt_grid = Config.resolve_mt_grid()
strike_vals = mt_grid.strike
dip_vals = mt_grid.dip
rake_vals = mt_grid.rake
isos = mt_grid.iso
clvds = mt_grid.clvd
durations = Config.durations()
target_sample_rate = Config.resolve_sample_rate()
target_dt = target_sample_rate === nothing ? nothing : 1.0 / target_sample_rate
gf_moment = Config.resolve_gf_moment()
magnitude_method = Config.resolve_magnitude_method()

n_bands = length(freq_bands)
n_locations = length(locations)
n_strikes = length(strike_vals)
n_dips = length(dip_vals)
n_rakes = length(rake_vals)
n_isos = length(isos)
n_clvds = length(clvds)
n_durations = length(durations)
isempty(locations) && error("Config.locations() must contain at least one (lat, lon, depth) tuple")
all(l -> all(isfinite, l), locations) || error("Config.locations() values must be finite")
length(unique(locations)) == n_locations ||
    error("Config.locations() must not contain duplicate (lat, lon, depth) entries")
isempty(durations) && error("Config.durations() must contain at least one STF duration")
all(durations .>= 0.0) || error("Config.durations() values must be non-negative")

# Build the frequency axis from unique band boundaries.
freq_vals = sort(unique(Float64[v for (low, high) in freq_bands for v in (low, high)]))

if target_sample_rate !== nothing
    max_freq = maximum(freq_vals)
    target_sample_rate > 2.0 * max_freq || error(
        "Config.sample_rate() = $target_sample_rate Hz (Nyquist = $(target_sample_rate / 2.0) Hz) must exceed 2 * max(freq_bands) = $(2.0 * max_freq) Hz",
    )
end

sample_rate_desc =
    target_sample_rate === nothing ? "native" : "$(target_sample_rate) Hz (dt=$(target_dt) s)"

@info "Config loaded"
@info "  misfit_modules = $misfit_modules"
@info "  freq_bands     = $freq_bands"
@info "  locations      = $locations (lat, lon, depth)"
@info "  mt_grid        = strike($n_strikes: $(first(strike_vals))..$(last(strike_vals))), dip($n_dips: $(first(dip_vals))..$(last(dip_vals))), rake($n_rakes: $(first(rake_vals))..$(last(rake_vals))), iso=$isos, clvd=$clvds"
@info "  durations      = $durations s (Gaussian σ)"
@info "  sample_rate    = $sample_rate_desc"
@info "  gf_moment      = $gf_moment N·m"
@info "  magnitude_mthd = $magnitude_method"

# === 4. Read external data (via Config.load_*()) ===
@info "Reading external data via Config.load_*() ..."

event = Config.load_event()          # Event location, depth, magnitude, and origin time.
picks = Config.load_phase_picks()    # P/S arrivals and P-wave polarity.
stations = Config.load_stations()    # Station metadata.

for s in stations
    (isfinite(s.dt) && s.dt > 0.0) ||
        error("station $(s.id).$(s.channel) dt must be finite and positive, got $(s.dt)")
end
raw_station_dt = Float64[s.dt for s in stations]
eff_stations = if target_dt === nothing
    stations
else
    IO.StationInfo[
        IO.StationInfo(
            s.id,
            s.network,
            s.station,
            s.channel,
            s.latitude,
            s.longitude,
            s.elevation,
            target_dt,
            s.begin_time,
        ) for s in stations
    ]
end

station_to_idx = Dict(pick.station_id => i for (i, pick) in enumerate(picks))

n_stations = length(stations)
n_picks = length(picks)

# === 5. Build the phase list ===
# Phase-field mappings are defined by config.jl.
pf = Config.phase_fields()

ch_map = Dict("N" => 1, "E" => 2, "Z" => 3)  # GF channel order [N, E, D].


phase_list = Tuple{String, String, Int}[]
for (si, s) in enumerate(eff_stations)
    pi = get(station_to_idx, s.id, 0)
    pi == 0 && continue
    pick = picks[pi]
    ch_name = s.channel
    for (ptype, field) in pf
        time_str = getfield(pick, field)
        isempty(time_str) && continue
        pid = "$(s.network).$(s.station).$(ch_name).$(ptype)"
        push!(phase_list, (pid, ptype, si))
    end
end

n_phases = length(phase_list)

# Extract the unique phase types present in the picks.
phase_types = sort(unique([pt for (_, pt, _) in phase_list]))


@info "  event    = (lon=$(event.longitude), lat=$(event.latitude), depth=$(event.depth), M=$(event.magnitude))"
@info "  stations = $n_stations"
@info "  phases   = $n_phases"

# === 6. Build /station (deduplicated physical stations) ===

# Deduplicate by station.id while preserving input order.
seen_ids = Set{String}()
phys_stations = IO.StationInfo[]
phys_id_to_idx = Dict{String, Int}()
for s in eff_stations
    if s.id in seen_ids
        continue
    end
    push!(seen_ids, s.id)
    phys_id_to_idx[s.id] = length(phys_stations) + 1
    push!(phys_stations, s)
end
n_phys_stations = length(phys_stations)

# Map every input station row to its physical-station index.
full_to_phys = Int32[phys_id_to_idx[s.id] for s in eff_stations]

# /station table (N_phys_stations rows).
phys_station_dict = Dict{String, Vector}()
phys_station_dict["id"] = [s.id for s in phys_stations]
phys_station_dict["network"] = [s.network for s in phys_stations]
phys_station_dict["station"] = [s.station for s in phys_stations]
phys_station_dict["latitude"] = [s.latitude for s in phys_stations]
phys_station_dict["longitude"] = [s.longitude for s in phys_stations]
phys_station_dict["elevation"] = [s.elevation for s in phys_stations]
phys_station_dict["dt"] = [s.dt for s in phys_stations]
phys_station_dict["begin_time"] = [s.begin_time for s in phys_stations]
phys_station_dict["distance"] = [
    IO.haversine_distance(event.latitude, event.longitude, s.latitude, s.longitude) for
    s in phys_stations
]
phys_station_dict["azimuth"] = [
    IO.compute_azimuth(event.latitude, event.longitude, s.latitude, s.longitude) for
    s in phys_stations
]
_empty_pick = IO.PhasePick("", "", "", Int8(-128))
phys_station_dict["P_time"] =
    [get(picks, get(station_to_idx, s.id, 0), _empty_pick).P_time for s in phys_stations]
phys_station_dict["S_time"] =
    [get(picks, get(station_to_idx, s.id, 0), _empty_pick).S_time for s in phys_stations]
phys_station_dict["P_polarity"] =
    [get(picks, get(station_to_idx, s.id, 0), _empty_pick).P_polarity for s in phys_stations]

@info "  station dict built ($n_stations channels, $n_phys_stations physical stations)"

# === 7. Load raw waveforms -> /channel ===
# Raw waveforms are persisted and then used as preprocessing inputs.
@info "Building /channel - raw waveforms ..."

channel_data = Dict{String, Vector{Float64}}()
seen_ch = Set{String}()
for (pid, ptype, si) in phase_list
    s = eff_stations[si]
    ch_id = "$(s.network).$(s.station).$(s.channel)"
    if ch_id in seen_ch
        continue
    end
    push!(seen_ch, ch_id)
    wf_raw = Config.load_waveform(pid)
    channel_data[ch_id] = Signal.resample_waveform(wf_raw, raw_station_dt[si], s.dt)
end

@info "  $(length(channel_data)) channels loaded"

# === 8. Load Green's functions -> /gf/{location_idx}/{channel_id} ===
# Config.load_gf() returns the requested component from the third dimension.
@info "Loading Green's functions via Config.load_gf() ..."

"""Load Green's functions for every station/location pair and select each channel."""
function load_greens_functions(stations, ch_map, locations)
    gf_data = Dict{Int, Dict{String, Matrix{Float64}}}()
    n_skip = 0
    n_load = 0
    for s in stations
        ch_id = "$(s.network).$(s.station).$(s.channel)"
        ch_idx = get(ch_map, s.channel, 3)
        for (loc_idx, (src_lat, src_lon, src_depth)) in enumerate(locations)
            result = Config.load_gf(src_lat, src_lon, src_depth, s.latitude, s.longitude)
            if result === nothing
                @warn "No GF for $ch_id at location #$loc_idx ($src_lat, $src_lon, $src_depth km), skipping"
                n_skip += 1
                continue
            end
            gf_array, dt_gf, tp_gf, ts_gf = result
            dt_gf_f = Float64(dt_gf)
            (isfinite(dt_gf_f) && dt_gf_f > 0.0) || error(
                "GF dt for $ch_id at location #$loc_idx must be finite and positive, got $dt_gf",
            )
            if !haskey(gf_data, loc_idx)
                gf_data[loc_idx] = Dict{String, Matrix{Float64}}()
            end
            gf_data[loc_idx][ch_id] =
                Signal.resample_waveform(gf_array[:, :, ch_idx], dt_gf_f, s.dt)
            n_load += 1
        end
    end
    @info "  GF loaded: $n_load (ch,location) pairs, $n_skip skipped"
    return gf_data
end

gf_data = load_greens_functions(eff_stations, ch_map, locations)

# === 9. Preprocess waveforms ===
# Apply bandpass filtering, trimming, and GF preprocessing per module/band/phase.
@info "Preprocessing waveforms ..."

# Build the unified module registry.
module_instances = Dict{String, Module}()
for m_name in misfit_modules
    sym = Symbol(m_name)
    Config.is_composed(sym) && continue   # Level 2 objectives have no instance module.
    module_instances[m_name] = Config._instance_module(sym)
end

# === 9a. Layer 0: shared full-waveform preprocessing ===
# Full-waveform demean/detrend/taper/bandpass per band, independent of operators.
@info "Layer 0: shared preprocessing (demean/detrend/taper/bandpass) per band ..."
ch_dt = Dict{String, Float64}()
for s in eff_stations
    ch_dt["$(s.network).$(s.station).$(s.channel)"] = s.dt
end

# collect unique (low_cut, high_cut, filter_order) preprocessing variants from all freq-dependent modules
all_bands = Set{Tuple{Float64, Float64, Int}}()
for (_, mod) in module_instances
    mod.is_freq_dependent() || continue
    bl, bh = mod.band_low(), mod.band_high()
    fo = isdefined(mod, :filter_order) ? Int(mod.filter_order()) : 4
    for i in 1:length(bl)
        push!(all_bands, (freq_vals[bl[i]], freq_vals[bh[i]], fo))
    end
end

prepro_obs = Dict{Tuple{Float64, Float64, Int}, Dict{String, Vector{Float64}}}()       # (lo,hi,order) -> ch_id -> wf
prepro_gf = Dict{Tuple{Float64, Float64, Int}, Dict{Int, Dict{String, Matrix{Float64}}}}()  # (lo,hi,order) -> loc_idx -> ch_id -> gf
for (lo, hi, fo) in all_bands
    po = Dict{String, Vector{Float64}}()
    for (ch_id, wf_raw) in channel_data
        po[ch_id] = Signal.preprocess_waveform!(copy(wf_raw), ch_dt[ch_id], lo, hi; order = fo)
    end
    prepro_obs[(lo, hi, fo)] = po
    pg = Dict{Int, Dict{String, Matrix{Float64}}}()
    for loc_idx in 1:n_locations
        pd = Dict{String, Matrix{Float64}}()
        if haskey(gf_data, loc_idx)
            for (ch_id, gf_raw) in gf_data[loc_idx]
                g = copy(gf_raw)
                for c in 1:size(g, 2)
                    g[:, c] = Signal.preprocess_waveform!(g[:, c], ch_dt[ch_id], lo, hi; order = fo)
                end
                pd[ch_id] = g
            end
        end
        pg[loc_idx] = pd
    end
    prepro_gf[(lo, hi, fo)] = pg
end

# Polarity and PSR expressions reuse XCorr's preprocessed windows and reductions.
# STF Gaussian convolution is applied on the fly during forward/output using stf_pad.
@info "  Layer 0 complete: $(length(prepro_obs)) (band,order) variants x $n_locations locations x $(length(channel_data)) channels (no STF duplication)"

max_sigma = maximum(durations)
ctx = (
    stations = eff_stations,
    picks = picks,
    station_to_idx = station_to_idx,
    location_indices = collect(1:n_locations),
    freq_vals = freq_vals,
    pf = pf,
    prepro_obs = prepro_obs,
    prepro_gf = prepro_gf,
    max_sigma = max_sigma,
)

"""Merge one frequency band result into the accumulated group result."""
function merge_band_result(prev, r)
    if prev === nothing
        prev = Dict{String, Any}(
            "channel_id" => r["channel_id"],
            "station_idx" => r["station_idx"],
            "stf_pad" => r["stf_pad"],
            "obs" => Dict{Int, Any}(),
            "gf" => Dict{Int, Any}(),
        )
    else
        @assert prev["channel_id"] == r["channel_id"]
        @assert prev["station_idx"] == r["station_idx"]
        @assert prev["stf_pad"] == r["stf_pad"]
    end
    for (band_key, band_data) in r["obs"]
        get!(prev["obs"], band_key, band_data)
    end
    for (loc_idx, bands) in r["gf"]
        loc_out = get!(prev["gf"], loc_idx, Dict{Int, Any}())
        for (band_key, band_data) in bands
            loc_out[band_key] = band_data
        end
    end
    return prev
end

"""Filter phase entries so multi-band modules share an identical channel_id list."""
function filter_common_band_phases(mod, phases_pt, ptype, ctx, band_low, band_high, fo)
    length(band_low) <= 1 && return phases_pt
    min_hi = minimum(ctx.freq_vals[hi_i] for hi_i in band_high)
    trim_win = mod.trim()
    pre_periods = abs(trim_win[1])
    post_periods = abs(trim_win[2])
    filtered = Tuple{String, Int}[]
    for (pid, si) in phases_pt
        s = ctx.stations[si]
        dt = s.dt
        pick = ctx.picks[ctx.station_to_idx[s.id]]
        ch_id = "$(s.network).$(s.station).$(s.channel)"
        # Check obs availability under every band of this module.
        obs_ok = true
        n_samples = 0
        for local_idx in 1:length(band_low)
            lo = ctx.freq_vals[band_low[local_idx]]
            hi = ctx.freq_vals[band_high[local_idx]]
            obs_full = get(ctx.prepro_obs[(lo, hi, fo)], ch_id, nothing)
            if obs_full === nothing
                obs_ok = false
                break
            end
            n_samples = length(obs_full)
        end
        obs_ok || continue
        begin_unix = IO.parse_time_iso(s.begin_time)
        pick_time = IO.parse_time_iso(getfield(pick, ctx.pf[ptype]))
        arrival_sample = if isnan(begin_unix) || isnan(pick_time)
            n_samples ÷ 2
        else
            clamp(round(Int, (pick_time - begin_unix) / dt) + 1, 1, n_samples)
        end
        pre_n = max(1, round(Int, pre_periods / min_hi / dt))
        post_n = max(1, round(Int, post_periods / min_hi / dt))
        nt_win = pre_n + post_n + 1
        start_idx = max(1, arrival_sample - pre_n)
        end_idx = min(n_samples, arrival_sample + post_n)
        (end_idx - start_idx + 1 >= nt_win) || continue
        push!(filtered, (pid, si))
    end
    return filtered
end

"""Preprocess one module and merge its result; return nothing when no data is valid.

Frequency-dependent modules are merged across bands; other modules run once."""
function preprocess_module(mod, phases_pt, ptype, ctx, prev, channel_filter = nothing)
    if mod.is_freq_dependent()
        band_low = mod.band_low()
        band_high = mod.band_high()
        fo = isdefined(mod, :filter_order) ? Int(mod.filter_order()) : 4
        if channel_filter !== nothing && !isempty(channel_filter)
            phases_pt =
                [(pid, si) for (pid, si) in phases_pt if ctx.stations[si].channel == channel_filter]
        end
        phases_pt = filter_common_band_phases(mod, phases_pt, ptype, ctx, band_low, band_high, fo)
        isempty(phases_pt) && return prev
        result = prev
        for local_idx in 1:length(band_low)
            lo = ctx.freq_vals[band_low[local_idx]]
            hi = ctx.freq_vals[band_high[local_idx]]
            r = mod.process(
                phases_pt,
                ptype,
                ctx.stations,
                ctx.picks,
                ctx.station_to_idx,
                ctx.prepro_obs[(lo, hi, fo)],
                ctx.prepro_gf[(lo, hi, fo)],
                ctx.location_indices,
                hi,
                local_idx,
                ctx.pf;
                max_sigma = ctx.max_sigma,
            )
            isempty(r["channel_id"]) && continue
            result = merge_band_result(result, r)
        end
        return result
    else
        error("standalone non-frequency-dependent preprocessing is not supported: $(nameof(mod))")
    end
end

# Deduplicate preprocessing and database storage by canonical intermediate_key.
inter_keys = Config.intermediate_key_map(misfit_modules)
module_data = Dict{String, IO.ModuleData}()
group_results = Dict{String, Dict}()

for m_name in misfit_modules
    haskey(module_instances, m_name) || continue
    key = inter_keys[m_name]
    haskey(group_results, key) && continue
    mod = module_instances[m_name]
    ptype = Config.phase_type(Symbol(m_name))
    phases_pt = [(pid, si) for (pid, pt, si) in phase_list if pt == ptype]
    isempty(phases_pt) && continue
    ch_filter = Config.channel_of(Symbol(m_name))
    result = preprocess_module(mod, phases_pt, ptype, ctx, nothing, ch_filter)
    result !== nothing && (group_results[key] = result)
end

@info "  preprocessing complete ($(length(group_results)) deduplicated groups from $(length(misfit_modules)) modules, $(length(freq_vals)) discrete frequencies)"

# === 10. Build /event, /paraspace, and /config ===
# /paraspace stores physical values; /config stores metadata and module references.
event_dict = Dict{String, Any}(
    "longitude" => event.longitude,
    "latitude" => event.latitude,
    "depth" => event.depth,
    "magnitude" => event.magnitude,
    "origintime" => event.origintime,
)

paraspace = Dict{String, Any}(
    "strike" => strike_vals,
    "dip" => dip_vals,
    "rake" => rake_vals,
    "iso" => isos,
    "clvd" => clvds,
    "latitude" => [loc[1] for loc in locations],
    "longitude" => [loc[2] for loc in locations],
    "depth" => [loc[3] for loc in locations],
    "frequency" => freq_vals,
    "duration" => Float64.(durations),
)

db_config = Dict{String, Any}(
    "misfit_modules" => misfit_modules,
    "gf_moment" => gf_moment,
    "magnitude_method" => magnitude_method,
)
target_sample_rate !== nothing && (db_config["sample_rate"] = target_sample_rate)
objective_exprs = Config.objectives()
if !isempty(objective_exprs)
    db_config["objectives"] = Dict{String, Any}(
        string(name) => Misfit.encode_expression(expr) for (name, expr) in objective_exprs
    )
end

# Write /config/{ModuleName}/.
# Level 1 instances have an inner module and preprocessing parameters.
for (m_name, mod) in module_instances
    sym = Symbol(m_name)
    cfg_entry = Dict{String, Any}()
    if isdefined(mod, :trim)
        cfg_entry["trim"] = Float64.(mod.trim())
    end
    if isdefined(mod, :max_lag_periods)
        cfg_entry["max_lag_periods"] = Float64(mod.max_lag_periods())
        cfg_entry["filter_order"] = Int32(mod.filter_order())
        cfg_entry["band_low"] = mod.band_low()
        cfg_entry["band_high"] = mod.band_high()
    end
    if isdefined(mod, :source_duration)
        cfg_entry["source_duration"] = Float64(mod.source_duration())
    end
    if isdefined(mod, :pre_P)
        cfg_entry["pre_P"] = Float64(mod.pre_P())
        cfg_entry["post_P"] = Float64(mod.post_P())
        cfg_entry["pre_S"] = Float64(mod.pre_S())
        cfg_entry["post_S"] = Float64(mod.post_S())
        cfg_entry["band_low"] = mod.band_low()
        cfg_entry["band_high"] = mod.band_high()
    end
    cfg_entry["operator"] = string(nameof(Config.operator_module(sym)))
    cfg_entry["output"] = string(Config.output_field(sym))
    cfg_entry["is_composed"] = Int8(0)
    cfg_entry["phase"] = Config.phase_type(sym)
    ch = Config.channel_of(sym)
    cfg_entry["channel"] = ch === nothing ? "" : ch
    haskey(inter_keys, m_name) && (cfg_entry["intermediate_key"] = inter_keys[m_name])
    db_config[m_name] = cfg_entry
end

# Level 2 composed instances have no inner module or preprocessing parameters.
for m_name in misfit_modules
    sym = Symbol(m_name)
    Config.is_composed(sym) || continue
    cfg_entry = Dict{String, Any}(
        "operator" => string(nameof(Config.operator_module(sym))),
        "output" => string(Config.output_field(sym)),
        "is_composed" => Int8(1),
        "bases" => String.(Config.bases_of(sym)),
    )
    primitives = Config.primitive_requirements(sym)
    isempty(primitives) || (cfg_entry["primitives"] = String.(primitives))
    db_config[m_name] = cfg_entry
end

# Convert deduplicated group result dict to IO.ModuleData.
function result_to_moduledata(result::Dict)::IO.ModuleData
    obs_str = Dict{String, Matrix{Float64}}()
    obs_n2_str = Dict{String, Vector{Float64}}()
    for (bk, bv) in result["obs"]
        k = string(bk)
        if haskey(bv, "obs")
            obs_val = bv["obs"]
            obs_str[k] = obs_val isa Vector ? reshape(obs_val, length(obs_val), 1) : obs_val
            if haskey(bv, "obs_norm2")
                obs_n2_str[k] = bv["obs_norm2"]
            end
        end
    end

    gf_str = Dict{Int, Dict{String, Array{Float64, 3}}}()
    if haskey(result, "gf")
        for (loc_idx, bands) in result["gf"]
            gf_str[loc_idx] =
                Dict{String, Array{Float64, 3}}(string(bk) => gf_arr for (bk, gf_arr) in bands)
        end
    end

    return IO.ModuleData(
        obs = obs_str,
        obs_norm2 = obs_n2_str,
        gf = gf_str,
        stf_pad = Int32(get(result, "stf_pad", 0)),
        channel_id = result["channel_id"],
        station_idx = full_to_phys[result["station_idx"]],
    )
end
# === 11. Write database.h5 ===
@info "Writing database.h5 ..."
db_path = joinpath(data_dir, "database.h5")
for (key, result) in group_results
    module_data[key] = result_to_moduledata(result)
end

IO.write_database(
    db_path,
    db_config,
    event_dict,
    phys_station_dict,
    channel_data,
    gf_data,
    module_data;
    paraspace = paraspace,
)

mod_summary = join(
    ["$(length(group_results[k]["channel_id"])) $k" for k in sort(collect(keys(group_results)))],
    ", ",
)
@info "  phase metadata written ($mod_summary)"

# === 12. Write status/strategy_0.h5 (initial strategy) ===
# /strategy: full index ranges into /paraspace for all 8 axes, iteration 0.
@info "Writing status/strategy_0.h5 ..."

# Determine search-axis band count: fixed-band modules have length 1; multi-band
# candidate-search modules must share the same length > 1.
band_lens = Int[
    length(mod.band_low()) for
    mod in values(module_instances) if mod.is_freq_dependent() && isdefined(mod, :band_low)
]
n_search_bands = isempty(band_lens) ? n_bands : maximum(band_lens)
for blen in band_lens
    (blen == 1 || blen == n_search_bands) || error(
        "incompatible candidate band counts across modules: $band_lens (expected 1 or $n_search_bands)",
    )
end

strategy = IO.Strategy(
    Int32.(1:n_strikes),
    Int32.(1:n_dips),
    Int32.(1:n_rakes),
    Int32.(1:n_isos),
    Int32.(1:n_clvds),
    Int32.(1:n_locations),
    Int32.(1:n_search_bands),
    Int32.(1:n_durations),
    Int32(0),
)

strategy0_path = joinpath(data_dir, "status", "strategy_0.h5")
IO.write_strategy(strategy0_path, strategy)
@info "  $strategy0_path written"

# === 13. Print summary ===
@info ""
@info "Stage complete:"
@info "  $(basename(db_path)) : /station ($n_phys_stations rows)"
@info "  $(basename(db_path)) : /channel ($(length(channel_data)) channels)"
@info "  $(basename(db_path)) : /gf ($(length(gf_data)) locations)"
mod_names_str = join(sort(collect(keys(module_data))), ", ")
@info "  $(basename(db_path)) : /$mod_names_str (deduplicated groups)"
@info "  $(basename(db_path)) : /config, /event"
@info "  status/$(basename(strategy0_path)) : /strategy (initial grid)"
@info "  Phys stations: $n_phys_stations | Channels: $n_stations | Phases: $n_phases | Strike: $n_strikes | Dip: $n_dips | Rake: $n_rakes | ISOs: $n_isos | CLVDs: $n_clvds | Locations: $n_locations | Freq vals: $(length(freq_vals)) | Durations: $n_durations"
@info ""
@info "="^70
