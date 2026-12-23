#!/usr/bin/env julia
#
# output.jl - Compile final output.
#
# Reads only the best-trial slices from the latest assess_N.h5:/top_k plus
# virtual /plan and database metadata, resolves physical values via /paraspace,
# applies online Gaussian STF convolution for M0/Mw estimation, and writes
# output.h5 and result.toml.
#
# Current limitations:
#   - /uncertainty.freq_test_misfit_curve is NaN (not implemented);
#   - /summary/convergence_reason is fixed to "single iteration".
#
# Usage:
#   DATA_DIR=<dir> [RUN_DIR=<dir>] julia scripts/output.jl
#       [--plan <plan_N.h5>] [--assess <assess_N.h5>]
#       [--magnitude-method <m>] [--gf-moment <N·m>]

using Dates
using HDF5
using Statistics
using TOML

using StageLog

using IO, MT, Search, Signal

safe_std(vals::AbstractVector{<:Real})::Float64 = length(vals) >= 2 ? Float64(std(vals)) : 0.0

function circular_strike_std(strikes::AbstractVector{<:Real}, ref::Float64)::Float64
    length(strikes) >= 2 || return 0.0
    diffs = [mod(Float64(s) - ref + 180.0, 360.0) - 180.0 for s in strikes]
    return Float64(std(diffs))
end

function intermediate_key(mcfg)::String
    explicit = String(get(mcfg, "intermediate_key", ""))
    !isempty(explicit) && return explicit
    key = string(mcfg["operator"], mcfg["phase"])
    ch = String(get(mcfg, "channel", ""))
    !isempty(ch) && (key *= "_" * ch)
    return key
end

function collect_base_xcorr_names(cfg, start_names::AbstractVector{String})::Set{String}
    visited = Set{String}()
    bases = Set{String}()
    stack = copy(String.(start_names))
    while !isempty(stack)
        m_name = pop!(stack)
        m_name in visited && continue
        push!(visited, m_name)
        mcfg = get(cfg, m_name, nothing)
        mcfg isa AbstractDict || continue
        if Int8(get(mcfg, "is_composed", 0)) == 0
            String(get(mcfg, "operator", "")) == "Xcorr" && push!(bases, m_name)
        else
            for b in String.(get(mcfg, "bases", String[]))
                push!(stack, b)
            end
        end
    end
    return bases
end

function module_target_keys(cfg, module_name::String)::Set{String}
    bases = collect_base_xcorr_names(cfg, [module_name])
    return Set{String}(intermediate_key(cfg[b]) for b in bases if haskey(cfg[b], "phase"))
end

function read_topk_col(h5::HDF5.File, key::String, field::String, k_pos::Int)::Vector{Float64}
    path = "/top_k/intermediates/$key/$field"
    haskey(h5, path) || error("output: missing top-k intermediate dataset $path")
    dset = h5[path]
    ndims(dset) == 2 || error("output: $path is not a 2D matrix")
    1 <= k_pos <= size(dset, 2) ||
        error("output: $path column index $k_pos out of range 1:$(size(dset, 2))")
    return Float64.(vec(dset[:, k_pos]))
end

function parse_output_args(args::Vector{String})
    cli_plan = nothing
    cli_assess = nothing
    cli_method = nothing
    cli_gf_moment = nothing
    i = 1
    while i <= length(args)
        flag = args[i]
        if flag == "--plan"
            i < length(args) || error("output: missing value for --plan")
            cli_plan = args[i + 1]
            i += 2
        elseif flag == "--assess"
            i < length(args) || error("output: missing value for --assess")
            cli_assess = args[i + 1]
            i += 2
        elseif flag == "--magnitude-method"
            i < length(args) || error("output: missing value for --magnitude-method")
            cli_method = args[i + 1]
            i += 2
        elseif flag == "--gf-moment"
            i < length(args) || error("output: missing value for --gf-moment")
            parsed = tryparse(Float64, args[i + 1])
            parsed === nothing && error("output: invalid --gf-moment value '$(args[i + 1])'")
            cli_gf_moment = parsed
            i += 2
        else
            error("output: unknown argument '$flag'")
        end
    end
    return (
        plan = cli_plan,
        assess = cli_assess,
        magnitude_method = cli_method,
        gf_moment = cli_gf_moment,
    )
end

cli = parse_output_args(ARGS)
data_dir = ENV["DATA_DIR"]
run_dir = isempty(strip(get(ENV, "RUN_DIR", ""))) ? data_dir : ENV["RUN_DIR"]
mkpath(run_dir)
StageLog.setup_logger!("output", joinpath(run_dir, "output.log"))
t_start = time_ns()

db_path = joinpath(data_dir, "database.h5")
status_dir = joinpath(run_dir, "status")
out_path = joinpath(run_dir, "output.h5")

plan_path, plan_iter =
    cli.plan !== nothing ? (cli.plan, nothing) : IO.find_latest_file(status_dir, "plan_")
assess_path, assess_iter =
    cli.assess !== nothing ? (cli.assess, nothing) : IO.find_latest_file(status_dir, "assess_")

@info "output stage started (plan=$plan_path, assess=$assess_path)"

# === 1. Read database metadata, virtual /plan, and best-trial slices from /top_k ===
plan = IO.read_plan(plan_path)
n_trials = Int(Search.plan_n_trials(plan))
n_trials > 0 || error("output: plan has no trials")
iter_n = Int(plan.iteration)

cfg = IO.read_config(db_path)

env_method = strip(get(ENV, "FM_MAGNITUDE_METHOD", ""))
raw_method = if cli.magnitude_method !== nothing
    cli.magnitude_method
elseif !isempty(env_method)
    env_method
elseif haskey(cfg, "magnitude_method")
    cfg["magnitude_method"]
else
    "rms_median"
end
magnitude_method = MT.normalize_magnitude_method(raw_method)

env_gf_moment = strip(get(ENV, "FM_GF_MOMENT", ""))
raw_gf_moment = if cli.gf_moment !== nothing
    cli.gf_moment
elseif !isempty(env_gf_moment)
    parsed = tryparse(Float64, env_gf_moment)
    parsed === nothing && error("output: invalid FM_GF_MOMENT value '$env_gf_moment'")
    parsed
elseif haskey(cfg, "gf_moment")
    Float64(cfg["gf_moment"])
else
    1.0
end
(isfinite(raw_gf_moment) && raw_gf_moment > 0.0) ||
    error("output: gf_moment must be finite and positive, got $raw_gf_moment")
gf_moment = Float64(raw_gf_moment)

event = IO.read_event(db_path)
stations = IO.read_stations(db_path)
uniq_stations = [s.id for s in stations]
station_pos = Dict(id => i for (i, id) in enumerate(uniq_stations))

_ps = IO.read_paraspace(db_path)
paraspace_strike = Float64.(_ps["strike"])
paraspace_dip = Float64.(_ps["dip"])
paraspace_rake = Float64.(_ps["rake"])
paraspace_iso = Float64.(_ps["iso"])
paraspace_clvd = Float64.(_ps["clvd"])
paraspace_lat = Float64.(_ps["latitude"])
paraspace_lon = Float64.(_ps["longitude"])
paraspace_depth = Float64.(_ps["depth"])
paraspace_duration = Float64.(_ps["duration"])

snapshot = h5open(db_path, "r") do db_h5
    h5open(assess_path, "r") do assess_h5
        if haskey(assess_h5, "/meta/iteration")
            a_iter = Int(read(assess_h5["/meta/iteration"]))
            a_iter == iter_n ||
                error("output: assess iteration ($a_iter) != plan iteration ($iter_n)")
        end
        haskey(assess_h5, "/aggregate/total") || error("output: missing /aggregate/total")
        total = Float64.(read(assess_h5["/aggregate/total"]))
        length(total) == n_trials ||
            error("output: /aggregate/total length $(length(total)) != N_trials ($n_trials)")

        best_idx = argmin(total)
        isfinite(total[best_idx]) ||
            error("output: all trials have non-finite aggregate misfit")
        best_dec = Search.decode_trial(plan, best_idx)
        best_loc_idx = Int(best_dec.location_idx)
        best_freq_idx = Int(best_dec.freq_idx)
        best_dur_idx = Int(best_dec.duration_idx)
        best_dur = paraspace_duration[best_dur_idx]
        best_mt = MT.sdr_to_mt(
            paraspace_strike[best_dec.strike_idx],
            paraspace_dip[best_dec.dip_idx],
            paraspace_rake[best_dec.rake_idx],
            paraspace_iso[best_dec.iso_idx],
            paraspace_clvd[best_dec.clvd_idx],
        )

        haskey(assess_h5, "/top_k/trial_idx") || error("output: missing /top_k/trial_idx")
        top_k_ids = Int64.(read(assess_h5["/top_k/trial_idx"]))
        k_pos = findfirst(==(Int64(best_idx)), top_k_ids)
        k_pos !== nothing ||
            error("output: best trial #$best_idx not found in /top_k/trial_idx")

        haskey(assess_h5, "/top_k/misfits") || error("output: missing /top_k/misfits")
        misfits_grp = assess_h5["/top_k/misfits"]
        misfits_best = Dict{String, Vector{Float64}}()
        misfit_channel_id = Dict{String, Vector{String}}()
        misfit_station_idx = Dict{String, Vector{Int32}}()
        for raw_name in keys(misfits_grp)
            name = String(raw_name)
            dset = misfits_grp[raw_name]
            ndims(dset) == 2 || error("output: /top_k/misfits/$name is not a 2D matrix")
            1 <= k_pos <= size(dset, 2) || error(
                "output: /top_k/misfits/$name column count $(size(dset, 2)) < k_pos ($k_pos)",
            )
            misfits_best[name] = Float64.(vec(dset[:, k_pos]))

            idx_ch_path = "/misfit_index/$name/channel_id"
            if haskey(assess_h5, idx_ch_path)
                misfit_channel_id[name] = String.(read(assess_h5[idx_ch_path]))
            elseif haskey(cfg, name) &&
                   Int8(get(cfg[name], "is_composed", 0)) == 0 &&
                   haskey(cfg[name], "phase")
                key = intermediate_key(cfg[name])
                if haskey(db_h5, "/$key/channel_id")
                    misfit_channel_id[name] = String.(read(db_h5["/$key/channel_id"]))
                end
            end

            idx_st_path = "/misfit_index/$name/station_idx"
            if haskey(assess_h5, idx_st_path)
                misfit_station_idx[name] = Int32.(read(assess_h5[idx_st_path]))
            end
        end

        all_cfg_names =
            haskey(cfg, "misfit_modules") ? String.(cfg["misfit_modules"]) :
            sort(collect(keys(misfits_best)))
        active_base_names = collect_base_xcorr_names(cfg, collect(keys(misfits_best)))
        candidate_names = [n for n in all_cfg_names if n in active_base_names]
        for n in sort(collect(active_base_names))
            !(n in candidate_names) && push!(candidate_names, n)
        end
        seen_keys = Set{String}()
        xcorr_bases = Vector{NamedTuple{(:name, :phase, :key), Tuple{String, String, String}}}()
        for m_name in candidate_names
            mcfg = get(cfg, m_name, nothing)
            mcfg isa AbstractDict || continue
            Int8(get(mcfg, "is_composed", 0)) == 0 || continue
            String(get(mcfg, "operator", "")) == "Xcorr" || continue
            haskey(mcfg, "phase") || continue
            key = intermediate_key(mcfg)
            haskey(db_h5, "/$key/channel_id") || continue
            key in seen_keys && continue
            push!(seen_keys, key)
            push!(xcorr_bases, (name = m_name, phase = String(mcfg["phase"]), key = key))
        end
        sort!(xcorr_bases; by = b -> (b.phase == "P" ? 0 : b.phase == "S" ? 1 : 2, b.name))

        xcorr_data = Dict{
            String,
            NamedTuple{
                (:chs, :sta_idxs, :cc_row, :lag_row, :obs_energy, :syn_energy, :dot_obs_syn),
                Tuple{
                    Vector{String},
                    Vector{Int},
                    Vector{Float64},
                    Vector{Float64},
                    Vector{Float64},
                    Vector{Float64},
                    Vector{Float64},
                },
            },
        }()
        for base in xcorr_bases
            chs = String.(read(db_h5["/$(base.key)/channel_id"]))
            sta_idxs = Int.(read(db_h5["/$(base.key)/station_idx"]))
            cc_row = read_topk_col(assess_h5, base.key, "cc_max", k_pos)
            lag_row = read_topk_col(assess_h5, base.key, "best_lag", k_pos)
            n_entries = length(chs)
            obs_e = fill(NaN, n_entries)
            syn_e = fill(NaN, n_entries)
            dot_os = fill(NaN, n_entries)

            base_band_count = length(cfg[base.name]["band_low"])
            local_freq_idx = base_band_count == 1 ? 1 : best_freq_idx
            stf_pad =
                haskey(db_h5, "/$(base.key)/stf_pad") ? Int(read(db_h5["/$(base.key)/stf_pad"])) : 0
            obs_path = "/$(base.key)/obs/$local_freq_idx/obs"
            gf_path = "/$(base.key)/gf/$best_loc_idx/$local_freq_idx/gf"
            if haskey(db_h5, obs_path) && haskey(db_h5, gf_path)
                obs_mat = Float64.(read(db_h5[obs_path]))
                gf_arr = Float64.(read(db_h5[gf_path]))
                ndims(obs_mat) == 2 && size(obs_mat, 1) == n_entries ||
                    error("output: unexpected shape for $obs_path: $(size(obs_mat))")
                n_samples = size(obs_mat, 2)
                expected_gf_shape = (n_entries, 6, n_samples + 2 * stf_pad)
                ndims(gf_arr) == 3 && size(gf_arr) == expected_gf_shape || error(
                    "output: unexpected shape for $gf_path: $(size(gf_arr)), expected $expected_gf_shape",
                )
                n_pad = n_samples + 2 * stf_pad
                syn_pad = Vector{Float64}(undef, n_pad)
                for i in 1:n_entries
                    isfinite(lag_row[i]) || continue
                    lag = round(Int, lag_row[i])
                    # Match forward/src/data_cache.cpp lag convention: obs[t + lag] pairs with syn[t].
                    syn_start = lag < 0 ? 1 - lag : 1
                    syn_end = lag > 0 ? n_samples - lag : n_samples
                    syn_start <= syn_end || continue
                    for t in 1:n_pad
                        s = 0.0
                        for c in 1:6
                            s += gf_arr[i, c, t] * best_mt[c]
                        end
                        syn_pad[t] = s
                    end
                    syn_conv = Signal.convolve_gaussian_stf(
                        syn_pad,
                        best_dur,
                        stations[sta_idxs[i]].dt,
                    )
                    syn_trace = @view syn_conv[(stf_pad + 1):(stf_pad + n_samples)]
                    oe = 0.0
                    se = 0.0
                    dt_os = 0.0
                    for t in syn_start:syn_end
                        o = obs_mat[i, t + lag]
                        g = syn_trace[t]
                        oe += o * o
                        se += g * g
                        dt_os += o * g
                    end
                    obs_e[i] = oe
                    syn_e[i] = se
                    dot_os[i] = dt_os
                end
            end

            xcorr_data[base.name] = (
                chs = chs,
                sta_idxs = sta_idxs,
                cc_row = cc_row,
                lag_row = lag_row,
                obs_energy = obs_e,
                syn_energy = syn_e,
                dot_obs_syn = dot_os,
            )
        end

        st_tot_dset = assess_h5["/top_k/station_total"]
        size(st_tot_dset, 1) == length(uniq_stations) ||
            error("output: station aggregate does not match station table")
        1 <= k_pos <= size(st_tot_dset, 2) || error(
            "output: /top_k/station_total column count $(size(st_tot_dset, 2)) < k_pos ($k_pos)",
        )
        station_misfit_total = Float64.(vec(st_tot_dset[:, k_pos]))

        return (
            total = total,
            best_idx = best_idx,
            best_dec = best_dec,
            misfits_best = misfits_best,
            misfit_channel_id = misfit_channel_id,
            misfit_station_idx = misfit_station_idx,
            xcorr_bases = xcorr_bases,
            xcorr_data = xcorr_data,
            station_misfit_total = station_misfit_total,
        )
    end
end
total = snapshot.total
best_idx = snapshot.best_idx
best_dec = snapshot.best_dec
misfits_best = snapshot.misfits_best
misfit_channel_id = snapshot.misfit_channel_id
misfit_station_idx = snapshot.misfit_station_idx
xcorr_bases = snapshot.xcorr_bases
xcorr_data = snapshot.xcorr_data
station_misfit_total = snapshot.station_misfit_total

modules = sort(collect(keys(misfits_best)))

# === 2. Best trial summary ===
best = (
    strike = paraspace_strike[best_dec.strike_idx],
    dip = paraspace_dip[best_dec.dip_idx],
    rake = paraspace_rake[best_dec.rake_idx],
    iso = paraspace_iso[best_dec.iso_idx],
    clvd = paraspace_clvd[best_dec.clvd_idx],
    latitude = paraspace_lat[best_dec.location_idx],
    longitude = paraspace_lon[best_dec.location_idx],
    depth = paraspace_depth[best_dec.location_idx],
    location_idx = best_dec.location_idx,
    freq_idx = best_dec.freq_idx,
    duration = paraspace_duration[best_dec.duration_idx],
    duration_idx = best_dec.duration_idx,
    misfit = total[best_idx],
)
@info "best trial #$best_idx: SDR=$(best.strike),$(best.dip),$(best.rake) iso=$(best.iso) clvd=$(best.clvd) loc=($(best.latitude),$(best.longitude),$(best.depth) km) duration=$(best.duration) s misfit=$(best.misfit)"

# === 3. solution (origin time derived below from best_lag) ===
mt = MT.sdr_to_mt(best.strike, best.dip, best.rake, best.iso, best.clvd)
solution = Dict{String, Any}(
    "strike" => best.strike,
    "dip" => best.dip,
    "rake" => best.rake,
    "iso" => best.iso,
    "clvd" => best.clvd,
    "latitude" => best.latitude,
    "longitude" => best.longitude,
    "depth" => best.depth,
    "location_idx" => Float64(best.location_idx),
    "freq_idx" => Float64(best.freq_idx),
    "duration" => best.duration,
    "duration_idx" => Float64(best.duration_idx),
    "moment_tensor" => mt,
    "misfit" => best.misfit,
)

# === 4. Uncertainty: parameter spread in the best neighborhood ===
thr = best.misfit + 0.05 * abs(best.misfit)
nb = findall(x -> isfinite(x) && x <= thr, total)
isempty(nb) && (nb = [best_idx])
nb_strikes = Vector{Float64}(undef, length(nb))
nb_dips = Vector{Float64}(undef, length(nb))
nb_rakes = Vector{Float64}(undef, length(nb))
nb_isos = Vector{Float64}(undef, length(nb))
nb_clvds = Vector{Float64}(undef, length(nb))
nb_lats = Vector{Float64}(undef, length(nb))
nb_lons = Vector{Float64}(undef, length(nb))
nb_depths = Vector{Float64}(undef, length(nb))
for (k, t) in enumerate(nb)
    d = Search.decode_trial(plan, t)
    nb_strikes[k] = paraspace_strike[d.strike_idx]
    nb_dips[k] = paraspace_dip[d.dip_idx]
    nb_rakes[k] = paraspace_rake[d.rake_idx]
    nb_isos[k] = paraspace_iso[d.iso_idx]
    nb_clvds[k] = paraspace_clvd[d.clvd_idx]
    nb_lats[k] = paraspace_lat[d.location_idx]
    nb_lons[k] = paraspace_lon[d.location_idx]
    nb_depths[k] = paraspace_depth[d.location_idx]
end
uncertainty = Dict{String, Any}(
    "strike_std" => circular_strike_std(nb_strikes, best.strike),
    "dip_std" => safe_std(nb_dips),
    "rake_std" => safe_std(nb_rakes),
    "iso_std" => safe_std(nb_isos),
    "clvd_std" => safe_std(nb_clvds),
    "latitude_range" => [minimum(nb_lats), maximum(nb_lats)],
    "longitude_range" => [minimum(nb_lons), maximum(nb_lons)],
    "depth_range" => [minimum(nb_depths), maximum(nb_depths)],
    "freq_test_misfit_curve" => fill(NaN, 1, 1),
)

# === 5. per_phase: entries across discovered Xcorr base modules at best_idx ===
phase_base_count = Dict{String, Int}()
for base in xcorr_bases
    phase_base_count[base.phase] = get(phase_base_count, base.phase, 0) + 1
end

phase_ids = String[]
phase_channels = String[]
phase_keys = String[]
stations_phase = String[]
phase_types = String[]
phase_pos = Dict{Tuple{String, String}, Int}()
for base in xcorr_bases
    multi = phase_base_count[base.phase] > 1
    for c in xcorr_data[base.name].chs
        pkey = (c, base.key)
        haskey(phase_pos, pkey) && continue
        pid = multi ? string(c, ".", base.phase, "@", base.key) : string(c, ".", base.phase)
        push!(phase_ids, pid)
        push!(phase_channels, c)
        push!(phase_keys, base.key)
        push!(phase_types, base.phase)
        push!(stations_phase, join(split(c, ".")[1:2], "."))
        phase_pos[pkey] = length(phase_ids)
    end
end
n_phases = length(phase_ids)

misfit_per_module = fill(NaN, length(modules), n_phases)
for (ri, m) in enumerate(modules)
    vals = misfits_best[m]
    mids = get(misfit_channel_id, m, String[])
    if !isempty(mids) && length(mids) == length(vals)
        target_keys = module_target_keys(cfg, m)
        for pkey_target in target_keys
            for (ei, c) in enumerate(mids)
                pi = get(phase_pos, (c, pkey_target), nothing)
                pi !== nothing && (misfit_per_module[ri, pi] = vals[ei])
            end
        end
    elseif isempty(mids) && length(vals) == length(uniq_stations)
        for (pi, st) in enumerate(stations_phase)
            si = get(station_pos, st, nothing)
            si !== nothing && (misfit_per_module[ri, pi] = vals[si])
        end
    end
end

cross_corr = fill(NaN, n_phases)
time_shift = fill(NaN, n_phases)
obs_energy_phase = fill(NaN, n_phases)
syn_energy_phase = fill(NaN, n_phases)
dot_obs_syn_phase = fill(NaN, n_phases)
for base in xcorr_bases
    d = xcorr_data[base.name]
    if length(d.cc_row) == length(d.chs) && length(d.lag_row) == length(d.chs)
        for (i, c) in enumerate(d.chs)
            pi = get(phase_pos, (c, base.key), nothing)
            if pi !== nothing
                cross_corr[pi] = d.cc_row[i]
                time_shift[pi] = d.lag_row[i] * stations[d.sta_idxs[i]].dt
                obs_energy_phase[pi] = d.obs_energy[i]
                syn_energy_phase[pi] = d.syn_energy[i]
                dot_obs_syn_phase[pi] = d.dot_obs_syn[i]
            end
        end
    end
end

mag = MT.estimate_magnitude(
    obs_energy_phase,
    syn_energy_phase,
    dot_obs_syn_phase;
    method = magnitude_method,
    gf_moment = gf_moment,
)
if !isfinite(mag.magnitude)
    @warn "output: unable to estimate finite magnitude (method=$(mag.method), n_used=$(mag.n_used), gf_moment=$gf_moment)"
end
@info "magnitude ($(mag.method), gf_moment=$gf_moment N·m, n_used=$(mag.n_used)): Mw=$(mag.magnitude) ± $(mag.magnitude_std), M0=$(mag.scalar_moment) N·m"

solution["scalar_moment"] = mag.scalar_moment
solution["magnitude"] = mag.magnitude
solution["magnitude_method"] = mag.method
uncertainty["magnitude_std"] = mag.magnitude_std

valid_shifts = filter(isfinite, time_shift)
origin_time_shift = isempty(valid_shifts) ? 0.0 : mean(valid_shifts)
origin_time_std = length(valid_shifts) >= 2 ? std(valid_shifts) : 0.0
origin_time = if isempty(event.origintime)
    ""
else
    Dates.format(
        DateTime(event.origintime) + Millisecond(round(Int, origin_time_shift * 1000.0)),
        dateformat"yyyy-mm-ddTHH:MM:SS.sss",
    )
end
solution["origin_time"] = origin_time
solution["origin_time_shift"] = origin_time_shift
uncertainty["origin_time_std"] = origin_time_std

per_phase = Dict{String, Any}(
    "phase_id" => phase_ids,
    "station_id" => stations_phase,
    "phase_type" => phase_types,
    "misfit_per_module" => misfit_per_module,
    "selected" => ones(Int32, n_phases),
    "cross_correlation" => cross_corr,
    "time_shift" => time_shift,
)

# === 6. per_station_summary ===
n_st_cross = zeros(Int32, length(uniq_stations))
for st in stations_phase
    si = get(station_pos, st, nothing)
    si !== nothing && (n_st_cross[si] += Int32(1))
end
mean_cc = zeros(length(uniq_stations))
for (si, st) in enumerate(uniq_stations)
    phis = findall(==(st), stations_phase)
    isempty(phis) && continue
    valid_cc = filter(isfinite, cross_corr[phis])
    mean_cc[si] = isempty(valid_cc) ? NaN : mean(valid_cc)
end

station_misfit_per_module = zeros(length(modules), length(uniq_stations))
for (ri, name) in enumerate(modules)
    values = misfits_best[name]
    mcfg = get(cfg, name, Dict{String, Any}())
    make_absolute =
        Int8(get(mcfg, "is_composed", 0)) == 0 &&
        String(get(mcfg, "operator", "")) == "Xcorr" &&
        String(get(mcfg, "output", "")) == "best_lag"
    station_idx = get(misfit_station_idx, name, nothing)
    if station_idx === nothing
        length(values) == length(uniq_stations) || continue
        station_idx = Int32.(1:length(uniq_stations))
    end
    for (value, si) in zip(values, station_idx)
        isfinite(value) || continue
        1 <= si <= length(uniq_stations) || continue
        station_misfit_per_module[ri, si] += make_absolute ? abs(value) : value
    end
end

per_station_summary = Dict{String, Any}(
    "station_id" => uniq_stations,
    "n_phases" => n_st_cross,
    "mean_cross_correlation" => mean_cc,
    "misfit_per_module" => station_misfit_per_module,
    "misfit_total" => station_misfit_total,
)

# === 7. summary ===
summary = Dict{String, Any}(
    "total_iterations" => Int32(iter_n + 1),
    "total_trials" => Int64(n_trials),
    "convergence_reason" => "single iteration",
)

# === 8. Write output.h5 ===
IO.write_output(out_path, solution, uncertainty, per_phase, per_station_summary, summary)
@info "wrote $out_path"

# === 9. Write the machine-readable TOML result ===
function toml_rows(a::AbstractMatrix)
    return [collect(a[i, :]) for i in axes(a, 1)]
end

text_result = Dict{String, Any}(
    "format_version" => 1,
    "solution" => solution,
    "uncertainty" => merge(
        uncertainty,
        Dict("freq_test_misfit_curve" => toml_rows(uncertainty["freq_test_misfit_curve"])),
    ),
    "summary" => summary,
    "per_phase" => merge(
        per_phase,
        Dict(
            "misfit_modules" => modules,
            "misfit_per_module" => toml_rows(per_phase["misfit_per_module"]),
        ),
    ),
    "per_station_summary" => merge(
        per_station_summary,
        Dict(
            "misfit_modules" => modules,
            "misfit_per_module" => toml_rows(per_station_summary["misfit_per_module"]),
        ),
    ),
)
text_path = joinpath(run_dir, "result.toml")
open(text_path, "w") do io
    TOML.print(io, text_result)
end
@info "wrote $text_path"
@info "output: timing ms: total=$(round((time_ns() - t_start) / 1.0e6; digits = 1))"
