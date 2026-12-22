#!/usr/bin/env julia
#
# output.jl - Compile final output.
#
# Reads only the best-trial slices from the latest status_N.h5 plus database
# metadata, resolves physical values via /paraspace, and writes output.h5 and
# result.toml.
#
# Current limitations:
#   - /uncertainty.freq_test_misfit_curve is NaN (not implemented);
#   - /summary/convergence_reason is fixed to "single iteration".
#
# Usage:
#   DATA_DIR=<dir> julia scripts/output.jl

using Dates
using HDF5
using Statistics
using TOML

using StageLog

using IO, MT

safe_std(vals::AbstractVector{<:Real})::Float64 = length(vals) >= 2 ? Float64(std(vals)) : 0.0

function circular_strike_std(strikes::AbstractVector{<:Real}, ref::Float64)::Float64
    length(strikes) >= 2 || return 0.0
    diffs = [mod(Float64(s) - ref + 180.0, 360.0) - 180.0 for s in strikes]
    return Float64(std(diffs))
end

function intermediate_key(mcfg)::String
    key = string(mcfg["operator"], mcfg["phase"])
    ch = String(get(mcfg, "channel", ""))
    !isempty(ch) && (key *= "_" * ch)
    return key
end

function read_intermediate_row(h5::HDF5.File, key::String, field::String, idx::Int)::Vector{Float64}
    path = "/intermediates/$key/$field"
    haskey(h5, path) || error("output: missing intermediate dataset $path")
    dset = h5[path]
    ndims(dset) == 2 || error("output: $path is not a 2D matrix")
    1 <= idx <= size(dset, 1) ||
        error("output: $path trial index $idx out of range 1:$(size(dset, 1))")
    return Float64.(vec(dset[idx, :]))
end

function module_phase_types(cfg, module_name::String)::Vector{String}
    mcfg = get(cfg, module_name, Dict{String, Any}())
    haskey(mcfg, "phase") && return [String(mcfg["phase"])]
    phases = String[]
    for base in String.(get(mcfg, "bases", String[]))
        haskey(cfg, base) && haskey(cfg[base], "phase") && push!(phases, String(cfg[base]["phase"]))
    end
    return unique(phases)
end

data_dir = ENV["DATA_DIR"]
StageLog.setup_logger!("output", joinpath(data_dir, "output.log"))
t_start = time_ns()

db_path = joinpath(data_dir, "database.h5")
status_dir = joinpath(data_dir, "status")
out_path = joinpath(data_dir, "output.h5")

status_path, iter_n = IO.find_latest_status(status_dir)

@info "output stage started (status $status_path, iteration $iter_n)"

# === 1. Read database metadata and best-trial slices (hyperslab, reused handles) ===
trials = IO.read_trials(status_path)
cfg = IO.read_config(db_path)
event = IO.read_event(db_path)
stations = IO.read_stations(db_path)
uniq_stations = [s.id for s in stations]
station_pos = Dict(id => i for (i, id) in enumerate(uniq_stations))

# Physical axis values live only in /paraspace; trials carry indices.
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

n_trials = length(trials.strike_idx)
n_trials > 0 || error("output: status has no trials")

snapshot = h5open(db_path, "r") do db_h5
    h5open(status_path, "r") do status_h5
        haskey(status_h5, "/aggregate/total") || error("output: missing /aggregate/total")
        total = Float64.(read(status_h5["/aggregate/total"]))
        length(total) == n_trials ||
            error("output: /aggregate/total length $(length(total)) != N_trials ($n_trials)")

        best_idx = argmin(total)
        isfinite(total[best_idx]) ||
            error("output: all trials have non-finite aggregate misfit")

        haskey(status_h5, "/misfits") || error("output: missing /misfits")
        misfits_grp = status_h5["/misfits"]
        misfits_best = Dict{String, Vector{Float64}}()
        misfit_channel_id = Dict{String, Vector{String}}()
        misfit_station_idx = Dict{String, Vector{Int32}}()
        for raw_name in keys(misfits_grp)
            name = String(raw_name)
            dset = misfits_grp[raw_name]
            ndims(dset) == 2 || error("output: /misfits/$name is not a 2D matrix")
            size(dset, 2) == n_trials || error(
                "output: /misfits/$name trial count $(size(dset, 2)) != N_trials ($n_trials)",
            )
            misfits_best[name] = Float64.(vec(dset[:, best_idx]))

            idx_ch_path = "/misfit_index/$name/channel_id"
            if haskey(status_h5, idx_ch_path)
                misfit_channel_id[name] = String.(read(status_h5[idx_ch_path]))
            elseif haskey(db_h5, "/$name/channel_id")
                misfit_channel_id[name] = String.(read(db_h5["/$name/channel_id"]))
            end

            idx_st_path = "/misfit_index/$name/station_idx"
            if haskey(status_h5, idx_st_path)
                misfit_station_idx[name] = Int32.(read(status_h5[idx_st_path]))
            end
        end

        # Discover Xcorr base modules dynamically from /config metadata.
        candidate_names =
            haskey(cfg, "misfit_modules") ? String.(cfg["misfit_modules"]) :
            sort(collect(keys(misfits_best)))
        seen_keys = Set{String}()
        xcorr_bases = Vector{NamedTuple{(:name, :phase, :key), Tuple{String, String, String}}}()
        for m_name in candidate_names
            mcfg = get(cfg, m_name, nothing)
            mcfg isa AbstractDict || continue
            Int8(get(mcfg, "is_composed", 0)) == 0 || continue
            String(get(mcfg, "operator", "")) == "Xcorr" || continue
            haskey(mcfg, "phase") || continue
            haskey(db_h5, "/$m_name/channel_id") || continue
            key = intermediate_key(mcfg)
            key in seen_keys && continue
            push!(seen_keys, key)
            push!(xcorr_bases, (name = m_name, phase = String(mcfg["phase"]), key = key))
        end
        sort!(xcorr_bases; by = b -> (b.phase == "P" ? 0 : b.phase == "S" ? 1 : 2, b.name))

        xcorr_data = Dict{
            String,
            NamedTuple{
                (:chs, :sta_idxs, :cc_row, :lag_row),
                Tuple{Vector{String}, Vector{Int}, Vector{Float64}, Vector{Float64}},
            },
        }()
        for base in xcorr_bases
            chs = String.(read(db_h5["/$(base.name)/channel_id"]))
            sta_idxs = Int.(read(db_h5["/$(base.name)/station_idx"]))
            cc_row = read_intermediate_row(status_h5, base.key, "cc_max", best_idx)
            lag_row = read_intermediate_row(status_h5, base.key, "best_lag", best_idx)
            xcorr_data[base.name] =
                (chs = chs, sta_idxs = sta_idxs, cc_row = cc_row, lag_row = lag_row)
        end

        st_tot_dset = status_h5["/aggregate/station/total"]
        size(st_tot_dset, 1) == length(uniq_stations) ||
            error("output: station aggregate does not match station table")
        size(st_tot_dset, 2) == n_trials || error(
            "output: station aggregate trial count $(size(st_tot_dset, 2)) != N_trials ($n_trials)",
        )
        station_misfit_total = Float64.(vec(st_tot_dset[:, best_idx]))

        return (
            total = total,
            best_idx = best_idx,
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
misfits_best = snapshot.misfits_best
misfit_channel_id = snapshot.misfit_channel_id
misfit_station_idx = snapshot.misfit_station_idx
xcorr_bases = snapshot.xcorr_bases
xcorr_data = snapshot.xcorr_data
station_misfit_total = snapshot.station_misfit_total

modules = sort(collect(keys(misfits_best)))

# === 2. Best trial summary ===
best = (
    strike = paraspace_strike[trials.strike_idx[best_idx]],
    dip = paraspace_dip[trials.dip_idx[best_idx]],
    rake = paraspace_rake[trials.rake_idx[best_idx]],
    iso = paraspace_iso[trials.iso_idx[best_idx]],
    clvd = paraspace_clvd[trials.clvd_idx[best_idx]],
    latitude = paraspace_lat[trials.location_idx[best_idx]],
    longitude = paraspace_lon[trials.location_idx[best_idx]],
    depth = paraspace_depth[trials.location_idx[best_idx]],
    location_idx = trials.location_idx[best_idx],
    freq_idx = trials.freq_idx[best_idx],
    duration = paraspace_duration[trials.duration_idx[best_idx]],
    duration_idx = trials.duration_idx[best_idx],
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
uncertainty = Dict{String, Any}(
    "strike_std" => circular_strike_std(paraspace_strike[trials.strike_idx[nb]], best.strike),
    "dip_std" => safe_std(paraspace_dip[trials.dip_idx[nb]]),
    "rake_std" => safe_std(paraspace_rake[trials.rake_idx[nb]]),
    "iso_std" => safe_std(paraspace_iso[trials.iso_idx[nb]]),
    "clvd_std" => safe_std(paraspace_clvd[trials.clvd_idx[nb]]),
    "latitude_range" => [
        minimum(paraspace_lat[li] for li in trials.location_idx[nb]),
        maximum(paraspace_lat[li] for li in trials.location_idx[nb]),
    ],
    "longitude_range" => [
        minimum(paraspace_lon[li] for li in trials.location_idx[nb]),
        maximum(paraspace_lon[li] for li in trials.location_idx[nb]),
    ],
    "depth_range" => [
        minimum(paraspace_depth[li] for li in trials.location_idx[nb]),
        maximum(paraspace_depth[li] for li in trials.location_idx[nb]),
    ],
    "freq_test_misfit_curve" => fill(NaN, 1, 1),
)

# === 5. per_phase: entries across discovered Xcorr base modules at best_idx ===
phase_ids = String[]
stations_phase = String[]
phase_types = String[]
seen_pids = Set{String}()
for base in xcorr_bases
    for c in xcorr_data[base.name].chs
        pid = string(c, ".", base.phase)
        pid in seen_pids && continue
        push!(seen_pids, pid)
        push!(phase_ids, pid)
        push!(phase_types, base.phase)
        push!(stations_phase, join(split(c, ".")[1:2], "."))
    end
end
n_phases = length(phase_ids)
phase_pos = Dict(pid => i for (i, pid) in enumerate(phase_ids))

misfit_per_module = fill(NaN, length(modules), n_phases)
for (ri, m) in enumerate(modules)
    vals = misfits_best[m]
    mids = get(misfit_channel_id, m, String[])
    if !isempty(mids) && length(mids) == length(vals)
        # Channel-indexed objectives may apply to more than one phase (for example PSR).
        for ptype in module_phase_types(cfg, m)
            for (ei, c) in enumerate(mids)
                pi = get(phase_pos, string(c, ".", ptype), nothing)
                pi !== nothing && (misfit_per_module[ri, pi] = vals[ei])
            end
        end
    elseif isempty(mids) && length(vals) == length(uniq_stations)
        # Native station-level objective aligned with /station/id (for example StdDev).
        for (pi, st) in enumerate(stations_phase)
            si = get(station_pos, st, nothing)
            si !== nothing && (misfit_per_module[ri, pi] = vals[si])
        end
    end
end

# Cross-correlation and signed time shift at best_idx.
cross_corr = fill(NaN, n_phases)
time_shift = fill(NaN, n_phases)
for base in xcorr_bases
    d = xcorr_data[base.name]
    if length(d.cc_row) == length(d.chs) && length(d.lag_row) == length(d.chs)
        for (i, c) in enumerate(d.chs)
            pi = get(phase_pos, string(c, ".", base.phase), nothing)
            if pi !== nothing
                cross_corr[pi] = d.cc_row[i]
                time_shift[pi] = d.lag_row[i] * stations[d.sta_idxs[i]].dt
            end
        end
    end
end

# Derive origin time shift from signed phase lags (positive lag = later arrival = later origin).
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
    "total_trials" => Int32(n_trials),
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
text_path = joinpath(data_dir, "result.toml")
open(text_path, "w") do io
    TOML.print(io, text_result)
end
@info "wrote $text_path"
@info "output: timing ms: total=$(round((time_ns() - t_start) / 1.0e6; digits = 1))"
