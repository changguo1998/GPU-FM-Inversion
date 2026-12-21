#!/usr/bin/env julia
#
# output.jl - Compile final output.
#
# Reads /misfits and /trials from the latest status_N.h5 plus database metadata,
# selects the best trial, and writes output.h5 groups.
#
# Current limitations:
#   - assess sums objectives channel → station → trial;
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

data_dir = ENV["DATA_DIR"]
StageLog.setup_logger!("output", joinpath(data_dir, "output.log"))

db_path = joinpath(data_dir, "database.h5")
status_dir = joinpath(data_dir, "status")
out_path = joinpath(data_dir, "output.h5")

status_path, iter_n = IO.find_latest_status(status_dir)

@info "output stage started (status $status_path, iteration $iter_n)"

# === 1. Read trials and misfits ===
trials = IO.read_trials(status_path)
misfits = IO.read_misfits(status_path)  # Dict{Symbol, Matrix{Float64}} [entries × trials]
modules = sort(collect(keys(misfits)))
cfg = IO.read_config(db_path)
event = IO.read_event(db_path)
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

# === 2. best trial: use assess's hierarchical sum ===
total = h5open(status_path, "r") do f
    haskey(f, "/aggregate/total") || error("output: missing /aggregate/total")
    return Float64.(read(f["/aggregate/total"]))
end
best_idx = argmin(total)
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
thr = best.misfit * 1.05
nb = findall(total .<= thr)
nb2 = length(nb) >= 2 ? nb : [best_idx]
uncertainty = Dict{String, Any}(
    "strike_std" => std(paraspace_strike[trials.strike_idx[nb2]]),
    "dip_std" => std(paraspace_dip[trials.dip_idx[nb2]]),
    "rake_std" => std(paraspace_rake[trials.rake_idx[nb2]]),
    "iso_std" => std(paraspace_iso[trials.iso_idx[nb2]]),
    "clvd_std" => std(paraspace_clvd[trials.clvd_idx[nb2]]),
    "latitude_range" => [
        minimum(paraspace_lat[li] for li in trials.location_idx[nb2]),
        maximum(paraspace_lat[li] for li in trials.location_idx[nb2]),
    ],
    "longitude_range" => [
        minimum(paraspace_lon[li] for li in trials.location_idx[nb2]),
        maximum(paraspace_lon[li] for li in trials.location_idx[nb2]),
    ],
    "depth_range" => [
        minimum(paraspace_depth[li] for li in trials.location_idx[nb2]),
        maximum(paraspace_depth[li] for li in trials.location_idx[nb2]),
    ],
    "freq_test_misfit_curve" => fill(NaN, 1, 1),
)

# === 5. per_phase: XcorrP/XcorrS entries at the best trial ===
function module_has(mod_name::String, field::String)::Bool
    return h5open(f -> haskey(f, "/$mod_name/$field"), db_path, "r")
end

function read_module_field(mod_name::String, field::String)
    return h5open(f -> read(f["/$mod_name/$field"]), db_path, "r")
end

phase_ids = String[]
stations_phase = String[]
phase_types = String[]
for (mod_name, ptype) in ((:XcorrP, "P"), (:XcorrS, "S"))
    if haskey(misfits, mod_name)
        chs = read_module_field(string(mod_name), "channel_id")
        append!(phase_ids, [string(c, ".", ptype) for c in chs])
        append!(phase_types, fill(ptype, length(chs)))
        append!(stations_phase, [join(split(c, ".")[1:2], ".") for c in chs])
    end
end
n_phases = length(phase_ids)

misfit_per_module = zeros(length(modules), n_phases)
stations = IO.read_stations(db_path)

function module_phase_types(module_name::String)::Vector{String}
    mcfg = cfg[module_name]
    haskey(mcfg, "phase") && return [String(mcfg["phase"])]
    phases = String[]
    for base in String.(get(mcfg, "bases", String[]))
        haskey(cfg[base], "phase") && push!(phases, String(cfg[base]["phase"]))
    end
    return unique(phases)
end

for (ri, m) in enumerate(modules)
    if haskey(misfits, m)
        misfit_per_module[ri, :] .= NaN
        index_path = "/misfit_index/$(string(m))"
        mids, phase_types_for_module = h5open(status_path, "r") do f
            if haskey(f, "$index_path/channel_id")
                return String.(read(f["$index_path/channel_id"])), module_phase_types(string(m))
            elseif module_has(string(m), "channel_id")
                return String.(read_module_field(string(m), "channel_id")),
                module_phase_types(string(m))
            end
            return String[], String[]
        end
        isempty(mids) && continue
        if length(mids) == size(misfits[m], 1)
            # A composed channel objective may apply to more than one phase (for example PSR).
            for ptype in phase_types_for_module
                mids_phase = [string(c, ".", ptype) for c in mids]
                for (pi, pid) in enumerate(phase_ids)
                    ei = findfirst(==(pid), mids_phase)
                    ei !== nothing && (misfit_per_module[ri, pi] = misfits[m][ei, best_idx])
                end
            end
        else
            # Rows represent stations (for example Polarity/RelShift). The unique
            # station order matches the forward kernel; Polarity row 1 is the
            # C++ 0-based dummy row, followed by physical stations.
            uids = sort(unique(stations_phase))
            nrows = size(misfits[m], 1)
            for (pi, st) in enumerate(stations_phase)
                k = findfirst(==(st), uids)
                k === nothing && continue
                row = nrows == length(uids) + 1 ? k + 1 : k
                row <= nrows && (misfit_per_module[ri, pi] = misfits[m][row, best_idx])
            end
        end
    end
end

# Cross-correlation and signed time shift: read XcorrP/S cc_max & best_lag at best_idx.
function read_intermediate_row(key::String, field::String, idx::Int)
    return h5open(f -> read(f["/intermediates/$key/$field"])[idx, :], status_path, "r")
end

cross_corr = fill(NaN, n_phases)
time_shift = fill(NaN, n_phases)
for (mod_name, ptype) in ((:XcorrP, "P"), (:XcorrS, "S"))
    if haskey(misfits, mod_name)
        chs = read_module_field(string(mod_name), "channel_id")
        sta_idxs = Int.(read_module_field(string(mod_name), "station_idx"))
        cc_col = Float64.(read_intermediate_row(string(mod_name), "cc_max", best_idx))
        lag_col = Float64.(read_intermediate_row(string(mod_name), "best_lag", best_idx))
        if length(cc_col) == length(chs) && length(lag_col) == length(chs)
            for (i, c) in enumerate(chs)
                pi = findfirst(==(string(c, ".", ptype)), phase_ids)
                if pi !== nothing
                    cross_corr[pi] = cc_col[i]
                    time_shift[pi] = lag_col[i] * stations[sta_idxs[i]].dt
                end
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
uniq_stations = [s.id for s in stations]
n_st_cross = [0.0 for _ in uniq_stations]
for (pi, st) in enumerate(stations_phase)
    si = findfirst(==(st), uniq_stations)
    si !== nothing && (n_st_cross[si] += 1.0)
end
mean_cc = zeros(length(uniq_stations))
for (si, st) in enumerate(uniq_stations)
    phis = findall(==(st), stations_phase)
    isempty(phis) || (mean_cc[si] = mean(cross_corr[phis]))
end

station_misfit_per_module = zeros(length(modules), length(uniq_stations))
for (ri, module_name) in enumerate(modules)
    name = string(module_name)
    values = misfits[module_name][:, best_idx]
    mcfg = cfg[name]
    make_absolute =
        Int8(mcfg["is_composed"]) == 0 &&
        String(mcfg["operator"]) == "Xcorr" &&
        String(mcfg["output"]) == "best_lag"
    station_idx = h5open(status_path, "r") do f
        path = "/misfit_index/$name/station_idx"
        return haskey(f, path) ? Int32.(read(f[path])) : nothing
    end
    if station_idx === nothing
        length(values) == length(uniq_stations) || continue
        station_idx = Int32.(1:length(uniq_stations))
    end
    for (value, si) in zip(values, station_idx)
        isfinite(value) || continue
        station_misfit_per_module[ri, si] += make_absolute ? abs(value) : value
    end
end
station_misfit_total = h5open(status_path, "r") do f
    dataset = f["/aggregate/station/total"]
    size(dataset, 1) == length(uniq_stations) ||
        error("output: station aggregate does not match station table")
    return Float64.(dataset[:, best_idx])
end

per_station_summary = Dict{String, Any}(
    "station_id" => uniq_stations,
    "n_phases" => Int32.(n_st_cross),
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
            "misfit_modules" => String.(modules),
            "misfit_per_module" => toml_rows(per_phase["misfit_per_module"]),
        ),
    ),
    "per_station_summary" => merge(
        per_station_summary,
        Dict(
            "misfit_modules" => String.(modules),
            "misfit_per_module" => toml_rows(per_station_summary["misfit_per_module"]),
        ),
    ),
)
text_path = joinpath(data_dir, "result.toml")
open(text_path, "w") do io
    TOML.print(io, text_result)
end
@info "wrote $text_path"
