#!/usr/bin/env julia

using HDF5
using LinearAlgebra
using Printf
using IO
using Search
using Signal

length(ARGS) == 5 || error(
    "usage: extract_waveform_comparison.jl <database.h5> <plan_N.h5> <assess_N.h5> <output.h5> <output-dir>",
)

database_path, plan_path, assess_path, result_path, output_dir = ARGS
mkpath(output_dir)

function best_topk_col(assess::HDF5.File, path::String, k_pos::Int, channel_count::Int)
    haskey(assess, path) || error("missing top-k intermediate dataset $path")
    dset = assess[path]
    ndims(dset) == 2 && size(dset, 1) == channel_count && 1 <= k_pos <= size(dset, 2) ||
        error("unexpected shape for $path: $(size(dset)) (expected ($channel_count, >=$k_pos))")
    return vec(dset[:, k_pos])
end

function intermediate_key(mcfg)::String
    explicit = String(get(mcfg, "intermediate_key", ""))
    !isempty(explicit) && return explicit
    key = string(mcfg["operator"], mcfg["phase"])
    ch = String(get(mcfg, "channel", ""))
    !isempty(ch) && (key *= "_" * ch)
    return key
end

function active_base_names(cfg, assess::HDF5.File)::Set{String}
    eval_modules = if haskey(assess, "/meta/modules")
        String.(read(assess["/meta/modules"]))
    elseif haskey(assess, "/top_k/misfits")
        String.(keys(assess["/top_k/misfits"]))
    else
        return Set{String}()
    end
    visited = Set{String}()
    bases = Set{String}()
    stack = copy(eval_modules)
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

function discover_phase_modules(cfg, database::HDF5.File, assess::HDF5.File)
    all_names =
        haskey(cfg, "misfit_modules") ? String.(cfg["misfit_modules"]) : sort(collect(keys(cfg)))
    active = active_base_names(cfg, assess)
    preferred = [n for n in all_names if n in active]
    candidate_names = isempty(preferred) ? all_names : preferred
    found = Dict{String, NamedTuple{(:name, :phase, :key), Tuple{String, String, String}}}()
    found_is_full = Dict{String, Bool}()
    for m_name in candidate_names
        mcfg = get(cfg, m_name, nothing)
        mcfg isa AbstractDict || continue
        Int8(get(mcfg, "is_composed", 0)) == 0 || continue
        String(get(mcfg, "operator", "")) == "Xcorr" || continue
        phase = String(get(mcfg, "phase", ""))
        phase in ("P", "S") || continue
        key = intermediate_key(mcfg)
        haskey(database, "/$key") || continue
        is_full = isempty(String(get(mcfg, "channel", "")))
        if !haskey(found, phase) || (is_full && !found_is_full[phase])
            found[phase] = (name = m_name, phase = phase, key = key)
            found_is_full[phase] = is_full
        end
    end
    isempty(found) && error("no Xcorr P/S module found in database")
    return found
end

function empty_placeholder_panel()::Matrix{Float64}
    panel = fill(NaN, 2, 7)
    panel[:, 1] = [-1.0, 1.0]
    return panel
end

function shift_synthetic(synthetic, lag)
    aligned = zeros(Float64, length(synthetic))
    for sample in eachindex(aligned)
        source = sample - lag
        checkbounds(Bool, synthetic, source) && (aligned[sample] = synthetic[source])
    end
    return aligned
end

function trim_aligned_waveforms(observed, synthetic, arrival_sample, pre_samples, post_samples, lag)
    window = (arrival_sample - pre_samples):(arrival_sample + post_samples)
    first(window) >= 1 && last(window) <= length(observed) ||
        error("observation window is outside the full waveform")
    last(window) <= length(synthetic) || error("synthetic window is outside the full waveform")
    aligned = shift_synthetic(synthetic, lag)
    return observed[window], aligned[window]
end

function normalized_trace(trace)
    scale = maximum(abs, trace; init = 0.0)
    return scale > 0.0 ? 0.75 .* trace ./ scale : zeros(Float64, length(trace))
end

function correlation(observed, synthetic)
    denominator = norm(observed) * norm(synthetic)
    return denominator > 0.0 ? dot(observed, synthetic) / denominator : 0.0
end

function component_name(channel_id)
    parts = split(channel_id, '.')
    isempty(parts) && error("invalid channel id: $channel_id")
    return parts[end]
end

plan = IO.read_plan(plan_path)
trial_count = Int(Search.plan_n_trials(plan))
trial_count > 0 || error("plan has no trials")

total, top_k_ids = h5open(assess_path, "r") do file
    (Float64.(read(file["/aggregate/total"])), Int64.(read(file["/top_k/trial_idx"])))
end
length(total) == trial_count || error("assess /aggregate/total length != plan N_trials")
best_index = argmin(total)
isfinite(total[best_index]) || error("all trials have non-finite aggregate misfit")
k_pos = findfirst(==(Int64(best_index)), top_k_ids)
k_pos !== nothing || error("best trial #$best_index not found in /top_k/trial_idx")

best_dec = Search.decode_trial(plan, best_index)
location_index = Int(best_dec.location_idx)
frequency_index = Int(best_dec.freq_idx)
duration_index = Int(best_dec.duration_idx)

moment_tensor, result_misfit = h5open(result_path, "r") do file
    (Float64.(read(file["/solution/moment_tensor"])), Float64(read(file["/solution/misfit"])))
end
length(moment_tensor) == 6 || error("solution moment tensor must have six components")
isapprox(total[best_index], result_misfit; atol = 1e-10, rtol = 1e-10) ||
    error("best assess misfit does not match output.h5")

cfg = IO.read_config(database_path)
component_order = ["Z", "N", "E"]
station_ids = String[]
station_dt = Float64[]
station_begin_time = String[]
panel_data = Dict{Tuple{Int, String}, Matrix{Float64}}()

h5open(database_path, "r") do database
    append!(station_ids, String.(read(database["/station/id"])))
    append!(station_dt, Float64.(read(database["/station/dt"])))
    append!(station_begin_time, String.(read(database["/station/begin_time"])))
    isempty(station_ids) && error("database has no stations")
    frequencies = Float64.(read(database["/paraspace/frequency"]))
    durations = Float64.(read(database["/paraspace/duration"]))
    duration = durations[duration_index]
    h5open(assess_path, "r") do assess
        phase_modules = discover_phase_modules(cfg, database, assess)
        for phase in ("P", "S")
            if !haskey(phase_modules, phase)
                for station_index in eachindex(station_ids)
                    panel_data[(station_index, phase)] = empty_placeholder_panel()
                end
                continue
            end
            spec = phase_modules[phase]
            module_name = spec.name
            group_path = "/$(spec.key)"
            pick_times = String.(read(database["/station/$(phase)_time"]))
            channel_ids = String.(read(database["$group_path/channel_id"]))
            station_indices = Int.(read(database["$group_path/station_idx"]))
            channel_count = length(channel_ids)
            length(station_indices) == channel_count ||
                error("$(spec.key) channel and station indices differ in length")

            trim = Float64.(read(database["/config/$module_name/trim"]))
            band_low_indices = Int.(read(database["/config/$module_name/band_low"]))
            band_high_indices = Int.(read(database["/config/$module_name/band_high"]))
            local_frequency_index = length(band_low_indices) == 1 ? 1 : frequency_index
            filter_order_path = "/config/$module_name/filter_order"
            filter_order =
                haskey(database, filter_order_path) ? Int(read(database[filter_order_path])) : 4
            low_frequency = frequencies[band_low_indices[local_frequency_index]]
            high_frequency = frequencies[band_high_indices[local_frequency_index]]

            saved_observed = Float64.(read(database["$group_path/obs/$local_frequency_index/obs"]))
            size(saved_observed, 1) == channel_count ||
                error("unexpected $(spec.key) observation shape: $(size(saved_observed))")

            lag_path = "/top_k/intermediates/$(spec.key)/best_lag"
            cc_path = "/top_k/intermediates/$(spec.key)/cc_max"
            lags = Int.(best_topk_col(assess, lag_path, k_pos, channel_count))
            correlations = Float64.(best_topk_col(assess, cc_path, k_pos, channel_count))
            sample_count = size(saved_observed, 2)
            ref_dt = isempty(station_indices) ? station_dt[1] : station_dt[station_indices[1]]

            for station_index in eachindex(station_ids)
                station_matches = findall(==(station_index), station_indices)
                if isempty(station_matches)
                    if sample_count > 0
                        pre_ref = max(1, round(Int, abs(trim[1]) / high_frequency / ref_dt))
                        time = ((1:sample_count) .- (pre_ref + 1)) .* ref_dt
                        panel = fill(NaN, sample_count, 7)
                        panel[:, 1] = time
                        panel_data[(station_index, phase)] = panel
                    else
                        panel_data[(station_index, phase)] = empty_placeholder_panel()
                    end
                    continue
                end

                dt = station_dt[station_index]
                pre_samples = max(1, round(Int, abs(trim[1]) / high_frequency / dt))
                post_samples = max(1, round(Int, abs(trim[2]) / high_frequency / dt))
                pre_samples + post_samples + 1 == sample_count || error(
                    "$(spec.key) window length does not match station $(station_ids[station_index])",
                )
                time = ((1:sample_count) .- (pre_samples + 1)) .* dt
                panel = fill(NaN, sample_count, 7)
                panel[:, 1] = time

                for (component_index, component) in enumerate(component_order)
                    matches = findall(
                        channel ->
                            station_indices[channel] == station_index &&
                            component_name(channel_ids[channel]) == component,
                        eachindex(channel_ids),
                    )
                    isempty(matches) && continue
                    length(matches) == 1 || error(
                        "$(spec.key) has duplicate $component channels for $(station_ids[station_index])",
                    )
                    channel = only(matches)
                    channel_id = channel_ids[channel]
                    observed_full = Float64.(read(database["/channel/$channel_id"]))
                    greens_full = Float64.(read(database["/gf/$location_index/$channel_id"]))
                    size(greens_full, 2) == 6 || error(
                        "unexpected Green function shape for $channel_id: $(size(greens_full))",
                    )
                    observed_full = Signal.preprocess_waveform!(
                        observed_full,
                        dt,
                        low_frequency,
                        high_frequency;
                        order = filter_order,
                    )
                    # Match input.jl + forward online STF order: preprocess first, then STF convolve.
                    for column in axes(greens_full, 2)
                        greens_full[:, column] = Signal.preprocess_waveform!(
                            greens_full[:, column],
                            dt,
                            low_frequency,
                            high_frequency;
                            order = filter_order,
                        )
                        greens_full[:, column] =
                            Signal.convolve_gaussian_stf(greens_full[:, column], duration, dt)
                    end
                    synthetic_full = greens_full * moment_tensor
                    begin_time = IO.parse_time_iso(station_begin_time[station_index])
                    pick_time = IO.parse_time_iso(pick_times[station_index])
                    arrival_sample = if isnan(begin_time) || isnan(pick_time)
                        length(observed_full) ÷ 2
                    else
                        clamp(round(Int, (pick_time - begin_time) / dt) + 1, 1, length(observed_full))
                    end
                    obs, aligned = trim_aligned_waveforms(
                        observed_full,
                        synthetic_full,
                        arrival_sample,
                        pre_samples,
                        post_samples,
                        lags[channel],
                    )
                    isapprox(obs, vec(saved_observed[channel, :]); atol = 1e-12, rtol = 1e-12) ||
                        error("$(spec.key) $channel_id observation preprocessing mismatch")
                    window = (arrival_sample - pre_samples):(arrival_sample + post_samples)
                    inversion_aligned = shift_synthetic(synthetic_full[window], lags[channel])
                    recovered_cc = correlation(obs, inversion_aligned)
                    # Allow FP32 cc_max/forward rounding (<=1e-5) while still catching 1-sample shifts.
                    isapprox(recovered_cc, correlations[channel]; atol = 1e-4, rtol = 1e-4) ||
                        error(
                            "$(spec.key) $channel_id alignment mismatch: " *
                            "stored=$(correlations[channel]), recovered=$recovered_cc",
                        )

                    observed_column = 2 * component_index
                    synthetic_column = observed_column + 1
                    panel[:, observed_column] = normalized_trace(obs)
                    panel[:, synthetic_column] = normalized_trace(aligned)
                end
                panel_data[(station_index, phase)] = panel
            end
        end
    end
end

open(joinpath(output_dir, "stations.txt"), "w") do io
    for station_id in station_ids
        println(io, station_id)
    end
end

for station_index in eachindex(station_ids), phase in ("P", "S")
    path = joinpath(output_dir, @sprintf("%03d_%s.dat", station_index, phase))
    panel = panel_data[(station_index, phase)]
    open(path, "w") do io
        println(io, "# time obs_Z syn_Z obs_N syn_N obs_E syn_E")
        for row in axes(panel, 1)
            println(io, join(panel[row, :], '\t'))
        end
    end
end

@info "waveform comparison extracted" best_trial = best_index stations = length(station_ids)
