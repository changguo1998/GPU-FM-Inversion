#!/usr/bin/env julia
#
# assess.jl - Extract/combine intermediates and write misfits.
#
# Usage: julia scripts/assess.jl <database.h5> <status_N.h5>
#
# Level 1 (base): EXTRACTORS[(operator, output)] transforms raw intermediates
#                 into misfit matrices.
# Level 2 (composed): COMPOSERS[operator] aggregates base misfit matrices
#                      (topologically ordered by bases).

using HDF5

using IO, Config, Aggregate, Misfit

db_path = ARGS[1]
status_path = ARGS[2]

# === 1. Read /config metadata ===
cfg = IO.read_config(db_path)
modules = cfg["misfit_modules"]

# === 2. Read alignment context ===
stations = IO.read_stations(db_path)
N_stations = length(stations)
trials = IO.read_trials(status_path)
N_trials = length(trials.strike_idx)
N_trials > 0 || error("assess: status has no trials")
unique_freqs = sort!(unique(Int.(trials.freq_idx)))
all(>=(1), unique_freqs) || error("assess: trial freq_idx must be >= 1")

# station_idx per module (from database.h5 /{Module}/station_idx, 1-based Int32)
module_station_idx = Dict{String, Vector{Int32}}()
for m_name in modules
    grp = "/" * m_name * "/station_idx"
    h5open(
        f -> haskey(f, grp) ? (module_station_idx[m_name] = Int32.(read(f[grp]))) : nothing,
        db_path,
        "r",
    )
end

# Cache intermediates by canonical key and transpose C-order (N_trials, N_entries)
# unconditionally to [N_entries × N_trials].
intermediate_store = Dict{String, Dict{String, Any}}()
function read_intermediate(status_path, key, expected_entries = nothing)
    cached = get(intermediate_store, key, nothing)
    if cached === nothing
        grp = "/intermediates/$key"
        cached = h5open(status_path, "r") do f
            !haskey(f, grp) && return Dict{String, Any}()
            d = Dict{String, Any}()
            for k in keys(f[grp])
                a = read(f[grp][k])
                if a isa AbstractMatrix
                    size(a, 1) == N_trials ||
                        error("assess: $grp/$k row count $(size(a, 1)) != N_trials ($N_trials)")
                    d[k] = permutedims(a)
                else
                    d[k] = a
                end
            end
            return d
        end
        intermediate_store[key] = cached
    end
    if expected_entries !== nothing
        for (k, v) in cached
            v isa AbstractMatrix || continue
            size(v, 1) == expected_entries || error(
                "assess: /intermediates/$key/$k entry count $(size(v, 1)) != expected ($expected_entries)",
            )
        end
    end
    return cached
end

function read_database_dataset(path)
    return h5open(f -> read(f[path]), db_path, "r")
end

obs_store = Dict{Tuple{String, Int}, Matrix{Float64}}()
function read_obs(base::String, fidx::Int, expected_entries::Int)::Matrix{Float64}
    mat = get!(obs_store, (base, fidx)) do
        Float64.(read_database_dataset("/$base/obs/$fidx/obs"))
    end
    size(mat, 1) == expected_entries || error(
        "assess: /$base/obs/$fidx/obs entry count $(size(mat, 1)) != expected ($expected_entries)",
    )
    return mat
end

function entry_dt_vector(base::String, rows::AbstractVector{<:Integer})::Vector{Float64}
    haskey(module_station_idx, base) || error("assess: missing station_idx for module $base")
    sidxs = module_station_idx[base]
    dts = Vector{Float64}(undef, length(rows))
    for (i, r) in enumerate(rows)
        sidx = Int(sidxs[r])
        1 <= sidx <= N_stations ||
            error("assess: module $base row $r station_idx $sidx out of range 1:$N_stations")
        dts[i] = stations[sidx].dt
    end
    return dts
end

function intermediate_key(mcfg)
    key = string(mcfg["operator"], mcfg["phase"])
    mcfg["channel"] != "" && (key *= "_" * mcfg["channel"])
    return key
end

function evaluate_dsl_objective(name)
    mcfg = cfg[name]
    expr = Misfit.decode_expression(cfg["objectives"][name])
    bases = Int8(mcfg["is_composed"]) == 1 ? String.(mcfg["bases"]) : [name]
    isempty(bases) && error("assess: objective $name has no waveform bases")

    base_ids = Dict(base => String.(read_database_dataset("/$base/channel_id")) for base in bases)
    target_ids = copy(base_ids[first(bases)])
    for base in Iterators.drop(bases, 1)
        available = Set(base_ids[base])
        filter!(id -> id in available, target_ids)
    end
    isempty(target_ids) && error("assess: objective $name bases have no common channel_id")
    base_rows = Dict(
        base => begin
            row_of = Dict(id => row for (row, id) in enumerate(base_ids[base]))
            [row_of[id] for id in target_ids]
        end for base in bases
    )
    intermediate_cache = Dict(
        base =>
            read_intermediate(status_path, intermediate_key(cfg[base]), length(base_ids[base]))
        for base in bases
    )

    function waveform_base(node)
        target_channel = something(node.channel, "")
        candidates = filter(bases) do base
            bcfg = cfg[base]
            bcfg["phase"] == string(node.phase) && bcfg["channel"] == target_channel
        end
        length(candidates) == 1 ||
            error("assess: objective $name cannot uniquely resolve $(node.phase) waveform base")
        return only(candidates)
    end

    function observed_values_for_trials(per_freq::Dict{Int, Vector{Float64}})
        if length(unique_freqs) == 1
            return reshape(per_freq[only(unique_freqs)], :, 1)
        end
        n_rows = length(first(values(per_freq)))
        out = Matrix{Float64}(undef, n_rows, N_trials)
        for t in 1:N_trials
            out[:, t] = per_freq[Int(trials.freq_idx[t])]
        end
        return out
    end

    function resolve_primitive(call)
        op = call.op
        node = op isa Union{Misfit.MaxCCOp, Misfit.LagCCOp} ? call.args[1] : only(call.args)
        base = waveform_base(node)
        rows = base_rows[base]
        inter = intermediate_cache[base]
        if op isa Misfit.MaxCCOp
            return Float64.(inter["cc_max"][rows, :])
        elseif op isa Misfit.LagCCOp
            return Float64.(inter["best_lag"][rows, :]) .* entry_dt_vector(base, rows)
        end

        if node.role == :observed
            per_freq = Dict{Int, Vector{Float64}}()
            for fidx in unique_freqs
                obs = view(read_obs(base, fidx, length(base_ids[base])), rows, :)
                if op isa Misfit.EnergyOp
                    per_freq[fidx] = Float64.(vec(sum(abs2, obs; dims = 2)))
                elseif op isa Misfit.RMSOp
                    per_freq[fidx] = Float64.(sqrt.(vec(sum(abs2, obs; dims = 2)) ./ size(obs, 2)))
                elseif op isa Misfit.AmpScaleOp
                    per_freq[fidx] =
                        Float64[Misfit.ampScale(view(obs, row, :)) for row in axes(obs, 1)]
                elseif op isa Misfit.SignScaleOp
                    per_freq[fidx] =
                        Float64[Misfit.signScale(view(obs, row, :)) for row in axes(obs, 1)]
                else
                    error("assess: objective $name has unsupported primitive $(typeof(op))")
                end
            end
            return observed_values_for_trials(per_freq)
        else
            if op isa Misfit.EnergyOp
                return Float64.(inter["syn_energy"][rows, :])
            elseif op isa Misfit.RMSOp
                if length(unique_freqs) == 1
                    n_samples = size(read_obs(base, only(unique_freqs), length(base_ids[base])), 2)
                    return sqrt.(Float64.(inter["syn_energy"][rows, :]) ./ n_samples)
                end
                n_samples_by_f = Dict(
                    fidx => size(read_obs(base, fidx, length(base_ids[base])), 2) for
                    fidx in unique_freqs
                )
                n_samples_row =
                    reshape(Float64[n_samples_by_f[Int(f)] for f in trials.freq_idx], 1, N_trials)
                return sqrt.(Float64.(inter["syn_energy"][rows, :]) ./ n_samples_row)
            elseif op isa Misfit.AmpScaleOp
                return Float64.(inter["amp_scale"][rows, :])
            elseif op isa Misfit.SignScaleOp
                return Float64.(inter["sign_scale"][rows, :])
            end
        end
        error("assess: objective $name has unsupported primitive $(typeof(op))")
    end

    value = Misfit.evaluate_pipeline(expr, resolve_primitive)
    result = if value isa Number
        fill(Float64(value), 1, N_trials)
    elseif value isa AbstractVector && length(value) == N_trials
        reshape(Float64.(value), 1, N_trials)
    elseif value isa AbstractMatrix && size(value, 2) == N_trials
        Float64.(value)
    elseif value isa AbstractMatrix && size(value, 2) == 1
        repeat(Float64.(value), 1, N_trials)
    else
        error("assess: objective $name produced invalid shape $(size(value))")
    end
    n_nonfinite = count(!isfinite, result)
    if n_nonfinite > 0
        n_nonfinite == length(result) &&
            error("assess: objective $name produced only non-finite values")
        @warn "assess: objective $name produced $n_nonfinite non-finite values (skipped in hierarchical sum)"
    end
    station_idx = Int32.(module_station_idx[first(bases)][base_rows[first(bases)]])
    return (values = result, channel_id = target_ids, station_idx = station_idx)
end

# === 3. Level 1: extract (non-DSL) ===
misfits = Dict{String, Matrix{Float64}}()
misfit_channel_id = Dict{String, Vector{String}}()
misfit_station_idx = Dict{String, Vector{Int32}}()
level2 = String[]
dsl_names = haskey(cfg, "objectives") ? Set(String.(keys(cfg["objectives"]))) : Set{String}()
for m_name in modules
    m_name in dsl_names && continue
    mcfg = cfg[m_name]
    is_composed = Int8(mcfg["is_composed"]) == 1
    if is_composed
        push!(level2, m_name)
        continue
    end
    op = Symbol(mcfg["operator"])
    out = Symbol(mcfg["output"])
    key = intermediate_key(mcfg)
    expected_entries =
        haskey(module_station_idx, m_name) ? length(module_station_idx[m_name]) : nothing
    inter = read_intermediate(status_path, key, expected_entries)
    isempty(inter) && continue
    ctx = if op == :Xcorr && out == :best_lag
        (dt = entry_dt_vector(m_name, eachindex(module_station_idx[m_name])),)
    else
        (;)
    end
    misfits[m_name] = EXTRACTORS[(op, out)](inter, ctx)
    if haskey(module_station_idx, m_name)
        misfit_channel_id[m_name] = String.(read_database_dataset("/$m_name/channel_id"))
        misfit_station_idx[m_name] = module_station_idx[m_name]
    end
end

# === 4. DSL objectives: evaluate stored expression trees from primitive intermediates ===
for m_name in modules
    m_name in dsl_names || continue
    evaluated = evaluate_dsl_objective(m_name)
    misfits[m_name] = evaluated.values
    misfit_channel_id[m_name] = evaluated.channel_id
    misfit_station_idx[m_name] = evaluated.station_idx
end

# === 5. Level 2: compose (topological: bases must be computed first) ===
remaining = copy(level2)
while !isempty(remaining)
    progressed = false
    for m_name in collect(remaining)
        mcfg = cfg[m_name]
        bs = String.(mcfg["bases"])
        if all(b in keys(misfits) for b in bs)
            op = Symbol(mcfg["operator"])
            out = Symbol(mcfg["output"])
            haskey(COMPOSERS, op) || error("assess: unsupported composer operator $op for $m_name")
            base_misfits = [misfits[b] for b in bs]
            base_station_idx =
                [get(misfit_station_idx, b, get(module_station_idx, b, Int32[])) for b in bs]
            ctx = (N_stations = N_stations,)
            res = COMPOSERS[op](base_misfits, base_station_idx, ctx)
            misfits[m_name] = res[out]
            filter!(!=(m_name), remaining)
            progressed = true
        end
    end
    progressed || error("assess: circular or unresolved bases in $remaining")
end

misfit_levels = Dict(
    m_name =>
        haskey(misfit_channel_id, m_name) ?
        (Int8(cfg[m_name]["is_composed"]) == 1 ? :channel : :phase) : :station for
    m_name in keys(misfits)
)

# === 6. Write channel/native-entry misfits and their indices ===
h5open(status_path, "r+") do f
    !haskey(f, "misfits") && create_group(f, "misfits")
    for (m_name, m) in misfits
        haskey(f["misfits"], m_name) && delete_object(f["misfits"], m_name)
        f["misfits"][m_name] = m
    end
    haskey(f, "misfit_index") && delete_object(f["misfit_index"])
    index_group = create_group(f, "misfit_index")
    for m_name in sort(collect(keys(misfit_channel_id)))
        module_group = create_group(index_group, m_name)
        write(module_group, "channel_id", misfit_channel_id[m_name])
        write(module_group, "station_idx", misfit_station_idx[m_name])
        write(module_group, "level", string(misfit_levels[m_name]))
    end
end

# === 7. Hierarchical sum: channel → station → trial ===
absolute_modules = Set{String}()
for m_name in keys(misfits)
    mcfg = cfg[m_name]
    if Int8(mcfg["is_composed"]) == 0 &&
       get(mcfg, "operator", "") == "Xcorr" &&
       get(mcfg, "output", "") == "best_lag"
        push!(absolute_modules, m_name)
    end
end
hierarchy = Aggregate.hierarchical_sum(
    misfits,
    misfit_channel_id,
    misfit_station_idx,
    misfit_levels,
    N_stations;
    absolute_modules = absolute_modules,
)
h5open(status_path, "r+") do f
    haskey(f, "aggregate") && delete_object(f["aggregate"])
    aggregate_group = create_group(f, "aggregate")

    channel_group = create_group(aggregate_group, "channel")
    write(channel_group, "channel_id", hierarchy.channel_id)
    write(channel_group, "station_idx", hierarchy.channel_station_idx)
    write(channel_group, "phase_sum", hierarchy.channel_phase_sum)
    write(channel_group, "direct_sum", hierarchy.channel_direct_sum)
    write(channel_group, "total", hierarchy.channel_total)

    station_group = create_group(aggregate_group, "station")
    write(station_group, "channel_sum", hierarchy.station_channel_sum)
    write(station_group, "direct_sum", hierarchy.station_direct_sum)
    write(station_group, "total", hierarchy.station_total)

    write(aggregate_group, "total", hierarchy.total)
end

@info "assess: wrote $(length(misfits)) misfit matrices to $status_path"
for (m_name, m) in sort(collect(misfits), by = first)
    level = haskey(misfit_channel_id, m_name) ? "channel" : "station"
    @info "  $m_name : level=$level, shape=$(size(m))"
end

# Convergence decision: write $DATA_DIR/.decision.txt for driver.sh.
# An empty file means convergence; multi-iteration refinement is not active yet.
if haskey(ENV, "DATA_DIR")
    decision_path = joinpath(ENV["DATA_DIR"], ".decision.txt")
    write(decision_path, "")
    @info "assess: converged — wrote empty decision for driver"
end
