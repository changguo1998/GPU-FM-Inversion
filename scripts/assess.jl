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
using StageLog

using IO, Config, Aggregate, Misfit

const _TILE_TRIALS = 64

function parse_chunk_trials()::Int
    raw = strip(get(ENV, "FM_ASSESS_CHUNK_TRIALS", ""))
    isempty(raw) && return 16_384
    chunk = try
        parse(Int, raw)
    catch
        error("FM_ASSESS_CHUNK_TRIALS must be a positive integer, got '$raw'")
    end
    chunk > 0 || error("FM_ASSESS_CHUNK_TRIALS must be a positive integer, got '$raw'")
    return chunk
end

function gather_chunk(
    raw::AbstractMatrix,
    rows::Vector{Int},
    t_range::UnitRange{Int},
)::Matrix{Float64}
    n_rows = length(rows)
    n_cols = length(t_range)
    t0 = first(t_range) - 1
    dst = Matrix{Float64}(undef, n_rows, n_cols)
    @inbounds for j0 in 1:_TILE_TRIALS:n_cols
        j1 = min(j0 + _TILE_TRIALS - 1, n_cols)
        for i in 1:n_rows
            r = rows[i]
            for j in j0:j1
                dst[i, j] = Float64(raw[t0 + j, r])
            end
        end
    end
    return dst
end

function gather_chunk_scaled(
    raw::AbstractMatrix,
    rows::Vector{Int},
    t_range::UnitRange{Int},
    scales::Vector{Float64},
)::Matrix{Float64}
    n_rows = length(rows)
    n_cols = length(t_range)
    t0 = first(t_range) - 1
    dst = Matrix{Float64}(undef, n_rows, n_cols)
    @inbounds for j0 in 1:_TILE_TRIALS:n_cols
        j1 = min(j0 + _TILE_TRIALS - 1, n_cols)
        for i in 1:n_rows
            r = rows[i]
            s = scales[i]
            for j in j0:j1
                dst[i, j] = Float64(raw[t0 + j, r]) * s
            end
        end
    end
    return dst
end

function gather_chunk_rms(
    raw::AbstractMatrix,
    rows::Vector{Int},
    t_range::UnitRange{Int},
    n_samples::Float64,
)::Matrix{Float64}
    n_rows = length(rows)
    n_cols = length(t_range)
    t0 = first(t_range) - 1
    dst = Matrix{Float64}(undef, n_rows, n_cols)
    @inbounds for j0 in 1:_TILE_TRIALS:n_cols
        j1 = min(j0 + _TILE_TRIALS - 1, n_cols)
        for i in 1:n_rows
            r = rows[i]
            for j in j0:j1
                dst[i, j] = sqrt(Float64(raw[t0 + j, r]) / n_samples)
            end
        end
    end
    return dst
end

function gather_chunk_rms_multiband(
    raw::AbstractMatrix,
    rows::Vector{Int},
    t_range::UnitRange{Int},
    freq_idx::Vector{Int32},
    n_samples_by_f::Vector{Float64},
)::Matrix{Float64}
    n_rows = length(rows)
    n_cols = length(t_range)
    t0 = first(t_range) - 1
    dst = Matrix{Float64}(undef, n_rows, n_cols)
    @inbounds for j0 in 1:_TILE_TRIALS:n_cols
        j1 = min(j0 + _TILE_TRIALS - 1, n_cols)
        for i in 1:n_rows
            r = rows[i]
            for j in j0:j1
                t = t0 + j
                dst[i, j] = sqrt(Float64(raw[t, r]) / n_samples_by_f[Int(freq_idx[t])])
            end
        end
    end
    return dst
end

function transpose_raw_matrix(raw::AbstractMatrix)
    n_trials, n_entries = size(raw)
    dst = Matrix{eltype(raw)}(undef, n_entries, n_trials)
    n_tiles = cld(n_trials, _TILE_TRIALS)
    Base.Threads.@threads :static for tile in 1:n_tiles
        j0 = (tile - 1) * _TILE_TRIALS + 1
        j1 = min(j0 + _TILE_TRIALS - 1, n_trials)
        @inbounds for i in 1:n_entries
            for j in j0:j1
                dst[i, j] = raw[j, i]
            end
        end
    end
    return dst
end

function chunk_output_rows(value, chunk_len::Int, name::String)::Int
    if value isa Number
        return 1
    elseif value isa AbstractVector && length(value) == chunk_len
        return 1
    elseif value isa AbstractMatrix && (size(value, 2) == chunk_len || size(value, 2) == 1)
        return size(value, 1)
    end
    error("assess: objective $name produced invalid shape $(size(value))")
end

function write_chunk_result!(
    result::Matrix{Float64},
    t_range::UnitRange{Int},
    value,
    name::String,
)::Int
    chunk_len = length(t_range)
    t0 = first(t_range) - 1
    n_rows = size(result, 1)
    nonfinite = 0
    if value isa Number
        v = Float64(value)
        n_rows == 1 || error("assess: objective $name chunk shape mismatch")
        if !isfinite(v)
            nonfinite = chunk_len
        end
        @inbounds for j in 1:chunk_len
            result[1, t0 + j] = v
        end
    elseif value isa AbstractVector && length(value) == chunk_len
        n_rows == 1 || error("assess: objective $name chunk shape mismatch")
        @inbounds for j in 1:chunk_len
            v = Float64(value[j])
            nonfinite += !isfinite(v)
            result[1, t0 + j] = v
        end
    elseif value isa AbstractMatrix && size(value, 2) == chunk_len
        size(value, 1) == n_rows || error("assess: objective $name chunk shape mismatch")
        @inbounds for j in 1:chunk_len, i in 1:n_rows
            v = Float64(value[i, j])
            nonfinite += !isfinite(v)
            result[i, t0 + j] = v
        end
    elseif value isa AbstractMatrix && size(value, 2) == 1
        size(value, 1) == n_rows || error("assess: objective $name chunk shape mismatch")
        @inbounds for i in 1:n_rows
            v = Float64(value[i, 1])
            if !isfinite(v)
                nonfinite += chunk_len
            end
            for j in 1:chunk_len
                result[i, t0 + j] = v
            end
        end
    else
        error("assess: objective $name produced invalid shape $(size(value))")
    end
    return nonfinite
end

function intermediate_key(mcfg)::String
    explicit = String(get(mcfg, "intermediate_key", ""))
    !isempty(explicit) && return explicit
    key = string(mcfg["operator"], mcfg["phase"])
    ch = String(get(mcfg, "channel", ""))
    !isempty(ch) && (key *= "_" * ch)
    return key
end

function parse_assess_args(args::Vector{String})
    cli_modules = nothing
    positional = String[]
    i = 1
    while i <= length(args)
        flag = args[i]
        if flag == "--modules"
            i < length(args) || error("assess: missing value for --modules")
            cli_modules = args[i + 1]
            i += 2
        elseif startswith(flag, "--")
            error("assess: unknown option '$flag'")
        else
            push!(positional, flag)
            i += 1
        end
    end
    length(positional) == 2 ||
        error("Usage: julia scripts/assess.jl [--modules M1,M2,...] <database.h5> <status_N.h5>")
    return (modules = cli_modules, db_path = positional[1], status_path = positional[2])
end

function parse_module_list(raw::AbstractString, available::Vector{String})::Vector{String}
    selected = String[strip(s) for s in split(raw, ',') if !isempty(strip(s))]
    isempty(selected) && error("assess: module selection list must not be empty")
    avail_set = Set(available)
    dedup = String[]
    seen = Set{String}()
    for m in selected
        m in avail_set ||
            error("assess: requested module '$m' not found in /config/misfit_modules ($available)")
        if !(m in seen)
            push!(dedup, m)
            push!(seen, m)
        end
    end
    return dedup
end

function primitive_intermediate_field(op)::String
    op isa Misfit.MaxCCOp && return "cc_max"
    op isa Misfit.LagCCOp && return "best_lag"
    op isa Misfit.EnergyOp && return "syn_energy"
    op isa Misfit.RMSOp && return "syn_energy"
    op isa Misfit.AmpScaleOp && return "amp_scale"
    op isa Misfit.SignScaleOp && return "sign_scale"
    error("assess: unsupported primitive $(typeof(op))")
end

t_start = time_ns()
cli = parse_assess_args(ARGS)
db_path = cli.db_path
status_path = cli.status_path

if haskey(ENV, "DATA_DIR")
    StageLog.setup_logger!("assess", joinpath(ENV["DATA_DIR"], "assess.log"))
end

chunk_trials = parse_chunk_trials()

# === 1. Read /config metadata ===
cfg = IO.read_config(db_path)
all_modules = String.(cfg["misfit_modules"])
env_modules = strip(get(ENV, "FM_ASSESS_MODULES", ""))
modules = if cli.modules !== nothing
    parse_module_list(cli.modules, all_modules)
elseif !isempty(env_modules)
    parse_module_list(env_modules, all_modules)
else
    all_modules
end

# === 2. Read alignment context ===
stations = IO.read_stations(db_path)
N_stations = length(stations)
trials = IO.read_trials(status_path)
trial_freq_idx = Int32.(trials.freq_idx)
N_trials = length(trials.strike_idx)
N_trials > 0 || error("assess: status has no trials")
unique_freqs = sort!(unique(Int.(trial_freq_idx)))
all(>=(1), unique_freqs) || error("assess: trial freq_idx must be >= 1")
max_freq_idx = maximum(unique_freqs)
chunk_ranges = [t:min(t + chunk_trials - 1, N_trials) for t in 1:chunk_trials:N_trials]

module_station_idx = Dict{String, Vector{Int32}}()
intermediate_store = Dict{Tuple{String, String}, AbstractMatrix}()
obs_store = Dict{Tuple{String, Int}, Matrix{Float64}}()
misfits = Dict{String, Matrix{Float64}}()
misfit_channel_id = Dict{String, Vector{String}}()
misfit_station_idx = Dict{String, Vector{Int32}}()
level2 = String[]
dsl_names = haskey(cfg, "objectives") ? Set(String.(keys(cfg["objectives"]))) : Set{String}()

function read_intermediate_field(
    h5::HDF5.File,
    key::String,
    field::String,
    expected_entries = nothing,
)::AbstractMatrix
    cached = get(intermediate_store, (key, field), nothing)
    if cached === nothing
        path = "/intermediates/$key/$field"
        haskey(h5, path) || error("assess: missing intermediate dataset $path")
        a = read(h5[path])
        a isa AbstractMatrix || error("assess: $path is not a 2D matrix")
        size(a, 1) == N_trials ||
            error("assess: $path row count $(size(a, 1)) != N_trials ($N_trials)")
        cached = a
        intermediate_store[(key, field)] = cached
    end
    if expected_entries !== nothing
        size(cached, 2) == expected_entries || error(
            "assess: /intermediates/$key/$field entry count $(size(cached, 2)) != expected ($expected_entries)",
        )
    end
    return cached
end

function read_obs(h5::HDF5.File, base::String, fidx::Int, expected_entries::Int)::Matrix{Float64}
    mat = get!(obs_store, (base, fidx)) do
        Float64.(read(h5["/$base/obs/$fidx/obs"]))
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

function evaluate_dsl_objective(
    name::String,
    db_h5::HDF5.File,
    status_r::HDF5.File,
    paraspace_freq::Vector{Float64},
)
    mcfg = cfg[name]
    expr = Misfit.decode_expression(cfg["objectives"][name])
    bases = Int8(mcfg["is_composed"]) == 1 ? String.(mcfg["bases"]) : [name]
    isempty(bases) && error("assess: objective $name has no waveform bases")

    base_ids = Dict(base => String.(read(db_h5["/$base/channel_id"])) for base in bases)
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
    base_keys = Dict(base => intermediate_key(cfg[base]) for base in bases)
    base_band_counts = Dict(base => length(cfg[base]["band_low"]) for base in bases)
    function local_band_idx(base::String, fidx::Int)::Int
        n = base_band_counts[base]
        n == 1 && return 1
        1 <= fidx <= n || error("assess: trial freq_idx $fidx out of range 1:$n for module $base")
        return fidx
    end

    function module_bands(bcfg)::Vector{NTuple{2, Float64}}
        bl = Int.(bcfg["band_low"])
        bh = Int.(bcfg["band_high"])
        return NTuple{2, Float64}[
            (paraspace_freq[bl[i]], paraspace_freq[bh[i]]) for i in eachindex(bl)
        ]
    end

    function waveform_base(node, call_op = nothing, call_kwargs = nothing)::String
        target_channel = something(node.channel, "")
        target_bands = Misfit.waveform_bands(node)
        target_trim = [Float64(node.window[1]), Float64(node.window[2])]
        candidates = filter(bases) do base
            bcfg = cfg[base]
            String(bcfg["phase"]) == string(node.phase) &&
                String(bcfg["channel"]) == target_channel &&
                module_bands(bcfg) == target_bands &&
                Float64.(bcfg["trim"]) == target_trim &&
                Int(get(bcfg, "filter_order", 4)) == node.filter_order
        end
        if call_op isa Union{Misfit.MaxCCOp, Misfit.LagCCOp} &&
           call_kwargs !== nothing &&
           hasproperty(call_kwargs, :maxlag)
            req_ml = Float64(call_kwargs.maxlag)
            cc_matches = filter(candidates) do base
                Float64(cfg[base]["max_lag_periods"]) == req_ml
            end
            !isempty(cc_matches) && (candidates = cc_matches)
        end
        if length(candidates) > 1
            # Multiple bases may share identical waveform config (e.g. XcorrP + LagP);
            # pick the first matching base since they share the same intermediate group.
            first_key = base_keys[first(candidates)]
            all(b -> base_keys[b] == first_key, candidates) && return first(candidates)
        end
        length(candidates) == 1 || error(
            "assess: objective $name cannot uniquely resolve $(node.phase) waveform base (matched $candidates)",
        )
        return only(candidates)
    end

    raw_cache = Dict{Tuple{String, String}, AbstractMatrix}()
    dt_cache = Dict{String, Vector{Float64}}()
    obs_prim_cache = Dict{Tuple{String, DataType}, Dict{Int, Vector{Float64}}}()
    n_samples_cache = Dict{String, Vector{Float64}}()

    # Main-thread pre-pass: load only required HDF5 datasets and precompute observed primitives.
    function preload_primitives!(node)
        node isa Misfit.CallNode || return nothing
        op = node.op
        if op isa Union{Misfit.MaxCCOp, Misfit.LagCCOp}
            wf = node.args[1]
            base = waveform_base(wf, op, node.kwargs)
            field = primitive_intermediate_field(op)
            raw_cache[(base, field)] =
                read_intermediate_field(status_r, base_keys[base], field, length(base_ids[base]))
            if op isa Misfit.LagCCOp && !haskey(dt_cache, base)
                dt_cache[base] = entry_dt_vector(base, base_rows[base])
            end
            return nothing
        elseif op isa Union{Misfit.AmpScaleOp, Misfit.SignScaleOp} || (
            op isa Union{Misfit.EnergyOp, Misfit.RMSOp} && only(node.args) isa Misfit.WaveformNode
        )
            wf = only(node.args)
            base = waveform_base(wf, op, node.kwargs)
            rows = base_rows[base]
            if wf.role == :observed
                cache_key = (base, typeof(op))
                if !haskey(obs_prim_cache, cache_key)
                    per_freq = Dict{Int, Vector{Float64}}()
                    for fidx in unique_freqs
                        lf = local_band_idx(base, fidx)
                        haskey(per_freq, lf) && continue
                        obs = view(read_obs(db_h5, base, lf, length(base_ids[base])), rows, :)
                        if op isa Misfit.EnergyOp
                            per_freq[lf] = Float64.(vec(sum(abs2, obs; dims = 2)))
                        elseif op isa Misfit.RMSOp
                            per_freq[lf] =
                                Float64.(sqrt.(vec(sum(abs2, obs; dims = 2)) ./ size(obs, 2)))
                        elseif op isa Misfit.AmpScaleOp
                            per_freq[lf] =
                                Float64[Misfit.ampScale(view(obs, row, :)) for row in axes(obs, 1)]
                        elseif op isa Misfit.SignScaleOp
                            per_freq[lf] =
                                Float64[Misfit.signScale(view(obs, row, :)) for row in axes(obs, 1)]
                        else
                            error("assess: objective $name has unsupported primitive $(typeof(op))")
                        end
                    end
                    obs_prim_cache[cache_key] = per_freq
                end
            else
                field = primitive_intermediate_field(op)
                raw_cache[(base, field)] = read_intermediate_field(
                    status_r,
                    base_keys[base],
                    field,
                    length(base_ids[base]),
                )
                if op isa Misfit.RMSOp && !haskey(n_samples_cache, base)
                    ns = Vector{Float64}(undef, max_freq_idx)
                    for fidx in unique_freqs
                        lf = local_band_idx(base, fidx)
                        ns[fidx] =
                            Float64(size(read_obs(db_h5, base, lf, length(base_ids[base])), 2))
                    end
                    n_samples_cache[base] = ns
                end
            end
            return nothing
        end
        for arg in node.args
            preload_primitives!(arg)
        end
        return nothing
    end

    preload_primitives!(expr)
    single_band = length(unique_freqs) == 1
    single_fidx = single_band ? only(unique_freqs) : 0

    function resolve_chunk(call, t_range::UnitRange{Int})
        op = call.op
        node = op isa Union{Misfit.MaxCCOp, Misfit.LagCCOp} ? call.args[1] : only(call.args)
        base = waveform_base(node, op, call.kwargs)
        rows = base_rows[base]
        if op isa Misfit.MaxCCOp
            return gather_chunk(raw_cache[(base, "cc_max")], rows, t_range)
        elseif op isa Misfit.LagCCOp
            return gather_chunk_scaled(raw_cache[(base, "best_lag")], rows, t_range, dt_cache[base])
        end
        base_is_single = base_band_counts[base] == 1 || single_band
        if node.role == :observed
            per_freq = obs_prim_cache[(base, typeof(op))]
            if base_is_single
                lf = base_band_counts[base] == 1 ? 1 : single_fidx
                return reshape(per_freq[lf], :, 1)
            end
            n_rows = length(rows)
            n_cols = length(t_range)
            t0 = first(t_range) - 1
            out = Matrix{Float64}(undef, n_rows, n_cols)
            @inbounds for j in 1:n_cols
                col = per_freq[local_band_idx(base, Int(trial_freq_idx[t0 + j]))]
                for i in 1:n_rows
                    out[i, j] = col[i]
                end
            end
            return out
        else
            if op isa Misfit.EnergyOp
                return gather_chunk(raw_cache[(base, "syn_energy")], rows, t_range)
            elseif op isa Misfit.RMSOp
                ns = n_samples_cache[base]
                if base_is_single
                    f_ref = base_band_counts[base] == 1 ? first(unique_freqs) : single_fidx
                    return gather_chunk_rms(
                        raw_cache[(base, "syn_energy")],
                        rows,
                        t_range,
                        ns[f_ref],
                    )
                end
                return gather_chunk_rms_multiband(
                    raw_cache[(base, "syn_energy")],
                    rows,
                    t_range,
                    trial_freq_idx,
                    ns,
                )
            elseif op isa Misfit.AmpScaleOp
                return gather_chunk(raw_cache[(base, "amp_scale")], rows, t_range)
            elseif op isa Misfit.SignScaleOp
                return gather_chunk(raw_cache[(base, "sign_scale")], rows, t_range)
            end
        end
        error("assess: objective $name has unsupported primitive $(typeof(op))")
    end

    # Evaluate chunk 1 on main thread to size output, then parallelize remaining chunks.
    r1 = chunk_ranges[1]
    v1 = Misfit.evaluate_pipeline(expr, call -> resolve_chunk(call, r1))
    n_out_rows = chunk_output_rows(v1, length(r1), name)
    result = Matrix{Float64}(undef, n_out_rows, N_trials)
    chunk_nonfinite = zeros(Int, length(chunk_ranges))
    chunk_nonfinite[1] = write_chunk_result!(result, r1, v1, name)
    if length(chunk_ranges) > 1
        Base.Threads.@threads :static for ci in 2:length(chunk_ranges)
            rc = chunk_ranges[ci]
            vc = Misfit.evaluate_pipeline(expr, call -> resolve_chunk(call, rc))
            chunk_nonfinite[ci] = write_chunk_result!(result, rc, vc, name)
        end
    end

    n_nonfinite = sum(chunk_nonfinite)
    if n_nonfinite > 0
        n_nonfinite == length(result) &&
            error("assess: objective $name produced only non-finite values")
        @warn "assess: objective $name produced $n_nonfinite non-finite values (skipped in hierarchical sum)"
    end
    station_idx = Int32.(module_station_idx[first(bases)][base_rows[first(bases)]])
    return (values = result, channel_id = target_ids, station_idx = station_idx)
end

t_eval_start = time_ns()
db_h5 = h5open(db_path, "r")
status_r = h5open(status_path, "r")
try
    paraspace_freq = Float64.(read(db_h5["/paraspace/frequency"]))
    for m_name in all_modules
        grp = "/" * m_name * "/station_idx"
        haskey(db_h5, grp) && (module_station_idx[m_name] = Int32.(read(db_h5[grp])))
    end

    # === 3. Level 1: extract (non-DSL) ===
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
        grp = "/intermediates/$key"
        haskey(status_r, grp) || continue
        expected_entries =
            haskey(module_station_idx, m_name) ? length(module_station_idx[m_name]) : nothing
        inter = Dict{String, Any}()
        for field in keys(status_r[grp])
            obj = status_r["$grp/$field"]
            if obj isa HDF5.Dataset && ndims(obj) == 2
                raw = read_intermediate_field(status_r, key, field, expected_entries)
                inter[field] = transpose_raw_matrix(raw)
            else
                inter[field] = read(obj)
            end
        end
        isempty(inter) && continue
        ctx = if op == :Xcorr && out == :best_lag
            (dt = entry_dt_vector(m_name, eachindex(module_station_idx[m_name])),)
        else
            (;)
        end
        misfits[m_name] = EXTRACTORS[(op, out)](inter, ctx)
        if haskey(module_station_idx, m_name)
            misfit_channel_id[m_name] = String.(read(db_h5["/$m_name/channel_id"]))
            misfit_station_idx[m_name] = module_station_idx[m_name]
        end
    end

    # === 4. DSL objectives: evaluate stored expression trees from primitive intermediates ===
    for m_name in modules
        m_name in dsl_names || continue
        evaluated = evaluate_dsl_objective(m_name, db_h5, status_r, paraspace_freq)
        misfits[m_name] = evaluated.values
        misfit_channel_id[m_name] = evaluated.channel_id
        misfit_station_idx[m_name] = evaluated.station_idx
    end
finally
    close(status_r)
    close(db_h5)
end
eval_ms = (time_ns() - t_eval_start) / 1.0e6

# Release raw intermediates and obs before Level 2 / aggregation allocations.
empty!(intermediate_store)
empty!(obs_store)

t_agg_start = time_ns()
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

# === 6. Hierarchical sum: channel → station → trial ===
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
aggregate_ms = (time_ns() - t_agg_start) / 1.0e6

# === 7. Write misfits, indices, and aggregate hierarchy in one transaction ===
t_write_start = time_ns()
h5open(status_path, "r+") do f
    haskey(f, "misfits") && delete_object(f, "misfits")
    create_group(f, "misfits")
    for (m_name, m) in misfits
        f["misfits"][m_name] = m
    end
    haskey(f, "misfit_index") && delete_object(f, "misfit_index")
    index_group = create_group(f, "misfit_index")
    for m_name in sort(collect(keys(misfit_channel_id)))
        module_group = create_group(index_group, m_name)
        write(module_group, "channel_id", misfit_channel_id[m_name])
        write(module_group, "station_idx", misfit_station_idx[m_name])
        write(module_group, "level", string(misfit_levels[m_name]))
    end

    haskey(f, "aggregate") && delete_object(f, "aggregate")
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
write_ms = (time_ns() - t_write_start) / 1.0e6
total_ms = (time_ns() - t_start) / 1.0e6

@info "assess: wrote $(length(misfits)) misfit matrices to $status_path"
for (m_name, m) in sort(collect(misfits), by = first)
    level = haskey(misfit_channel_id, m_name) ? "channel" : "station"
    @info "  $m_name : level=$level, shape=$(size(m))"
end
@info "assess: timing ms: total=$(round(total_ms; digits = 1)) eval=$(round(eval_ms; digits = 1)) aggregate=$(round(aggregate_ms; digits = 1)) write=$(round(write_ms; digits = 1)) threads=$(Threads.nthreads())"

# Convergence decision: write $DATA_DIR/.decision.txt for driver.sh.
# An empty file means convergence; multi-iteration refinement is not active yet.
if haskey(ENV, "DATA_DIR")
    decision_path = joinpath(ENV["DATA_DIR"], ".decision.txt")
    write(decision_path, "")
    @info "assess: converged — wrote empty decision for driver"
end
