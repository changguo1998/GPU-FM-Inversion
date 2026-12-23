#!/usr/bin/env julia
#
# assess.jl - Streaming chunked misfit evaluation, hierarchical aggregation,
# and Top-K tiered persistence.
#
# Usage:
#   julia scripts/assess.jl [--modules M1,M2,...] [--save-level compact|full]
#                           [--top-k K] [--stream-stdin] <database.h5> <plan_N.h5>
#                           [<intermediates_N.h5>] <assess_N.h5>
#
# Level 1 (base): EXTRACTORS[(operator, output)] or compiled DSL expressions
#                 transform chunked intermediates into misfit matrices.
# Level 2 (composed): COMPOSERS[operator] aggregates base misfit matrices
#                     (topologically ordered by bases) within each chunk.

using HDF5
using StageLog

using IO, Config, Aggregate, Misfit, Search

const _TILE_TRIALS = 64
const _STREAM_MAGIC = UInt8.(codeunits("FMSTRM01"))
const _STREAM_VERSION = UInt32(1)
const _STREAM_COMBO_TAG = UInt32(0x434D424F) # "CMBO"
const _STREAM_END_TAG = UInt32(0x454E4453)   # "ENDS"

struct StreamGroupSpec
    key::String
    n_phases::Int
    lag_type::UInt8
end

struct StreamHeader
    iteration::Int32
    n_trials::Int64
    n_mt::UInt64
    n_combos::UInt32
    need_psr::Bool
    need_waveform_scale::Bool
    groups::Vector{StreamGroupSpec}
end

function _stream_read_exact(io::Base.IO, ::Type{T}, label::String)::T where {T}
    try
        return read(io, T)
    catch e
        e isa EOFError && error("assess: truncated FMSTRM01 stream while reading $label")
        rethrow()
    end
end

function _stream_read_exact!(io::Base.IO, buf::AbstractArray, label::String)
    try
        read!(io, buf)
    catch e
        e isa EOFError && error("assess: truncated FMSTRM01 stream while reading $label")
        rethrow()
    end
    return buf
end

function read_stream_header(io::Base.IO)::StreamHeader
    ENDIAN_BOM == 0x04030201 || error("assess: FMSTRM01 stream requires a little-endian host")
    magic = Vector{UInt8}(undef, 8)
    _stream_read_exact!(io, magic, "preamble magic")
    magic == _STREAM_MAGIC || error("assess: invalid FMSTRM01 stream magic")
    version = _stream_read_exact(io, UInt32, "preamble version")
    version == _STREAM_VERSION ||
        error("assess: unsupported FMSTRM01 stream version $version (expected $_STREAM_VERSION)")
    iter = _stream_read_exact(io, Int32, "preamble iteration")
    n_trials = _stream_read_exact(io, Int64, "preamble N_trials")
    n_mt = _stream_read_exact(io, UInt64, "preamble n_mt")
    n_combos = _stream_read_exact(io, UInt32, "preamble n_combos")
    n_groups = _stream_read_exact(io, UInt32, "preamble n_groups")
    flags = _stream_read_exact(io, UInt32, "preamble flags")
    (flags & ~UInt32(0x3)) == 0 ||
        error("assess: unsupported FMSTRM01 flags $(string(flags; base = 16))")
    need_psr = (flags & UInt32(0x1)) != 0
    need_wf = (flags & UInt32(0x2)) != 0

    groups = StreamGroupSpec[]
    seen = Set{String}()
    for gi in 1:Int(n_groups)
        klen = _stream_read_exact(io, UInt32, "group[$gi] key_len")
        klen > 0 || error("assess: empty key in FMSTRM01 group[$gi]")
        kbytes = Vector{UInt8}(undef, Int(klen))
        _stream_read_exact!(io, kbytes, "group[$gi] key")
        key = String(kbytes)
        key in seen && error("assess: duplicate group key '$key' in FMSTRM01 stream")
        push!(seen, key)
        np = Int(_stream_read_exact(io, UInt32, "group[$gi] n_phases"))
        np > 0 || error("assess: non-positive n_phases for FMSTRM01 group '$key'")
        lag_type = _stream_read_exact(io, UInt8, "group[$gi] lag_type")
        lag_type in (0x01, 0x02, 0x03) ||
            error("assess: invalid lag_type $lag_type for FMSTRM01 group '$key'")
        push!(groups, StreamGroupSpec(key, np, lag_type))
    end
    return StreamHeader(iter, n_trials, n_mt, n_combos, need_psr, need_wf, groups)
end

function parse_positive_int(raw::AbstractString, label::String)::Int
    val = try
        parse(Int, strip(raw))
    catch
        error("$label must be a positive integer, got '$raw'")
    end
    val > 0 || error("$label must be a positive integer, got '$raw'")
    return val
end

function parse_chunk_trials()::Int
    raw = strip(get(ENV, "FM_ASSESS_CHUNK_TRIALS", ""))
    isempty(raw) && return 16_384
    return parse_positive_int(raw, "FM_ASSESS_CHUNK_TRIALS")
end

function parse_save_level(raw::AbstractString)::String
    lvl = lowercase(strip(raw))
    lvl in ("compact", "full") ||
        error("assess: save level must be 'compact' or 'full', got '$raw'")
    return lvl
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
    cli_save_level = nothing
    cli_top_k = nothing
    stream_stdin = false
    positional = String[]
    i = 1
    while i <= length(args)
        flag = args[i]
        if flag == "--modules"
            i < length(args) || error("assess: missing value for --modules")
            cli_modules = args[i + 1]
            i += 2
        elseif flag == "--save-level"
            i < length(args) || error("assess: missing value for --save-level")
            cli_save_level = args[i + 1]
            i += 2
        elseif flag == "--top-k"
            i < length(args) || error("assess: missing value for --top-k")
            cli_top_k = args[i + 1]
            i += 2
        elseif flag == "--stream-stdin"
            stream_stdin = true
            i += 1
        elseif startswith(flag, "--")
            error("assess: unknown option '$flag'")
        else
            push!(positional, flag)
            i += 1
        end
    end
    expected = stream_stdin ? 3 : 4
    length(positional) == expected || error(
        "Usage: julia scripts/assess.jl [--modules M1,M2,...] [--save-level compact|full] [--top-k K] [--stream-stdin] <database.h5> <plan_N.h5> [<intermediates_N.h5>] <assess_N.h5>",
    )
    return (
        modules = cli_modules,
        save_level = cli_save_level,
        top_k = cli_top_k,
        stream_stdin = stream_stdin,
        db_path = positional[1],
        plan_path = positional[2],
        inter_path = stream_stdin ? "" : positional[3],
        assess_path = stream_stdin ? positional[3] : positional[4],
    )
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

function gather_sub!(
    dst::Matrix{Float64},
    raw::AbstractMatrix,
    rows::Vector{Int},
    local_range::UnitRange{Int},
)::Matrix{Float64}
    n_rows = length(rows)
    n_cols = length(local_range)
    t0 = first(local_range) - 1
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

function gather_sub(raw::AbstractMatrix, rows::Vector{Int}, local_range::UnitRange{Int})
    dst = Matrix{Float64}(undef, length(rows), length(local_range))
    return gather_sub!(dst, raw, rows, local_range)
end

function gather_sub_scaled(
    raw::AbstractMatrix,
    rows::Vector{Int},
    local_range::UnitRange{Int},
    scales::Vector{Float64},
)::Matrix{Float64}
    n_rows = length(rows)
    n_cols = length(local_range)
    t0 = first(local_range) - 1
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

function gather_sub_rms(
    raw::AbstractMatrix,
    rows::Vector{Int},
    local_range::UnitRange{Int},
    n_samples::Float64,
)::Matrix{Float64}
    n_rows = length(rows)
    n_cols = length(local_range)
    t0 = first(local_range) - 1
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

function gather_sub_rms_multiband(
    raw::AbstractMatrix,
    rows::Vector{Int},
    local_range::UnitRange{Int},
    chunk_freq_idx::Vector{Int32},
    n_samples_by_f::Vector{Float64},
)::Matrix{Float64}
    n_rows = length(rows)
    n_cols = length(local_range)
    t0 = first(local_range) - 1
    dst = Matrix{Float64}(undef, n_rows, n_cols)
    @inbounds for j0 in 1:_TILE_TRIALS:n_cols
        j1 = min(j0 + _TILE_TRIALS - 1, n_cols)
        for i in 1:n_rows
            r = rows[i]
            for j in j0:j1
                lt = t0 + j
                dst[i, j] = sqrt(Float64(raw[lt, r]) / n_samples_by_f[Int(chunk_freq_idx[lt])])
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

function chunk_output_rows(value, sub_len::Int, name::String)::Int
    if value isa Number
        return 1
    elseif value isa AbstractVector && length(value) == sub_len
        return 1
    elseif value isa AbstractMatrix && (size(value, 2) == sub_len || size(value, 2) == 1)
        return size(value, 1)
    end
    error("assess: objective $name produced invalid shape $(size(value))")
end

function write_sub_result!(
    result::Matrix{Float64},
    local_range::UnitRange{Int},
    value,
    name::String,
)::Int
    sub_len = length(local_range)
    t0 = first(local_range) - 1
    n_rows = size(result, 1)
    nonfinite = 0
    if value isa Number
        v = Float64(value)
        n_rows == 1 || error("assess: objective $name chunk shape mismatch")
        if !isfinite(v)
            nonfinite = sub_len
        end
        @inbounds for j in 1:sub_len
            result[1, t0 + j] = v
        end
    elseif value isa AbstractVector && length(value) == sub_len
        n_rows == 1 || error("assess: objective $name chunk shape mismatch")
        @inbounds for j in 1:sub_len
            v = Float64(value[j])
            nonfinite += !isfinite(v)
            result[1, t0 + j] = v
        end
    elseif value isa AbstractMatrix && size(value, 2) == sub_len
        size(value, 1) == n_rows || error("assess: objective $name chunk shape mismatch")
        @inbounds for j in 1:sub_len, i in 1:n_rows
            v = Float64(value[i, j])
            nonfinite += !isfinite(v)
            result[i, t0 + j] = v
        end
    elseif value isa AbstractMatrix && size(value, 2) == 1
        size(value, 1) == n_rows || error("assess: objective $name chunk shape mismatch")
        @inbounds for i in 1:n_rows
            v = Float64(value[i, 1])
            if !isfinite(v)
                nonfinite += sub_len
            end
            for j in 1:sub_len
                result[i, t0 + j] = v
            end
        end
    else
        error("assess: objective $name produced invalid shape $(size(value))")
    end
    return nonfinite
end

# Strict total order matching argmin while breaking ties deterministically by trial_idx.
@inline function _is_better(va::Float64, ia::Int64, vb::Float64, ib::Int64)::Bool
    na = isnan(va)
    nb = isnan(vb)
    na != nb && return !na
    va != vb && return va < vb
    return ia < ib
end

mutable struct TopKTracker
    capacity::Int
    count::Int
    worst_pos::Int
    worst_val::Float64
    worst_idx::Int64
    trial_idx::Vector{Int64}
    total::Vector{Float64}
    station_total::Matrix{Float64}
    misfits::Dict{String, Matrix{Float64}}
    intermediates::Dict{String, Tuple{Matrix{Float32}, Matrix{Int32}}}
end

function TopKTracker(
    capacity::Int,
    n_stations::Int,
    eval_names::Vector{String},
    misfit_rows::Dict{String, Int},
    active_xcorr_keys::Vector{String},
    group_n_phases::Dict{String, Int},
)
    misfits = Dict{String, Matrix{Float64}}(
        m => Matrix{Float64}(undef, misfit_rows[m], capacity) for m in eval_names
    )
    intermediates = Dict{String, Tuple{Matrix{Float32}, Matrix{Int32}}}(
        k => (
            Matrix{Float32}(undef, group_n_phases[k], capacity),
            Matrix{Int32}(undef, group_n_phases[k], capacity),
        ) for k in active_xcorr_keys
    )
    return TopKTracker(
        capacity,
        0,
        1,
        NaN,
        typemax(Int64),
        Vector{Int64}(undef, capacity),
        Vector{Float64}(undef, capacity),
        Matrix{Float64}(undef, n_stations, capacity),
        misfits,
        intermediates,
    )
end

function _refresh_worst!(tk::TopKTracker)
    wp = 1
    wv = tk.total[1]
    wi = tk.trial_idx[1]
    @inbounds for p in 2:(tk.count)
        vp = tk.total[p]
        ip = tk.trial_idx[p]
        if _is_better(wv, wi, vp, ip)
            wp = p
            wv = vp
            wi = ip
        end
    end
    tk.worst_pos = wp
    tk.worst_val = wv
    tk.worst_idx = wi
    return nothing
end

function _store_slot!(
    tk::TopKTracker,
    pos::Int,
    global_idx::Int64,
    val::Float64,
    local_j::Int,
    station_total::Matrix{Float64},
    chunk_misfits::Dict{String, Matrix{Float64}},
    chunk_raw::Dict{Tuple{String, String}, AbstractMatrix},
)
    tk.trial_idx[pos] = global_idx
    tk.total[pos] = val
    @inbounds for s in axes(station_total, 1)
        tk.station_total[s, pos] = station_total[s, local_j]
    end
    for (m, dst) in tk.misfits
        src = chunk_misfits[m]
        @inbounds for r in axes(dst, 1)
            dst[r, pos] = src[r, local_j]
        end
    end
    for (key, (cc_dst, lag_dst)) in tk.intermediates
        cc_src = chunk_raw[(key, "cc_max")]
        lag_src = chunk_raw[(key, "best_lag")]
        @inbounds for p in axes(cc_dst, 1)
            cc_dst[p, pos] = Float32(cc_src[local_j, p])
            lag_dst[p, pos] = Int32(lag_src[local_j, p])
        end
    end
    return nothing
end

function update_topk!(
    tk::TopKTracker,
    global_t0::Int,
    chunk_len::Int,
    hbuf::Aggregate.HierarchicalBuffers,
    chunk_misfits::Dict{String, Matrix{Float64}},
    chunk_raw::Dict{Tuple{String, String}, AbstractMatrix},
)
    k_cap = tk.capacity
    k_cap == 0 && return nothing
    totals = hbuf.total
    st_tot = hbuf.station_total
    @inbounds for j in 1:chunk_len
        v = totals[j]
        tid = Int64(global_t0 + j - 1)
        if tk.count < k_cap
            tk.count += 1
            pos = tk.count
            _store_slot!(tk, pos, tid, v, j, st_tot, chunk_misfits, chunk_raw)
            if pos == 1 || _is_better(tk.worst_val, tk.worst_idx, v, tid)
                tk.worst_pos = pos
                tk.worst_val = v
                tk.worst_idx = tid
            end
        elseif _is_better(v, tid, tk.worst_val, tk.worst_idx)
            pos = tk.worst_pos
            _store_slot!(tk, pos, tid, v, j, st_tot, chunk_misfits, chunk_raw)
            _refresh_worst!(tk)
        end
    end
    return nothing
end

function finalize_topk!(tk::TopKTracker)
    n = tk.count
    perm = collect(1:n)
    sort!(
        perm;
        lt = (a, b) -> _is_better(tk.total[a], tk.trial_idx[a], tk.total[b], tk.trial_idx[b]),
    )
    tk.trial_idx = tk.trial_idx[perm]
    tk.total = tk.total[perm]
    tk.station_total = tk.station_total[:, perm]
    for m in keys(tk.misfits)
        tk.misfits[m] = tk.misfits[m][:, perm]
    end
    for key in keys(tk.intermediates)
        cc_dst, lag_dst = tk.intermediates[key]
        tk.intermediates[key] = (cc_dst[:, perm], lag_dst[:, perm])
    end
    return tk
end

struct Level1Spec
    name::String
    key::String
    op::Symbol
    out::Symbol
    fields::Vector{String}
    dt_vec::Vector{Float64}
end

mutable struct DslSpec
    name::String
    expr::Any
    bases::Vector{String}
    base_keys::Dict{String, String}
    base_rows::Dict{String, Vector{Int}}
    base_band_counts::Dict{String, Int}
    target_ids::Vector{String}
    station_idx::Vector{Int32}
    call_base::Dict{UInt, String}
    dt_cache::Dict{String, Vector{Float64}}
    obs_prim_cache::Dict{Tuple{String, DataType}, Dict{Int, Vector{Float64}}}
    n_samples_cache::Dict{String, Vector{Float64}}
    nonfinite_count::Int
    total_count::Int
end

struct Level2Spec
    name::String
    op::Symbol
    out::Symbol
    bases::Vector{String}
end

function collect_base_xcorr_keys(
    cfg,
    start_names::AbstractVector{String},
    valid_keys::Set{String},
)::Vector{String}
    visited = Set{String}()
    found = Set{String}()
    stack = copy(String.(start_names))
    while !isempty(stack)
        m_name = pop!(stack)
        m_name in visited && continue
        push!(visited, m_name)
        mcfg = get(cfg, m_name, nothing)
        mcfg isa AbstractDict || continue
        if Int8(get(mcfg, "is_composed", 0)) == 0
            if String(get(mcfg, "operator", "")) == "Xcorr" && haskey(mcfg, "phase")
                key = intermediate_key(mcfg)
                key in valid_keys && push!(found, key)
            end
        else
            for b in String.(get(mcfg, "bases", String[]))
                push!(stack, b)
            end
        end
    end
    return sort!(collect(found))
end

# ── Main Top-Level Execution ──
t_start = time_ns()
cli = parse_assess_args(ARGS)
db_path = cli.db_path
plan_path = cli.plan_path
inter_path = cli.inter_path
assess_path = cli.assess_path

run_dir = strip(get(ENV, "RUN_DIR", ""))
isempty(run_dir) && (run_dir = strip(get(ENV, "DATA_DIR", "")))
if !isempty(run_dir)
    mkpath(run_dir)
    StageLog.setup_logger!("assess", joinpath(run_dir, "assess.log"))
end

chunk_trials = parse_chunk_trials()
env_save_level = strip(get(ENV, "FM_ASSESS_SAVE_LEVEL", ""))
save_level = if cli.save_level !== nothing
    parse_save_level(cli.save_level)
elseif !isempty(env_save_level)
    parse_save_level(env_save_level)
else
    "compact"
end
env_top_k = strip(get(ENV, "FM_ASSESS_TOP_K", ""))
top_k_req = if cli.top_k !== nothing
    parse_positive_int(cli.top_k, "--top-k")
elseif !isempty(env_top_k)
    parse_positive_int(env_top_k, "FM_ASSESS_TOP_K")
else
    100
end

# === 1. Read /config, /station, and virtual /plan ===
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

stations = IO.read_stations(db_path)
N_stations = length(stations)
plan = IO.read_plan(plan_path)
N_trials = Int(Search.plan_n_trials(plan))
iteration = plan.iteration
N_trials > 0 || error("assess: plan has no trials")
unique_freqs = sort!(unique(Int.(plan.freq_indices)))
all(>=(1), unique_freqs) || error("assess: plan freq_indices must be >= 1")
max_freq_idx = maximum(unique_freqs)
single_band = length(unique_freqs) == 1
single_fidx = single_band ? only(unique_freqs) : 0
dsl_names = haskey(cfg, "objectives") ? Set(String.(keys(cfg["objectives"]))) : Set{String}()

# === 2. Pre-pass: load deduplicated DB metadata, obs primitives, and validate intermediates ===
group_channel_id = Dict{String, Vector{String}}()
group_station_idx = Dict{String, Vector{Int32}}()
group_n_phases = Dict{String, Int}()
obs_store = Dict{Tuple{String, Int}, Matrix{Float64}}()
required_fields = Set{Tuple{String, String}}()
level1_specs = Level1Spec[]
dsl_specs = DslSpec[]
level2_pending = String[]
misfit_channel_id = Dict{String, Vector{String}}()
misfit_station_idx = Dict{String, Vector{Int32}}()
misfit_levels = Dict{String, Symbol}()

function entry_dt_vector(key::String, rows::AbstractVector{<:Integer})::Vector{Float64}
    haskey(group_station_idx, key) || error("assess: missing station_idx for group $key")
    sidxs = group_station_idx[key]
    dts = Vector{Float64}(undef, length(rows))
    for (i, r) in enumerate(rows)
        sidx = Int(sidxs[r])
        1 <= sidx <= N_stations ||
            error("assess: group $key row $r station_idx $sidx out of range 1:$N_stations")
        dts[i] = stations[sidx].dt
    end
    return dts
end

function read_obs_group(
    h5::HDF5.File,
    key::String,
    fidx::Int,
    expected_entries::Int,
)::Matrix{Float64}
    mat = get!(obs_store, (key, fidx)) do
        path = "/$key/obs/$fidx/obs"
        haskey(h5, path) || error("assess: missing observation dataset $path")
        Float64.(read(h5[path]))
    end
    size(mat, 1) == expected_entries || error(
        "assess: /$key/obs/$fidx/obs entry count $(size(mat, 1)) != expected ($expected_entries)",
    )
    return mat
end

function build_dsl_spec(name::String, db_h5::HDF5.File, paraspace_freq::Vector{Float64})::DslSpec
    mcfg = cfg[name]
    expr = Misfit.decode_expression(cfg["objectives"][name])
    bases = Int8(mcfg["is_composed"]) == 1 ? String.(mcfg["bases"]) : [name]
    isempty(bases) && error("assess: objective $name has no waveform bases")

    base_keys = Dict{String, String}(base => intermediate_key(cfg[base]) for base in bases)
    for (base, key) in base_keys
        haskey(group_channel_id, key) ||
            error("assess: objective $name missing deduplicated DB group /$key")
    end

    first_key = base_keys[first(bases)]
    target_ids = copy(group_channel_id[first_key])
    for base in Iterators.drop(bases, 1)
        available = Set(group_channel_id[base_keys[base]])
        filter!(id -> id in available, target_ids)
    end
    isempty(target_ids) && error("assess: objective $name bases have no common channel_id")

    base_rows = Dict(base => begin
        ids = group_channel_id[base_keys[base]]
        row_of = Dict(id => row for (row, id) in enumerate(ids))
        [row_of[id] for id in target_ids]
    end for base in bases)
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

    function resolve_waveform_base(node, call_op = nothing, call_kwargs = nothing)::String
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
            fk = base_keys[first(candidates)]
            all(b -> base_keys[b] == fk, candidates) && return first(candidates)
        end
        length(candidates) == 1 || error(
            "assess: objective $name cannot uniquely resolve $(node.phase) waveform base (matched $candidates)",
        )
        return only(candidates)
    end

    call_base = Dict{UInt, String}()
    dt_cache = Dict{String, Vector{Float64}}()
    obs_prim_cache = Dict{Tuple{String, DataType}, Dict{Int, Vector{Float64}}}()
    n_samples_cache = Dict{String, Vector{Float64}}()

    function preload!(node)
        node isa Misfit.CallNode || return nothing
        op = node.op
        if op isa Union{Misfit.MaxCCOp, Misfit.LagCCOp}
            wf = node.args[1]
            base = resolve_waveform_base(wf, op, node.kwargs)
            key = base_keys[base]
            field = primitive_intermediate_field(op)
            push!(required_fields, (key, field))
            call_base[objectid(node)] = base
            if op isa Misfit.LagCCOp && !haskey(dt_cache, base)
                dt_cache[base] = entry_dt_vector(key, base_rows[base])
            end
            return nothing
        elseif op isa Union{Misfit.AmpScaleOp, Misfit.SignScaleOp} || (
            op isa Union{Misfit.EnergyOp, Misfit.RMSOp} && only(node.args) isa Misfit.WaveformNode
        )
            wf = only(node.args)
            base = resolve_waveform_base(wf, op, node.kwargs)
            key = base_keys[base]
            rows = base_rows[base]
            call_base[objectid(node)] = base
            if wf.role == :observed
                cache_key = (base, typeof(op))
                if !haskey(obs_prim_cache, cache_key)
                    per_freq = Dict{Int, Vector{Float64}}()
                    for fidx in unique_freqs
                        lf = local_band_idx(base, fidx)
                        haskey(per_freq, lf) && continue
                        obs = view(read_obs_group(db_h5, key, lf, group_n_phases[key]), rows, :)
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
                push!(required_fields, (key, field))
                if op isa Misfit.RMSOp && !haskey(n_samples_cache, base)
                    ns = Vector{Float64}(undef, max_freq_idx)
                    for fidx in unique_freqs
                        lf = local_band_idx(base, fidx)
                        ns[fidx] =
                            Float64(size(read_obs_group(db_h5, key, lf, group_n_phases[key]), 2))
                    end
                    n_samples_cache[base] = ns
                end
            end
            return nothing
        end
        for arg in node.args
            preload!(arg)
        end
        return nothing
    end

    preload!(expr)
    st_idx = Int32.(group_station_idx[first_key][base_rows[first(bases)]])
    return DslSpec(
        name,
        expr,
        bases,
        base_keys,
        base_rows,
        base_band_counts,
        target_ids,
        st_idx,
        call_base,
        dt_cache,
        obs_prim_cache,
        n_samples_cache,
        0,
        0,
    )
end

function resolve_dsl_call(
    spec::DslSpec,
    call,
    local_range::UnitRange{Int},
    chunk_raw::Dict{Tuple{String, String}, AbstractMatrix},
    chunk_freq_idx::Vector{Int32},
)
    op = call.op
    node = op isa Union{Misfit.MaxCCOp, Misfit.LagCCOp} ? call.args[1] : only(call.args)
    base = spec.call_base[objectid(call)]
    key = spec.base_keys[base]
    rows = spec.base_rows[base]
    if op isa Misfit.MaxCCOp
        return gather_sub(chunk_raw[(key, "cc_max")], rows, local_range)
    elseif op isa Misfit.LagCCOp
        return gather_sub_scaled(
            chunk_raw[(key, "best_lag")],
            rows,
            local_range,
            spec.dt_cache[base],
        )
    end
    n_bands = spec.base_band_counts[base]
    base_is_single = n_bands == 1 || single_band
    if node.role == :observed
        per_freq = spec.obs_prim_cache[(base, typeof(op))]
        if base_is_single
            lf = n_bands == 1 ? 1 : single_fidx
            return reshape(per_freq[lf], :, 1)
        end
        n_rows = length(rows)
        n_cols = length(local_range)
        t0 = first(local_range) - 1
        out = Matrix{Float64}(undef, n_rows, n_cols)
        @inbounds for j in 1:n_cols
            fi = Int(chunk_freq_idx[t0 + j])
            lf = n_bands == 1 ? 1 : fi
            col = per_freq[lf]
            for i in 1:n_rows
                out[i, j] = col[i]
            end
        end
        return out
    else
        if op isa Misfit.EnergyOp
            return gather_sub(chunk_raw[(key, "syn_energy")], rows, local_range)
        elseif op isa Misfit.RMSOp
            ns = spec.n_samples_cache[base]
            if base_is_single
                f_ref = n_bands == 1 ? first(unique_freqs) : single_fidx
                return gather_sub_rms(chunk_raw[(key, "syn_energy")], rows, local_range, ns[f_ref])
            end
            return gather_sub_rms_multiband(
                chunk_raw[(key, "syn_energy")],
                rows,
                local_range,
                chunk_freq_idx,
                ns,
            )
        elseif op isa Misfit.AmpScaleOp
            return gather_sub(chunk_raw[(key, "amp_scale")], rows, local_range)
        elseif op isa Misfit.SignScaleOp
            return gather_sub(chunk_raw[(key, "sign_scale")], rows, local_range)
        end
    end
    error("assess: objective $(spec.name) has unsupported primitive $(typeof(op))")
end

const _t_eval_ms = Ref(0.0)
const _t_agg_ms = Ref(0.0)
const _t_write_ms = Ref(0.0)
const _out_h5 = Ref{Union{Nothing, HDF5.File}}(nothing)
const _local_tmp_path = Ref("")
const _summary_eval_names = Ref(String[])
const _summary_rows = Ref(Dict{String, Int}())
const _summary_topk = Ref(0)
const _summary_chunk = Ref(0)

db_h5 = h5open(db_path, "r")
inter_h5 = cli.stream_stdin ? nothing : h5open(inter_path, "r")
try
    eval_names = String[]
    active_xcorr_keys = String[]
    level2_order = Level2Spec[]
    total = Vector{Float64}(undef, N_trials)
    full_misfit_dsets = Dict{String, HDF5.Dataset}()
    full_ch_dsets = Dict{String, HDF5.Dataset}()
    full_st_dsets = Dict{String, HDF5.Dataset}()
    topk_ref = Ref{Union{Nothing, TopKTracker}}(nothing)
    chunk_rows_ref = Ref(Dict{String, Int}())

    stream_hdr = cli.stream_stdin ? read_stream_header(stdin) : nothing
    stream_group_map = Dict{String, StreamGroupSpec}()
    if stream_hdr !== nothing
        stream_hdr.iteration == Int32(iteration) || error(
            "assess: stream iteration ($(stream_hdr.iteration)) != plan iteration ($iteration)",
        )
        stream_hdr.n_trials == Int64(N_trials) ||
            error("assess: stream N_trials ($(stream_hdr.n_trials)) != plan N_trials ($N_trials)")
        expected_combos =
            length(plan.location_indices) *
            length(plan.freq_indices) *
            length(plan.duration_indices)
        expected_mt =
            length(plan.strike_indices) *
            length(plan.dip_indices) *
            length(plan.rake_indices) *
            length(plan.iso_indices) *
            length(plan.clvd_indices)
        stream_hdr.n_combos == UInt32(expected_combos) || error(
            "assess: stream n_combos ($(stream_hdr.n_combos)) != plan combos ($expected_combos)",
        )
        stream_hdr.n_mt == UInt64(expected_mt) ||
            error("assess: stream n_mt ($(stream_hdr.n_mt)) != plan n_mt ($expected_mt)")
        Int64(stream_hdr.n_combos) * Int64(stream_hdr.n_mt) == Int64(N_trials) ||
            error("assess: stream n_combos * n_mt != N_trials ($N_trials)")
        for g in stream_hdr.groups
            stream_group_map[g.key] = g
        end
    elseif haskey(inter_h5, "/meta/N_trials")
        inter_n = Int64(read(inter_h5["/meta/N_trials"]))
        inter_n == Int64(N_trials) ||
            error("assess: intermediates /meta/N_trials ($inter_n) != plan N_trials ($N_trials)")
    end

    paraspace_freq = Float64.(read(db_h5["/paraspace/frequency"]))
    for m_name in all_modules
        mcfg = cfg[m_name]
        Int8(get(mcfg, "is_composed", 0)) == 0 || continue
        haskey(mcfg, "phase") || continue
        key = intermediate_key(mcfg)
        haskey(group_channel_id, key) && continue
        ch_path = "/$key/channel_id"
        si_path = "/$key/station_idx"
        if haskey(db_h5, ch_path) && haskey(db_h5, si_path)
            ids = String.(read(db_h5[ch_path]))
            sidxs = Int32.(read(db_h5[si_path]))
            length(ids) == length(sidxs) ||
                error("assess: /$key channel_id and station_idx lengths differ")
            group_channel_id[key] = ids
            group_station_idx[key] = sidxs
            group_n_phases[key] = length(ids)
        end
    end

    valid_inter_keys = Set{String}()
    if stream_hdr !== nothing
        for g in stream_hdr.groups
            if haskey(group_n_phases, g.key) && g.n_phases != group_n_phases[g.key]
                error(
                    "assess: stream group '$(g.key)' n_phases ($(g.n_phases)) != expected ($(group_n_phases[g.key]))",
                )
            end
            haskey(group_channel_id, g.key) && push!(valid_inter_keys, g.key)
        end
    else
        for key in keys(group_channel_id)
            haskey(inter_h5, "/intermediates/$key") && push!(valid_inter_keys, key)
        end
    end
    active_xcorr_keys = collect_base_xcorr_keys(cfg, modules, valid_inter_keys)
    for key in active_xcorr_keys
        push!(required_fields, (key, "cc_max"))
        push!(required_fields, (key, "best_lag"))
    end

    # Prepare Level 1 non-DSL specs and queue Level 2 composed modules.
    for m_name in modules
        m_name in dsl_names && continue
        mcfg = cfg[m_name]
        if Int8(mcfg["is_composed"]) == 1
            push!(level2_pending, m_name)
            continue
        end
        op = Symbol(mcfg["operator"])
        out = Symbol(mcfg["output"])
        key = intermediate_key(mcfg)
        if stream_hdr !== nothing
            haskey(stream_group_map, key) || continue
        else
            haskey(inter_h5, "/intermediates/$key") || continue
        end
        fields = if op == :Xcorr && out == :cc_max
            ["cc_max"]
        elseif op == :Xcorr && out == :best_lag
            ["best_lag"]
        elseif stream_hdr !== nothing
            fs = ["cc_max", "best_lag"]
            stream_hdr.need_psr && push!(fs, "syn_energy")
            if stream_hdr.need_waveform_scale
                push!(fs, "amp_scale")
                push!(fs, "sign_scale")
            end
            fs
        else
            grp = "/intermediates/$key"
            String[
                String(fn) for fn in keys(inter_h5[grp]) if
                inter_h5["$grp/$fn"] isa HDF5.Dataset && ndims(inter_h5["$grp/$fn"]) == 2
            ]
        end
        isempty(fields) && continue
        for fn in fields
            push!(required_fields, (key, fn))
        end
        dt_vec = if op == :Xcorr && out == :best_lag
            entry_dt_vector(key, 1:group_n_phases[key])
        else
            Float64[]
        end
        push!(level1_specs, Level1Spec(m_name, key, op, out, fields, dt_vec))
        if haskey(group_channel_id, key)
            misfit_channel_id[m_name] = group_channel_id[key]
            misfit_station_idx[m_name] = group_station_idx[key]
            misfit_levels[m_name] = :phase
        else
            misfit_levels[m_name] = :station
        end
        push!(eval_names, m_name)
    end

    # Prepare DSL specs (reading obs only once on main thread).
    for m_name in modules
        m_name in dsl_names || continue
        spec = build_dsl_spec(m_name, db_h5, paraspace_freq)
        push!(dsl_specs, spec)
        misfit_channel_id[m_name] = spec.target_ids
        misfit_station_idx[m_name] = spec.station_idx
        misfit_levels[m_name] = Int8(cfg[m_name]["is_composed"]) == 1 ? :channel : :phase
        push!(eval_names, m_name)
    end

    # Topologically order Level 2 non-DSL composers.
    ready = Set(eval_names)
    remaining = copy(level2_pending)
    while !isempty(remaining)
        progressed = false
        for m_name in collect(remaining)
            mcfg = cfg[m_name]
            bs = String.(mcfg["bases"])
            if all(b in ready for b in bs)
                op = Symbol(mcfg["operator"])
                out = Symbol(mcfg["output"])
                haskey(COMPOSERS, op) ||
                    error("assess: unsupported composer operator $op for $m_name")
                push!(level2_order, Level2Spec(m_name, op, out, bs))
                push!(ready, m_name)
                push!(eval_names, m_name)
                misfit_levels[m_name] = :station
                filter!(!=(m_name), remaining)
                progressed = true
            end
        end
        progressed || error("assess: circular or unresolved bases in $remaining")
    end

    empty!(obs_store)
    sort!(eval_names)

    # Validate required intermediate datasets (or stream header fields).
    inter_dsets = Dict{Tuple{String, String}, HDF5.Dataset}()
    if stream_hdr !== nothing
        for (key, field) in required_fields
            haskey(stream_group_map, key) ||
                error("assess: missing stream group '$key' for required field '$field'")
            if field in ("cc_max", "best_lag")
                continue
            elseif field == "syn_energy"
                stream_hdr.need_psr || error("assess: stream missing syn_energy required by '$key'")
            elseif field in ("amp_scale", "sign_scale")
                stream_hdr.need_waveform_scale ||
                    error("assess: stream missing $field required by '$key'")
            else
                error("assess: unsupported stream field '$field' for group '$key'")
            end
        end
    else
        for (key, field) in required_fields
            path = "/intermediates/$key/$field"
            haskey(inter_h5, path) || error("assess: missing intermediate dataset $path")
            dset = inter_h5[path]
            ndims(dset) == 2 || error("assess: $path is not a 2D matrix")
            size(dset, 1) == N_trials ||
                error("assess: $path row count $(size(dset, 1)) != N_trials ($N_trials)")
            if haskey(group_n_phases, key)
                size(dset, 2) == group_n_phases[key] || error(
                    "assess: $path entry count $(size(dset, 2)) != expected ($(group_n_phases[key]))",
                )
            end
            inter_dsets[(key, field)] = dset
        end
    end

    absolute_modules = Set{String}()
    for m_name in eval_names
        mcfg = cfg[m_name]
        if Int8(mcfg["is_composed"]) == 0 &&
           get(mcfg, "operator", "") == "Xcorr" &&
           get(mcfg, "output", "") == "best_lag"
            push!(absolute_modules, m_name)
        end
    end

    hplan = Aggregate.build_hierarchical_plan(
        eval_names,
        misfit_channel_id,
        misfit_station_idx,
        misfit_levels,
        N_stations;
        absolute_modules = absolute_modules,
    )
    max_chunk = min(chunk_trials, N_trials)
    hbuf = Aggregate.HierarchicalBuffers(hplan, max_chunk)
    chunk_freq_idx = Vector{Int32}(undef, max_chunk)
    actual_k = min(top_k_req, N_trials)
    initialized_outputs = Ref(false)

    function init_outputs!(chunk_misfits::Dict{String, Matrix{Float64}})
        misfit_rows = Dict{String, Int}(m => size(chunk_misfits[m], 1) for m in eval_names)
        chunk_rows_ref[] = misfit_rows
        topk_ref[] = TopKTracker(
            actual_k,
            N_stations,
            eval_names,
            misfit_rows,
            active_xcorr_keys,
            group_n_phases,
        )
        if save_level == "full"
            abs_out = abspath(assess_path)
            mkpath(dirname(abs_out))
            _local_tmp_path[] = abs_out * ".tmp." * string(getpid())
            f_out = h5open(_local_tmp_path[], "w")
            _out_h5[] = f_out
            m_grp = create_group(f_out, "misfits")
            for m in eval_names
                full_misfit_dsets[m] =
                    create_dataset(m_grp, m, datatype(Float64), dataspace(misfit_rows[m], N_trials))
            end
            agg_grp = create_group(f_out, "aggregate")
            ch_grp = create_group(agg_grp, "channel")
            for name in ("phase_sum", "direct_sum", "total")
                full_ch_dsets[name] = create_dataset(
                    ch_grp,
                    name,
                    datatype(Float64),
                    dataspace(hplan.n_channels, N_trials),
                )
            end
            st_grp = create_group(agg_grp, "station")
            for name in ("channel_sum", "direct_sum", "total")
                full_st_dsets[name] =
                    create_dataset(st_grp, name, datatype(Float64), dataspace(N_stations, N_trials))
            end
        end
        initialized_outputs[] = true
        return nothing
    end

    function process_chunk!(
        global_t0::Int,
        chunk_len::Int,
        chunk_raw::Dict{Tuple{String, String}, AbstractMatrix},
    )
        t_c0 = time_ns()
        @inbounds for j in 1:chunk_len
            chunk_freq_idx[j] = Search.decode_freq_idx(plan, global_t0 + j - 1)
        end

        chunk_misfits = Dict{String, Matrix{Float64}}()
        # Level 1 non-DSL
        for spec in level1_specs
            inter = Dict{String, Any}()
            for fn in spec.fields
                inter[fn] = transpose_raw_matrix(chunk_raw[(spec.key, fn)])
            end
            ctx = (spec.op == :Xcorr && spec.out == :best_lag) ? (dt = spec.dt_vec,) : (;)
            res = EXTRACTORS[(spec.op, spec.out)](inter, ctx)
            chunk_misfits[spec.name] = res isa Matrix{Float64} ? res : Matrix{Float64}(res)
        end

        # DSL objectives (parallelized across sub-ranges within the chunk)
        n_sub = min(Threads.nthreads(), max(1, cld(chunk_len, _TILE_TRIALS)))
        sub_size = cld(chunk_len, n_sub)
        sub_ranges = [s0:min(s0 + sub_size - 1, chunk_len) for s0 in 1:sub_size:chunk_len]
        for spec in dsl_specs
            r1 = sub_ranges[1]
            v1 = Misfit.evaluate_pipeline(
                spec.expr,
                call -> resolve_dsl_call(spec, call, r1, chunk_raw, chunk_freq_idx),
            )
            n_out_rows = chunk_output_rows(v1, length(r1), spec.name)
            dst = Matrix{Float64}(undef, n_out_rows, chunk_len)
            sub_nf = zeros(Int, length(sub_ranges))
            sub_nf[1] = write_sub_result!(dst, r1, v1, spec.name)
            if length(sub_ranges) > 1
                Base.Threads.@threads :static for si in 2:length(sub_ranges)
                    sr = sub_ranges[si]
                    vs = Misfit.evaluate_pipeline(
                        spec.expr,
                        call -> resolve_dsl_call(spec, call, sr, chunk_raw, chunk_freq_idx),
                    )
                    sub_nf[si] = write_sub_result!(dst, sr, vs, spec.name)
                end
            end
            spec.nonfinite_count += sum(sub_nf)
            spec.total_count += length(dst)
            chunk_misfits[spec.name] = dst
        end

        # Level 2 non-DSL composers
        for spec in level2_order
            base_misfits = Matrix{Float64}[chunk_misfits[b] for b in spec.bases]
            base_sidx = Vector{Int32}[get(misfit_station_idx, b, Int32[]) for b in spec.bases]
            res = COMPOSERS[spec.op](base_misfits, base_sidx, (N_stations = N_stations,))
            mat = res[spec.out]
            chunk_misfits[spec.name] = mat isa Matrix{Float64} ? mat : Matrix{Float64}(mat)
        end
        t_c1 = time_ns()
        _t_eval_ms[] += (t_c1 - t_c0) / 1.0e6

        Aggregate.hierarchical_sum_chunk!(hbuf, hplan, chunk_misfits, chunk_len)
        global_t1 = global_t0 + chunk_len - 1
        @inbounds for j in 1:chunk_len
            total[global_t0 + j - 1] = hbuf.total[j]
        end

        if !initialized_outputs[]
            init_outputs!(chunk_misfits)
        end
        update_topk!(topk_ref[], global_t0, chunk_len, hbuf, chunk_misfits, chunk_raw)
        t_c2 = time_ns()
        _t_agg_ms[] += (t_c2 - t_c1) / 1.0e6

        if save_level == "full"
            for m in eval_names
                full_misfit_dsets[m][:, global_t0:global_t1] = chunk_misfits[m]
            end
            full_ch_dsets["phase_sum"][:, global_t0:global_t1] =
                view(hbuf.channel_phase_sum, :, 1:chunk_len)
            full_ch_dsets["direct_sum"][:, global_t0:global_t1] =
                view(hbuf.channel_direct_sum, :, 1:chunk_len)
            full_ch_dsets["total"][:, global_t0:global_t1] =
                view(hbuf.channel_total, :, 1:chunk_len)
            full_st_dsets["channel_sum"][:, global_t0:global_t1] =
                view(hbuf.station_channel_sum, :, 1:chunk_len)
            full_st_dsets["direct_sum"][:, global_t0:global_t1] =
                view(hbuf.station_direct_sum, :, 1:chunk_len)
            full_st_dsets["total"][:, global_t0:global_t1] =
                view(hbuf.station_total, :, 1:chunk_len)
            _t_write_ms[] += (time_ns() - t_c2) / 1.0e6
        end
        return nothing
    end

    # === 3. Outer chunked loop (FMSTRM01 pipe or HDF5 reads) ===
    chunk_raw = Dict{Tuple{String, String}, AbstractMatrix}()
    if stream_hdr !== nothing
        n_mt_int = Int(stream_hdr.n_mt)
        # Pre-allocate reusable per-combo buffers for ALL streamed groups so unused
        # groups are still drained cleanly when --modules selects a subset.
        stream_bufs = Dict{Tuple{String, String}, Matrix}()
        for g in stream_hdr.groups
            stream_bufs[(g.key, "cc_max")] = Matrix{Float32}(undef, n_mt_int, g.n_phases)
            lag_t = g.lag_type == 0x01 ? Int8 : (g.lag_type == 0x02 ? Int16 : Int32)
            stream_bufs[(g.key, "best_lag")] = Matrix{lag_t}(undef, n_mt_int, g.n_phases)
            if stream_hdr.need_psr
                stream_bufs[(g.key, "syn_energy")] = Matrix{Float64}(undef, n_mt_int, g.n_phases)
            end
            if stream_hdr.need_waveform_scale
                stream_bufs[(g.key, "amp_scale")] = Matrix{Float64}(undef, n_mt_int, g.n_phases)
                stream_bufs[(g.key, "sign_scale")] = Matrix{Int8}(undef, n_mt_int, g.n_phases)
            end
        end

        for ci in 0:(Int(stream_hdr.n_combos) - 1)
            tag = _stream_read_exact(stdin, UInt32, "combo[$ci] tag")
            tag == _STREAM_COMBO_TAG ||
                error("assess: invalid FMSTRM01 frame tag $(string(tag; base = 16)) at combo $ci")
            cidx = _stream_read_exact(stdin, UInt32, "combo[$ci] index")
            cidx == UInt32(ci) || error("assess: FMSTRM01 combo index mismatch ($cidx != $ci)")
            trial_offset = _stream_read_exact(stdin, UInt64, "combo[$ci] trial_offset")
            trial_count = _stream_read_exact(stdin, UInt64, "combo[$ci] trial_count")
            expected_offset = UInt64(ci) * stream_hdr.n_mt
            trial_offset == expected_offset || error(
                "assess: FMSTRM01 combo[$ci] trial_offset mismatch ($trial_offset != $expected_offset)",
            )
            trial_count == stream_hdr.n_mt || error(
                "assess: FMSTRM01 combo[$ci] trial_count mismatch ($trial_count != $(stream_hdr.n_mt))",
            )

            for g in stream_hdr.groups
                _stream_read_exact!(stdin, stream_bufs[(g.key, "cc_max")], "$(g.key)/cc_max")
                _stream_read_exact!(stdin, stream_bufs[(g.key, "best_lag")], "$(g.key)/best_lag")
                if stream_hdr.need_psr
                    _stream_read_exact!(
                        stdin,
                        stream_bufs[(g.key, "syn_energy")],
                        "$(g.key)/syn_energy",
                    )
                end
                if stream_hdr.need_waveform_scale
                    _stream_read_exact!(
                        stdin,
                        stream_bufs[(g.key, "amp_scale")],
                        "$(g.key)/amp_scale",
                    )
                    _stream_read_exact!(
                        stdin,
                        stream_bufs[(g.key, "sign_scale")],
                        "$(g.key)/sign_scale",
                    )
                end
            end

            for s0 in 1:max_chunk:n_mt_int
                s1 = min(s0 + max_chunk - 1, n_mt_int)
                for kf in required_fields
                    chunk_raw[kf] = @view(stream_bufs[kf][s0:s1, :])
                end
                process_chunk!(Int(trial_offset) + s0, s1 - s0 + 1, chunk_raw)
            end
        end

        end_tag = _stream_read_exact(stdin, UInt32, "end sentinel tag")
        end_tag == _STREAM_END_TAG ||
            error("assess: invalid FMSTRM01 end tag $(string(end_tag; base = 16))")
        reserved = _stream_read_exact(stdin, UInt32, "end sentinel reserved")
        reserved == UInt32(0) || error("assess: non-zero FMSTRM01 end reserved field ($reserved)")
        total_sent = _stream_read_exact(stdin, UInt64, "end sentinel total_trials_sent")
        total_sent == UInt64(N_trials) ||
            error("assess: FMSTRM01 total_trials_sent ($total_sent) != N_trials ($N_trials)")
    else
        for t0 in 1:max_chunk:N_trials
            t1 = min(t0 + max_chunk - 1, N_trials)
            for (kf, dset) in inter_dsets
                chunk_raw[kf] = dset[t0:t1, :]
            end
            process_chunk!(t0, t1 - t0 + 1, chunk_raw)
        end
    end

    # === 4. Post-loop DSL non-finite checks & Top-K finalize ===
    for spec in dsl_specs
        if spec.nonfinite_count > 0
            spec.nonfinite_count == spec.total_count &&
                error("assess: objective $(spec.name) produced only non-finite values")
            @warn "assess: objective $(spec.name) produced $(spec.nonfinite_count) non-finite values (skipped in hierarchical sum)"
        end
    end
    topk = finalize_topk!(topk_ref[])

    # === 5. Atomically write assess_N.h5 ===
    t_w0 = time_ns()
    function write_summary_groups!(f::HDF5.File)
        meta_grp = create_group(f, "meta")
        write(meta_grp, "iteration", Int32(iteration))
        write(meta_grp, "N_trials", Int64(N_trials))
        write(meta_grp, "save_level", save_level)
        write(meta_grp, "top_k", Int32(topk.count))
        write(meta_grp, "modules", eval_names)

        idx_grp = create_group(f, "misfit_index")
        for m_name in sort(collect(keys(misfit_channel_id)))
            mg = create_group(idx_grp, m_name)
            write(mg, "channel_id", misfit_channel_id[m_name])
            write(mg, "station_idx", misfit_station_idx[m_name])
            write(mg, "level", string(misfit_levels[m_name]))
        end

        agg_grp = haskey(f, "aggregate") ? f["aggregate"] : create_group(f, "aggregate")
        ch_grp = haskey(agg_grp, "channel") ? agg_grp["channel"] : create_group(agg_grp, "channel")
        write(ch_grp, "channel_id", hplan.channel_id)
        write(ch_grp, "station_idx", hplan.channel_station_idx)
        write(agg_grp, "total", total)

        tk_grp = create_group(f, "top_k")
        write(tk_grp, "trial_idx", topk.trial_idx)
        write(tk_grp, "total", topk.total)
        write(tk_grp, "station_total", topk.station_total)
        tk_mis_grp = create_group(tk_grp, "misfits")
        for m in eval_names
            write(tk_mis_grp, m, topk.misfits[m])
        end
        tk_int_grp = create_group(tk_grp, "intermediates")
        for key in active_xcorr_keys
            cc_mat, lag_mat = topk.intermediates[key]
            kg = create_group(tk_int_grp, key)
            write(kg, "cc_max", cc_mat)
            write(kg, "best_lag", lag_mat)
        end
        return nothing
    end

    if save_level == "full"
        write_summary_groups!(_out_h5[])
        close(_out_h5[])
        _out_h5[] = nothing
        mv(_local_tmp_path[], abspath(assess_path); force = true)
        _local_tmp_path[] = ""
    else
        IO.atomic_h5write(assess_path) do f
            write_summary_groups!(f)
        end
    end
    _t_write_ms[] += (time_ns() - t_w0) / 1.0e6

    _summary_eval_names[] = eval_names
    _summary_rows[] = chunk_rows_ref[]
    _summary_topk[] = topk.count
    _summary_chunk[] = max_chunk
catch
    if _out_h5[] !== nothing
        close(_out_h5[])
        _out_h5[] = nothing
    end
    if !isempty(_local_tmp_path[]) && isfile(_local_tmp_path[])
        rm(_local_tmp_path[]; force = true)
    end
    rethrow()
finally
    inter_h5 !== nothing && close(inter_h5)
    close(db_h5)
end

total_ms = (time_ns() - t_start) / 1.0e6
@info "assess: wrote $(length(_summary_eval_names[])) modules (save_level=$save_level, top_k=$(_summary_topk[]), chunk=$(_summary_chunk[])) to $assess_path"
for m_name in _summary_eval_names[]
    lvl = haskey(misfit_channel_id, m_name) ? "channel" : "station"
    @info "  $m_name : level=$lvl, rows=$(_summary_rows[][m_name])"
end
@info "assess: timing ms: total=$(round(total_ms; digits = 1)) eval=$(round(_t_eval_ms[]; digits = 1)) aggregate=$(round(_t_agg_ms[]; digits = 1)) write=$(round(_t_write_ms[]; digits = 1)) threads=$(Threads.nthreads())"

# Convergence decision: write $RUN_DIR/.decision.txt for driver.sh.
# An empty file means convergence; multi-iteration refinement is not active yet.
if !isempty(run_dir)
    decision_path = joinpath(run_dir, ".decision.txt")
    write(decision_path, "")
    @info "assess: converged — wrote empty decision for driver"
end
