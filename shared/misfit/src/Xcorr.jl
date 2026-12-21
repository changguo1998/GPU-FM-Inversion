# XCorr misfit plugin (template), included inside Config.{name}.
# Instantiated per phase via `Config.use_misfit!(:XcorrP, from = :Xcorr)`.
#
# Config stubs (user must override):
#   trim()            - time window [pre, post] period counts vs arrival
#   max_lag_periods() - max cross-correlation lag in period counts
#   filter_order()    - Butterworth filter order (Layer 0 bandpass)
#   band_low()/band_high() - freq-band indices into /paraspace/frequency

# ── Output-field constants (used for completion and registration validation). ──
const CC_MAX = :cc_max
const BEST_LAG = :best_lag

# ── Operator metadata ──
outputs() = [CC_MAX, BEST_LAG]

export trim, max_lag_periods, filter_order, outputs
export preprocess, process, is_freq_dependent, band_low, band_high


is_freq_dependent() = true
# -- Config namespace (user must override) --

function trim()::Vector{Float64}
    error("Xcorr.trim(): not implemented - return [-pre_periods, post_periods]  (e.g. [-2.0, 5.0])")
end

function max_lag_periods()::Float64
    error("Xcorr.max_lag_periods(): not implemented - return Float64 period count (e.g. 3.0)")
end

function filter_order()::Int
    error("Xcorr.filter_order(): not implemented - return Int  (e.g. 4)")
end

function band_low()::Vector{Int32}
    error("Xcorr.band_low(): not implemented - return Vector{Int32} of freq-band low indices")
end

function band_high()::Vector{Int32}
    error("Xcorr.band_high(): not implemented - return Vector{Int32} of freq-band high indices")
end

# -- Preprocessing --

const _Signal =
    Base.require(Base.PkgId(Base.UUID("c2443ae3-2a13-43e4-b75e-3c3d3ad453ec"), "Signal"))
const _IO = Base.require(Base.PkgId(Base.UUID("4a4c5d4c-b010-4bf7-8ff7-4f9ab209ee1d"), "IO"))

"""
    preprocess(gf_full, obs_win, dt, arrival_sample, pre_periods, post_periods,
               band_high, max_lag_periods) -> (obs_norm2, synamp_lag, dog_lag)

Per-lag reductions; obs_win fixed trimmed window, gf_full full GF [N_full, 6].
- synamp_lag[l] = gf_full[win-l]'gf_full[win-l]   (6x6)
- dog_lag[l] = obs_win'gf_full[win-l]              (6-vector)
- obs_norm2 = obs_win'obs_win
"""
function preprocess(
    gf_full::Matrix{Float64},
    obs_win::Vector{Float64},
    dt::Float64,
    arrival_sample::Int,
    pre_periods::Float64,
    post_periods::Float64,
    band_high::Float64,
    max_lag_periods::Float64,
)
    pre_sec = pre_periods / band_high
    post_sec = post_periods / band_high
    pre_n = max(1, round(Int, pre_sec / dt))
    post_n = max(1, round(Int, post_sec / dt))
    nt_win = pre_n + post_n + 1
    max_lag_sec = max_lag_periods / band_high
    max_lag_n = min(round(Int, max_lag_sec / dt), (nt_win - 1) ÷ 2)
    L = 2 * max_lag_n + 1

    obs_norm2 = sum(abs2, obs_win)
    synamp_lag = zeros(Float64, 6, 6, L)
    dog_lag = zeros(Float64, 6, L)

    # window in full-gf coordinates: [arrival-pre_n, arrival+post_n]
    w_start = arrival_sample - pre_n
    for (li, lag) in enumerate((-max_lag_n):max_lag_n)
        s = w_start - lag                     # syn full window start
        e = s + nt_win - 1
        if s < 1 || e > size(gf_full, 1)
            continue                          # lag out of range, leave zeros
        end
        gf_sub = gf_full[s:e, :]
        synamp_lag[:, :, li] = gf_sub' * gf_sub
        dog_lag[:, li] = gf_sub' * obs_win
    end
    return obs_norm2, synamp_lag, dog_lag
end

"""
    process(phases_pt, ptype, stations, picks, station_to_idx,
            prepro_obs, prepro_gf, location_indices, band_high, freq_idx, pf)

Batch XCorr preprocessing for one phase type / frequency band from Layer 0
waveforms. Returns a Dict mirroring the HDF5 schema: "channel_id",
"station_idx", "obs", "synamp_lag", "dot_obs_gf_lag".
"""
function process(
    phases_pt::Vector{Tuple{String, Int}},
    ptype::String,
    stations::Vector{_IO.StationInfo},
    picks::Vector{_IO.PhasePick},
    station_to_idx::Dict{String, Int},
    prepro_obs::Dict{String, Vector{Float64}},
    prepro_gf::Dict,  # Dict{Int, Dict{String, Matrix{Float64}}}
    location_indices::Vector{Int},
    band_high::Float64,
    freq_idx::Int,
    pf::Dict{String, Symbol},
)
    trim_win = trim()
    pre_periods = abs(trim_win[1])
    post_periods = abs(trim_win[2])
    max_lag_p = max_lag_periods()

    # Pass 1: collect valid entries, determine L
    obs_win_list = Vector{Vector{Float64}}()
    obs_n2_list = Float64[]
    dog_lag_list = Vector{Matrix{Float64}}()
    synamp_lag_lists = Dict{Int, Vector{Array{Float64, 3}}}(
        loc_idx => Vector{Array{Float64, 3}}() for loc_idx in location_indices
    )

    # Debug: trimmed GF at lag=0
    gf_trim_lists = Dict{Int, Vector{Matrix{Float64}}}(
        loc_idx => Vector{Matrix{Float64}}() for loc_idx in location_indices
    )
    ch_vec = String[]
    sta_vec = Int32[]

    for (pid, si) in phases_pt
        s = stations[si]
        dt = s.dt
        pick = picks[station_to_idx[s.id]]
        ch_id = "$(s.network).$(s.station).$(s.channel)"
        obs_full = get(prepro_obs, ch_id, nothing)
        obs_full === nothing && continue
        n_samples = length(obs_full)

        begin_unix = _IO.parse_time_iso(s.begin_time)
        pick_time = _IO.parse_time_iso(getfield(pick, pf[ptype]))
        arrival_sample = if isnan(begin_unix) || isnan(pick_time)
            n_samples ÷ 2
        else
            clamp(round(Int, (pick_time - begin_unix) / dt) + 1, 1, n_samples)
        end

        # obs fixed window
        pre_n = max(1, round(Int, pre_periods / band_high / dt))
        post_n = max(1, round(Int, post_periods / band_high / dt))
        nt_win = pre_n + post_n + 1
        start_idx = max(1, arrival_sample - pre_n)
        end_idx = min(n_samples, arrival_sample + post_n)
        if end_idx - start_idx + 1 < nt_win
            continue                      # window clamped, skip entry
        end
        obs_win = obs_full[start_idx:end_idx]

        # gf full per location
        gf_per_loc = Dict{Int, Matrix{Float64}}()
        all_gf_ok = true
        for loc_idx in location_indices
            gf_full = get(prepro_gf[loc_idx], ch_id, nothing)
            if gf_full === nothing
                all_gf_ok = false
                break
            end
            gf_per_loc[loc_idx] = gf_full
        end
        !all_gf_ok && continue

        # per-lag reductions at first location (determines L)
        first_loc = location_indices[1]
        obs_n2, synamp_lag0, dog_lag0 = preprocess(
            gf_per_loc[first_loc],
            obs_win,
            dt,
            arrival_sample,
            pre_periods,
            post_periods,
            band_high,
            max_lag_p,
        )
        push!(obs_win_list, obs_win)
        push!(obs_n2_list, obs_n2)
        push!(dog_lag_list, dog_lag0)
        push!(synamp_lag_lists[first_loc], synamp_lag0)
        push!(ch_vec, ch_id)
        push!(sta_vec, Int32(si))
        gf0 = gf_per_loc[first_loc][start_idx:end_idx, :]
        push!(gf_trim_lists[first_loc], gf0)

        for loc_idx in location_indices[2:end]
            _, synamp_lag_l, _ = preprocess(
                gf_per_loc[loc_idx],
                obs_win,
                dt,
                arrival_sample,
                pre_periods,
                post_periods,
                band_high,
                max_lag_p,
            )
            push!(synamp_lag_lists[loc_idx], synamp_lag_l)
            gf_l = gf_per_loc[loc_idx][start_idx:end_idx, :]
            push!(gf_trim_lists[loc_idx], gf_l)
        end
    end

    n_entries = length(ch_vec)
    if n_entries == 0
        return Dict(
            "channel_id" => String[],
            "station_idx" => Int32[],
            "obs" =>
                Dict(freq_idx => Dict("obs" => zeros(Float64, 0, 0), "obs_norm2" => Float64[])),
            "synamp_lag" => Dict(
                loc_idx => Dict(freq_idx => zeros(Float64, 0, 6, 6, 0)) for
                loc_idx in location_indices
            ),
            "dot_obs_gf_lag" => Dict(freq_idx => zeros(Float64, 0, 6, 0)),
            "gf" => Dict(
                loc_idx => Dict(freq_idx => Dict("gf" => zeros(Float64, 0, 6, 0))) for
                loc_idx in location_indices
            ),
        )
    end

    L = size(synamp_lag_lists[location_indices[1]][1], 3)
    nt_win = length(obs_win_list[1])

    # Pass 2: pre-allocate and fill
    obs_mat = zeros(Float64, n_entries, nt_win)
    obs_n2_vec = zeros(Float64, n_entries)
    dog_lag_arr = zeros(Float64, n_entries, 6, L)
    synamp_lag_arr = Dict{Int, Array{Float64, 4}}()
    for loc_idx in location_indices
        synamp_lag_arr[loc_idx] = zeros(Float64, n_entries, 6, 6, L)
    end
    gf_trim_arr = Dict{Int, Array{Float64, 3}}()
    for loc_idx in location_indices
        gf_trim_arr[loc_idx] = zeros(Float64, n_entries, 6, nt_win)
    end

    for i in 1:n_entries
        obs_mat[i, :] = obs_win_list[i]
        obs_n2_vec[i] = obs_n2_list[i]
        dog_lag_arr[i, :, :] = dog_lag_list[i]
        for loc_idx in location_indices
            synamp_lag_arr[loc_idx][i, :, :, :] = synamp_lag_lists[loc_idx][i]
            gf_trim_arr[loc_idx][i, :, :] = gf_trim_lists[loc_idx][i]'
        end
    end

    return Dict(
        "channel_id" => ch_vec,
        "station_idx" => sta_vec,
        "obs" => Dict(freq_idx => Dict("obs" => obs_mat, "obs_norm2" => obs_n2_vec)),
        "synamp_lag" => Dict(
            loc_idx => Dict(freq_idx => synamp_lag_arr[loc_idx]) for loc_idx in location_indices
        ),
        "dot_obs_gf_lag" => Dict(freq_idx => dog_lag_arr),
        "gf" => Dict(
            loc_idx => Dict(freq_idx => Dict("gf" => gf_trim_arr[loc_idx])) for
            loc_idx in location_indices
        ),
    )
end
