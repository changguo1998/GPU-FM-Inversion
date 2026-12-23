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
    process(phases_pt, ptype, stations, picks, station_to_idx,
            prepro_obs, prepro_gf, location_indices, band_high, freq_idx, pf;
            max_sigma = 0.0)

Batch XCorr preprocessing for one phase type / frequency band from Layer 0
waveforms. Retains `±round(Int, 3*max_sigma/dt)` padding on each side of the
trimmed GF window (zero-padded outside waveform bounds) so forward/output can
apply Gaussian STF convolution on the fly without duration duplication.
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
    pf::Dict{String, Symbol};
    max_sigma::Float64 = 0.0,
)
    trim_win = trim()
    pre_periods = abs(trim_win[1])
    post_periods = abs(trim_win[2])
    max_sigma >= 0.0 || error("Xcorr.process: max_sigma must be non-negative, got $max_sigma")

    obs_win_list = Vector{Vector{Float64}}()
    obs_n2_list = Float64[]
    gf_pad_lists = Dict{Int, Vector{Matrix{Float64}}}(
        loc_idx => Vector{Matrix{Float64}}() for loc_idx in location_indices
    )
    ch_vec = String[]
    sta_vec = Int32[]
    common_pad = -1

    for (_, si) in phases_pt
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

        # Fixed observed window
        pre_n = max(1, round(Int, pre_periods / band_high / dt))
        post_n = max(1, round(Int, post_periods / band_high / dt))
        nt_win = pre_n + post_n + 1
        start_idx = max(1, arrival_sample - pre_n)
        end_idx = min(n_samples, arrival_sample + post_n)
        if end_idx - start_idx + 1 < nt_win
            continue
        end
        obs_win = obs_full[start_idx:end_idx]

        # Ensure all locations have GF for this channel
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

        pad_n = max_sigma > 0.0 ? round(Int, 3.0 * max_sigma / dt) : 0
        if common_pad < 0
            common_pad = pad_n
        elseif common_pad != pad_n
            error("Xcorr.process: inconsistent stf_pad ($pad_n vs $common_pad) for $ch_id")
        end

        nt_pad = nt_win + 2 * pad_n
        src_start = start_idx - pad_n
        push!(obs_win_list, obs_win)
        push!(obs_n2_list, sum(abs2, obs_win))
        push!(ch_vec, ch_id)
        push!(sta_vec, Int32(si))

        for loc_idx in location_indices
            gf_full = gf_per_loc[loc_idx]
            n_gf = size(gf_full, 1)
            gf_pad = zeros(Float64, nt_pad, 6)
            src_lo = max(1, src_start)
            src_hi = min(n_gf, src_start + nt_pad - 1)
            if src_lo <= src_hi
                dst_lo = src_lo - src_start + 1
                dst_hi = src_hi - src_start + 1
                gf_pad[dst_lo:dst_hi, :] .= @view gf_full[src_lo:src_hi, :]
            end
            push!(gf_pad_lists[loc_idx], gf_pad)
        end
    end

    n_entries = length(ch_vec)
    pad_out = Int32(max(common_pad, 0))
    if n_entries == 0
        return Dict(
            "channel_id" => String[],
            "station_idx" => Int32[],
            "stf_pad" => pad_out,
            "obs" =>
                Dict(freq_idx => Dict("obs" => zeros(Float64, 0, 0), "obs_norm2" => Float64[])),
            "gf" => Dict(
                loc_idx => Dict(freq_idx => zeros(Float64, 0, 6, 0)) for
                loc_idx in location_indices
            ),
        )
    end

    nt_win = length(obs_win_list[1])
    nt_pad = nt_win + 2 * Int(pad_out)

    obs_mat = zeros(Float64, n_entries, nt_win)
    obs_n2_vec = zeros(Float64, n_entries)
    gf_pad_arr = Dict{Int, Array{Float64, 3}}(
        loc_idx => zeros(Float64, n_entries, 6, nt_pad) for loc_idx in location_indices
    )

    for i in 1:n_entries
        obs_mat[i, :] = obs_win_list[i]
        obs_n2_vec[i] = obs_n2_list[i]
        for loc_idx in location_indices
            gf_pad_arr[loc_idx][i, :, :] = gf_pad_lists[loc_idx][i]'
        end
    end

    return Dict(
        "channel_id" => ch_vec,
        "station_idx" => sta_vec,
        "stf_pad" => pad_out,
        "obs" => Dict(freq_idx => Dict("obs" => obs_mat, "obs_norm2" => obs_n2_vec)),
        "gf" =>
            Dict(loc_idx => Dict(freq_idx => gf_pad_arr[loc_idx]) for loc_idx in location_indices),
    )
end
