# Search-space axis and trial generation

"""default_grid() -> NamedTuple (see IO.DEFAULT_GRID)

Default 5° search grid over the full parameter space (single source of truth:
`H5IO.DEFAULT_GRID`): strike 0:5:355 (72), dip 0:5:90 (19), rake -90:5:90 (37).
"""
default_grid() = H5IO.DEFAULT_GRID



# Axis expansion helper

"""expand_axis(var0, dvar, n) -> Vector{Float64}; expands one grid axis to
`n` values `var0 + i*dvar` for i = 0:n-1 (`[var0]` when n <= 0)."""
function expand_axis(var0::Float64, dvar::Float64, n::Int32)::Vector{Float64}
    if n <= 0
        return [var0]
    end
    return [var0 + Float64(i) * dvar for i in 0:(n - 1)]
end

# Main function

"""generate_trials(strategy) -> H5IO.TrialSet

Cartesian product of varying axes — location → freq → duration → strike → dip → rake → iso → clvd.
Discrete parameters use the strategy's index subsets. Trials carry index-only fields
(1-based into `/paraspace`); physical values resolved on forward/output.
"""
function generate_trials(strategy::H5IO.Strategy)::H5IO.TrialSet
    # All 8 axes use strategy's 1-based global index subsets
    strike_idxs = isempty(strategy.strike_indices) ? Int32[1] : strategy.strike_indices
    dip_idxs = isempty(strategy.dip_indices) ? Int32[1] : strategy.dip_indices
    rake_idxs = isempty(strategy.rake_indices) ? Int32[1] : strategy.rake_indices

    iso_idxs = isempty(strategy.iso_indices) ? Int32[1] : strategy.iso_indices
    clvd_idxs = isempty(strategy.clvd_indices) ? Int32[1] : strategy.clvd_indices
    location_idxs = isempty(strategy.location_indices) ? Int32[1] : strategy.location_indices
    freq_idxs = isempty(strategy.freq_indices) ? Int32[1] : strategy.freq_indices
    duration_idxs = isempty(strategy.duration_indices) ? Int32[1] : strategy.duration_indices

    return _generate_trials(
        strike_idxs,
        dip_idxs,
        rake_idxs,
        iso_idxs,
        clvd_idxs,
        location_idxs,
        freq_idxs,
        duration_idxs,
    )
end

function _generate_trials(
    strike_idxs::Vector{Int32},
    dip_idxs::Vector{Int32},
    rake_idxs::Vector{Int32},
    iso_idxs::Vector{Int32},
    clvd_idxs::Vector{Int32},
    location_idxs::Vector{Int32},
    freq_idxs::Vector{Int32},
    duration_idxs::Vector{Int32},
)::H5IO.TrialSet
    n_strikes = length(strike_idxs)
    n_dips = length(dip_idxs)
    n_rakes = length(rake_idxs)
    n_isos = length(iso_idxs)
    n_clvds = length(clvd_idxs)
    n_locations = length(location_idxs)
    n_freqs = length(freq_idxs)
    n_durations = length(duration_idxs)

    n_trials = n_strikes * n_dips * n_rakes * n_isos * n_clvds * n_locations * n_freqs * n_durations

    strikes_out = Vector{Int32}(undef, n_trials)
    dips_out = Vector{Int32}(undef, n_trials)
    rakes_out = Vector{Int32}(undef, n_trials)
    iso_idx_out = Vector{Int32}(undef, n_trials)
    clvd_idx_out = Vector{Int32}(undef, n_trials)
    location_idx_out = Vector{Int32}(undef, n_trials)
    freq_idx_out = Vector{Int32}(undef, n_trials)
    duration_idx_out = Vector{Int32}(undef, n_trials)

    idx = 1
    for lidx in location_idxs
        for fidx in freq_idxs
            for duidx in duration_idxs
                for s in strike_idxs
                    for d in dip_idxs
                        for r in rake_idxs
                            for iidx in iso_idxs
                                for cidx in clvd_idxs
                                    strikes_out[idx] = s
                                    dips_out[idx] = d
                                    rakes_out[idx] = r
                                    iso_idx_out[idx] = iidx
                                    clvd_idx_out[idx] = cidx
                                    location_idx_out[idx] = lidx
                                    freq_idx_out[idx] = fidx
                                    duration_idx_out[idx] = duidx
                                    idx += 1
                                end
                            end
                        end
                    end
                end
            end
        end
    end

    return H5IO.TrialSet(
        strikes_out,
        dips_out,
        rakes_out,
        iso_idx_out,
        clvd_idx_out,
        location_idx_out,
        freq_idx_out,
        duration_idx_out,
    )
end
