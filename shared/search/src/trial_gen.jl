# Search-space axis and virtual /plan trial decoding.
# Cartesian nesting (outermost -> innermost):
#   location -> freq -> duration -> strike -> dip -> rake -> iso -> clvd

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

# Virtual plan construction and O(1) mixed-radix decoding

_nonempty_axis(v::Vector{Int32})::Vector{Int32} = isempty(v) ? Int32[1] : copy(v)

"""Build an `IO.Plan` from a `Strategy`, defaulting any empty axis to `Int32[1]`."""
function plan_from_strategy(strategy::H5IO.Strategy)::H5IO.Plan
    return H5IO.Plan(
        _nonempty_axis(strategy.strike_indices),
        _nonempty_axis(strategy.dip_indices),
        _nonempty_axis(strategy.rake_indices),
        _nonempty_axis(strategy.iso_indices),
        _nonempty_axis(strategy.clvd_indices),
        _nonempty_axis(strategy.location_indices),
        _nonempty_axis(strategy.freq_indices),
        _nonempty_axis(strategy.duration_indices),
        strategy.iteration,
    )
end

"""Return the number of moment-tensor grid points per `(location, freq, duration)` combo."""
function plan_n_mt(p::H5IO.Plan)::Int64
    n = Base.Checked.checked_mul(Int64(length(p.strike_indices)), Int64(length(p.dip_indices)))
    n = Base.Checked.checked_mul(n, Int64(length(p.rake_indices)))
    n = Base.Checked.checked_mul(n, Int64(length(p.iso_indices)))
    return Base.Checked.checked_mul(n, Int64(length(p.clvd_indices)))
end

"""Return the number of `(location, freq, duration)` combos in `p`."""
function plan_n_combos(p::H5IO.Plan)::Int64
    n = Base.Checked.checked_mul(Int64(length(p.location_indices)), Int64(length(p.freq_indices)))
    return Base.Checked.checked_mul(n, Int64(length(p.duration_indices)))
end

"""Return total virtual trial count in `p` (`plan_n_combos(p) * plan_n_mt(p)`)."""
function plan_n_trials(p::H5IO.Plan)::Int64
    return Base.Checked.checked_mul(plan_n_combos(p), plan_n_mt(p))
end

"""Decode 1-based `combo_idx` in `location -> freq -> duration` order to global indices."""
@inline function decode_combo(p::H5IO.Plan, combo_idx::Integer)
    n_freq = Int64(length(p.freq_indices))
    n_dur = Int64(length(p.duration_indices))
    n_combos = Base.Checked.checked_mul(
        Base.Checked.checked_mul(Int64(length(p.location_indices)), n_freq),
        n_dur,
    )
    c = Int64(combo_idx)
    1 <= c <= n_combos || throw(BoundsError("combo index $c out of range 1:$n_combos"))
    c0 = c - Int64(1)
    du0 = c0 % n_dur
    c0 ÷= n_dur
    f0 = c0 % n_freq
    l0 = c0 ÷ n_freq
    return @inbounds (
        location_idx = p.location_indices[l0 + 1],
        freq_idx = p.freq_indices[f0 + 1],
        duration_idx = p.duration_indices[du0 + 1],
    )
end

"""Fast O(1) decode of the global `freq_idx` for 1-based trial index `t`."""
@inline function decode_freq_idx(p::H5IO.Plan, t::Integer)::Int32
    n_mt = plan_n_mt(p)
    n_freq = Int64(length(p.freq_indices))
    n_dur = Int64(length(p.duration_indices))
    n_trials = plan_n_trials(p)
    ti = Int64(t)
    1 <= ti <= n_trials || throw(BoundsError("trial index $ti out of range 1:$n_trials"))
    combo0 = (ti - Int64(1)) ÷ n_mt
    fi0 = (combo0 ÷ n_dur) % n_freq
    return @inbounds p.freq_indices[fi0 + 1]
end

"""Decode 1-based trial index `t` into all 8 global 1-based `/paraspace` indices."""
@inline function decode_trial(p::H5IO.Plan, t::Integer)
    n_s = Int64(length(p.strike_indices))
    n_d = Int64(length(p.dip_indices))
    n_r = Int64(length(p.rake_indices))
    n_i = Int64(length(p.iso_indices))
    n_c = Int64(length(p.clvd_indices))
    n_f = Int64(length(p.freq_indices))
    n_du = Int64(length(p.duration_indices))
    n_mt = plan_n_mt(p)
    n_trials = plan_n_trials(p)
    ti = Int64(t)
    1 <= ti <= n_trials || throw(BoundsError("trial index $ti out of range 1:$n_trials"))

    idx0 = ti - Int64(1)
    mt0 = idx0 % n_mt
    combo0 = idx0 ÷ n_mt

    ci0 = mt0 % n_c
    mt0 ÷= n_c
    ii0 = mt0 % n_i
    mt0 ÷= n_i
    ri0 = mt0 % n_r
    mt0 ÷= n_r
    di0 = mt0 % n_d
    si0 = mt0 ÷ n_d

    dui0 = combo0 % n_du
    combo0 ÷= n_du
    fi0 = combo0 % n_f
    li0 = combo0 ÷ n_f

    return @inbounds (
        strike_idx = p.strike_indices[si0 + 1],
        dip_idx = p.dip_indices[di0 + 1],
        rake_idx = p.rake_indices[ri0 + 1],
        iso_idx = p.iso_indices[ii0 + 1],
        clvd_idx = p.clvd_indices[ci0 + 1],
        location_idx = p.location_indices[li0 + 1],
        freq_idx = p.freq_indices[fi0 + 1],
        duration_idx = p.duration_indices[dui0 + 1],
    )
end
