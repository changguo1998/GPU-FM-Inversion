# Budget-constrained search planning

"""Selected global parameter indices for one search batch."""
struct SearchPlan
    strike_indices::Vector{Int32}
    dip_indices::Vector{Int32}
    rake_indices::Vector{Int32}
    iso_indices::Vector{Int32}
    clvd_indices::Vector{Int32}
    location_indices::Vector{Int32}
    freq_indices::Vector{Int32}
    duration_indices::Vector{Int32}
    levels::NTuple{8, Int32}
end

function _initial_positions(n::Int, periodic::Bool)::Vector{Int32}
    n <= 1 && return Int32[1]
    if periodic
        return Int32[1, div(n, 2) + 1]
    end
    return Int32[1, n]
end

function _refine_positions(indices::Vector{Int32}, n::Int, periodic::Bool)::Vector{Int32}
    n <= 1 && return Int32[1]
    refined = copy(indices)
    for i in 1:(length(indices) - 1)
        gap = Int(indices[i + 1] - indices[i])
        gap > 1 && push!(refined, indices[i] + div(gap, 2))
    end
    if periodic
        gap = Int(indices[1]) + n - Int(indices[end])
        if gap > 1
            midpoint = mod1(Int(indices[end]) + div(gap, 2), n)
            push!(refined, Int32(midpoint))
        end
    end
    sort!(unique!(refined))
    return refined
end

function _maximum_gap(indices::Vector{Int32}, n::Int, periodic::Bool)::Int
    n <= 1 && return 0
    gap = maximum(diff(Int.(indices)); init = 0)
    periodic && (gap = max(gap, Int(indices[1]) + n - Int(indices[end])))
    return gap
end

function _resolution(indices::Vector{Int32}, n::Int, periodic::Bool)::Float64
    denominator = periodic ? n : max(n - 1, 1)
    return _maximum_gap(indices, n, periodic) / denominator
end

function _trial_count(indices::NTuple{8, Vector{Int32}})::Int
    return prod(length.(indices))
end

function _axis_values(values::Vector{Int32}, positions::Vector{Int32})::Vector{Int32}
    isempty(values) && return Int32[1]
    return values[positions]
end

"""Return `true` when sorted `strikes` (degrees) cover the full 360° circle without a larger wrap gap."""
function is_periodic_strike(strikes::AbstractVector{<:Real})::Bool
    (length(strikes) < 2 || !issorted(strikes)) && return false
    vals = Float64.(strikes)
    span = vals[end] - vals[1]
    max_gap = maximum(diff(vals))
    wrap_gap = (vals[1] + 360.0) - vals[end]
    return span >= 180.0 - 1e-6 && max_gap <= 180.0 + 1e-6 && wrap_gap <= max_gap + 1e-6
end

"""Create a deterministic search plan whose Cartesian product does not exceed `budget`.

The planner starts from boundary samples on ordered axes and antipodal samples
on periodic strike (when `strike_periodic = true`). It greedily bisects the axis
with the largest normalized resolution improvement while the resulting trial count
fits the budget.
"""
function budgeted_plan(
    strategy::H5IO.Strategy,
    budget::Integer;
    strike_periodic::Bool = true,
)::SearchPlan
    budget > 0 || throw(ArgumentError("trial budget must be positive"))
    lengths = (
        max(length(strategy.strike_indices), 1),
        max(length(strategy.dip_indices), 1),
        max(length(strategy.rake_indices), 1),
        max(length(strategy.iso_indices), 1),
        max(length(strategy.clvd_indices), 1),
        max(length(strategy.location_indices), 1),
        max(length(strategy.freq_indices), 1),
        max(length(strategy.duration_indices), 1),
    )
    periodic = (strike_periodic, false, false, false, false, false, false, false)
    positions = ntuple(i -> _initial_positions(lengths[i], periodic[i]), 8)
    levels = ntuple(_ -> Int32(0), 8)
    minimum_trials = _trial_count(positions)
    budget < minimum_trials && throw(
        ArgumentError("trial budget $budget is below minimum coarse sample count $minimum_trials"),
    )

    while true
        best_axis = 0
        best_positions = positions
        best_gain = 0.0
        best_count = typemax(Int)
        for axis in 1:8
            candidate_axis = _refine_positions(positions[axis], lengths[axis], periodic[axis])
            length(candidate_axis) == length(positions[axis]) && continue
            candidate = ntuple(i -> i == axis ? candidate_axis : positions[i], 8)
            candidate_count = _trial_count(candidate)
            candidate_count > budget && continue
            gain =
                _resolution(positions[axis], lengths[axis], periodic[axis]) -
                _resolution(candidate_axis, lengths[axis], periodic[axis])
            if gain > best_gain || (gain == best_gain && candidate_count < best_count)
                best_axis = axis
                best_positions = candidate
                best_gain = gain
                best_count = candidate_count
            end
        end
        best_axis == 0 && break
        positions = best_positions
        levels = ntuple(i -> i == best_axis ? levels[i] + Int32(1) : levels[i], 8)
    end

    return SearchPlan(
        _axis_values(strategy.strike_indices, positions[1]),
        _axis_values(strategy.dip_indices, positions[2]),
        _axis_values(strategy.rake_indices, positions[3]),
        _axis_values(strategy.iso_indices, positions[4]),
        _axis_values(strategy.clvd_indices, positions[5]),
        _axis_values(strategy.location_indices, positions[6]),
        _axis_values(strategy.freq_indices, positions[7]),
        _axis_values(strategy.duration_indices, positions[8]),
        levels,
    )
end

"""Convert a `SearchPlan` into an immutable `IO.Plan` ready for `write_plan`."""
function to_io_plan(plan::SearchPlan, iteration::Integer = 0)::H5IO.Plan
    return H5IO.Plan(
        copy(plan.strike_indices),
        copy(plan.dip_indices),
        copy(plan.rake_indices),
        copy(plan.iso_indices),
        copy(plan.clvd_indices),
        copy(plan.location_indices),
        copy(plan.freq_indices),
        copy(plan.duration_indices),
        Int32(iteration),
    )
end
