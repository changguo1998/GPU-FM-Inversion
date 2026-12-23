"""Precomputed channel/station aggregation plan reusable across streaming chunks."""
struct HierarchicalPlan{K}
    ordered_names::Vector{K}
    channel_id::Vector{String}
    channel_station_idx::Vector{Int32}
    n_channels::Int
    n_stations::Int
    phase_specs::Vector{Tuple{K, Vector{Int}, Bool}}
    direct_specs::Vector{Tuple{K, Vector{Int}, Bool}}
    station_specs::Vector{Tuple{K, Bool}}
    expected_rows::Dict{K, Int}
end

"""Reusable chunk buffers for `hierarchical_sum_chunk!`."""
struct HierarchicalBuffers
    channel_phase_sum::Matrix{Float64}
    channel_direct_sum::Matrix{Float64}
    channel_total::Matrix{Float64}
    station_channel_sum::Matrix{Float64}
    station_direct_sum::Matrix{Float64}
    station_total::Matrix{Float64}
    total::Vector{Float64}
end

"""Allocate reusable hierarchical-sum buffers for chunks up to `max_chunk` trials."""
function HierarchicalBuffers(plan::HierarchicalPlan, max_chunk::Integer)
    c = Int(max_chunk)
    c >= 1 || throw(ArgumentError("max_chunk must be >= 1"))
    return HierarchicalBuffers(
        Matrix{Float64}(undef, plan.n_channels, c),
        Matrix{Float64}(undef, plan.n_channels, c),
        Matrix{Float64}(undef, plan.n_channels, c),
        Matrix{Float64}(undef, plan.n_stations, c),
        Matrix{Float64}(undef, plan.n_stations, c),
        Matrix{Float64}(undef, plan.n_stations, c),
        Vector{Float64}(undef, c),
    )
end

function _hierarchical_sum_kernel!(
    channel_phase::Matrix{Float64},
    channel_direct::Matrix{Float64},
    channel_total::Matrix{Float64},
    station_channel::Matrix{Float64},
    station_direct::Matrix{Float64},
    station_total::Matrix{Float64},
    total::Vector{Float64},
    phase_objs::Vector{Tuple{Matrix{Float64}, Vector{Int}, Bool}},
    direct_objs::Vector{Tuple{Matrix{Float64}, Vector{Int}, Bool}},
    station_objs::Vector{Tuple{Matrix{Float64}, Bool}},
    channel_station_vec::Vector{Int32},
    n_channels::Int,
    n_stations::Int,
    n_trials::Int,
)
    Base.Threads.@threads :static for t in 1:n_trials
        @inbounds begin
            for row in 1:n_channels
                channel_phase[row, t] = 0.0
                channel_direct[row, t] = 0.0
            end
            for s in 1:n_stations
                station_channel[s, t] = 0.0
                station_direct[s, t] = 0.0
            end
            has_finite = false
            for (mat, target_rows, make_abs) in phase_objs
                for row in axes(mat, 1)
                    v = mat[row, t]
                    isfinite(v) || continue
                    has_finite = true
                    channel_phase[target_rows[row], t] += make_abs ? abs(v) : v
                end
            end
            for (mat, target_rows, make_abs) in direct_objs
                for row in axes(mat, 1)
                    v = mat[row, t]
                    isfinite(v) || continue
                    has_finite = true
                    channel_direct[target_rows[row], t] += make_abs ? abs(v) : v
                end
            end
            for (mat, make_abs) in station_objs
                for s in 1:n_stations
                    v = mat[s, t]
                    isfinite(v) || continue
                    has_finite = true
                    station_direct[s, t] += make_abs ? abs(v) : v
                end
            end
            for row in 1:n_channels
                ct = channel_phase[row, t] + channel_direct[row, t]
                channel_total[row, t] = ct
                station_channel[channel_station_vec[row], t] += ct
            end
            trial_sum = 0.0
            for s in 1:n_stations
                st = station_channel[s, t] + station_direct[s, t]
                station_total[s, t] = st
                trial_sum += st
            end
            total[t] = has_finite ? trial_sum : Inf
        end
    end
    return nothing
end

"""Build a deterministic `HierarchicalPlan` mapping module rows to channels and stations."""
function build_hierarchical_plan(
    names,
    channel_ids::AbstractDict,
    station_indices::AbstractDict,
    levels::AbstractDict,
    n_stations::Integer;
    absolute_modules = Set(),
)
    n_stations >= 0 || throw(ArgumentError("station count must be non-negative"))
    ordered_names = sort!(collect(names); by = string)
    isempty(ordered_names) && throw(ArgumentError("no objective values to aggregate"))
    K = eltype(ordered_names)

    channel_station = Dict{String, Int32}()
    for name in ordered_names
        haskey(channel_ids, name) || continue
        ids = channel_ids[name]
        indices = station_indices[name]
        length(ids) == length(indices) ||
            throw(DimensionMismatch("$name channel rows and indices differ"))
        for (channel_id, station_idx) in zip(ids, indices)
            1 <= station_idx <= n_stations ||
                throw(ArgumentError("$name station index $station_idx is out of range"))
            previous = get(channel_station, channel_id, station_idx)
            previous == station_idx ||
                throw(ArgumentError("channel $channel_id maps to multiple stations"))
            channel_station[channel_id] = station_idx
        end
    end

    ordered_channels = sort!(collect(keys(channel_station)))
    channel_row = Dict(channel_id => row for (row, channel_id) in enumerate(ordered_channels))
    channel_station_vec = Int32[channel_station[id] for id in ordered_channels]
    n_channels = length(ordered_channels)

    phase_specs = Tuple{K, Vector{Int}, Bool}[]
    direct_specs = Tuple{K, Vector{Int}, Bool}[]
    station_specs = Tuple{K, Bool}[]
    expected_rows = Dict{K, Int}()

    for name in ordered_names
        level = get(levels, name, nothing)
        make_absolute = name in absolute_modules
        if haskey(channel_ids, name)
            level in (:phase, :channel) ||
                throw(ArgumentError("$name channel-indexed level must be :phase or :channel"))
            ids = channel_ids[name]
            target_rows = Int[channel_row[id] for id in ids]
            expected_rows[name] = length(ids)
            if level == :phase
                push!(phase_specs, (name, target_rows, make_absolute))
            else
                push!(direct_specs, (name, target_rows, make_absolute))
            end
        else
            level == :station ||
                throw(ArgumentError("$name without channel indices must have :station level"))
            expected_rows[name] = Int(n_stations)
            push!(station_specs, (name, make_absolute))
        end
    end

    return HierarchicalPlan{K}(
        ordered_names,
        ordered_channels,
        channel_station_vec,
        n_channels,
        Int(n_stations),
        phase_specs,
        direct_specs,
        station_specs,
        expected_rows,
    )
end

"""Aggregate one chunk of `chunk_len` trials into reusable `HierarchicalBuffers` in place."""
function hierarchical_sum_chunk!(
    buf::HierarchicalBuffers,
    plan::HierarchicalPlan{K},
    chunk_values::AbstractDict,
    chunk_len::Integer,
) where {K}
    c = Int(chunk_len)
    1 <= c <= length(buf.total) ||
        throw(ArgumentError("chunk_len $c out of range 1:$(length(buf.total))"))

    phase_objs = Tuple{Matrix{Float64}, Vector{Int}, Bool}[]
    sizehint!(phase_objs, length(plan.phase_specs))
    for (name, target_rows, make_abs) in plan.phase_specs
        matrix = chunk_values[name]
        size(matrix, 1) == plan.expected_rows[name] ||
            throw(DimensionMismatch("$name channel rows and indices differ"))
        size(matrix, 2) >= c || throw(DimensionMismatch("$name trial count differs"))
        mat = matrix isa Matrix{Float64} ? matrix : Matrix{Float64}(matrix)
        push!(phase_objs, (mat, target_rows, make_abs))
    end

    direct_objs = Tuple{Matrix{Float64}, Vector{Int}, Bool}[]
    sizehint!(direct_objs, length(plan.direct_specs))
    for (name, target_rows, make_abs) in plan.direct_specs
        matrix = chunk_values[name]
        size(matrix, 1) == plan.expected_rows[name] ||
            throw(DimensionMismatch("$name channel rows and indices differ"))
        size(matrix, 2) >= c || throw(DimensionMismatch("$name trial count differs"))
        mat = matrix isa Matrix{Float64} ? matrix : Matrix{Float64}(matrix)
        push!(direct_objs, (mat, target_rows, make_abs))
    end

    station_objs = Tuple{Matrix{Float64}, Bool}[]
    sizehint!(station_objs, length(plan.station_specs))
    for (name, make_abs) in plan.station_specs
        matrix = chunk_values[name]
        size(matrix, 1) == plan.expected_rows[name] ||
            throw(DimensionMismatch("$name must be channel-indexed or station-indexed"))
        size(matrix, 2) >= c || throw(DimensionMismatch("$name trial count differs"))
        mat = matrix isa Matrix{Float64} ? matrix : Matrix{Float64}(matrix)
        push!(station_objs, (mat, make_abs))
    end

    _hierarchical_sum_kernel!(
        buf.channel_phase_sum,
        buf.channel_direct_sum,
        buf.channel_total,
        buf.station_channel_sum,
        buf.station_direct_sum,
        buf.station_total,
        buf.total,
        phase_objs,
        direct_objs,
        station_objs,
        plan.channel_station_idx,
        plan.n_channels,
        plan.n_stations,
        c,
    )
    return buf
end

"""Sum channel-indexed and station-indexed objective values into trial misfits."""
function hierarchical_sum(
    objective_values::AbstractDict,
    channel_ids::AbstractDict,
    station_indices::AbstractDict,
    levels::AbstractDict,
    n_stations::Integer;
    absolute_modules = Set(),
)
    n_stations >= 0 || throw(ArgumentError("station count must be non-negative"))
    isempty(objective_values) && throw(ArgumentError("no objective values to aggregate"))

    plan = build_hierarchical_plan(
        keys(objective_values),
        channel_ids,
        station_indices,
        levels,
        n_stations;
        absolute_modules = absolute_modules,
    )
    n_trials = size(objective_values[first(plan.ordered_names)], 2)
    for name in plan.ordered_names
        matrix = objective_values[name]
        size(matrix, 2) == n_trials || throw(DimensionMismatch("$name trial count differs"))
        size(matrix, 1) == plan.expected_rows[name] || throw(
            DimensionMismatch(
                haskey(channel_ids, name) ? "$name channel rows and indices differ" :
                "$name must be channel-indexed or station-indexed",
            ),
        )
    end

    buf = HierarchicalBuffers(plan, max(n_trials, 1))
    if n_trials > 0
        hierarchical_sum_chunk!(buf, plan, objective_values, n_trials)
    end

    return (
        channel_id = plan.channel_id,
        channel_station_idx = plan.channel_station_idx,
        channel_phase_sum = n_trials > 0 ? buf.channel_phase_sum :
                            Matrix{Float64}(undef, plan.n_channels, 0),
        channel_direct_sum = n_trials > 0 ? buf.channel_direct_sum :
                             Matrix{Float64}(undef, plan.n_channels, 0),
        channel_total = n_trials > 0 ? buf.channel_total :
                        Matrix{Float64}(undef, plan.n_channels, 0),
        station_channel_sum = n_trials > 0 ? buf.station_channel_sum :
                              Matrix{Float64}(undef, plan.n_stations, 0),
        station_direct_sum = n_trials > 0 ? buf.station_direct_sum :
                             Matrix{Float64}(undef, plan.n_stations, 0),
        station_total = n_trials > 0 ? buf.station_total :
                        Matrix{Float64}(undef, plan.n_stations, 0),
        total = n_trials > 0 ? buf.total : Float64[],
    )
end
