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

    ordered_names = sort!(collect(keys(objective_values)); by = string)
    channel_station = Dict{String, Int32}()
    for name in ordered_names
        haskey(channel_ids, name) || continue
        ids = channel_ids[name]
        indices = station_indices[name]
        matrix = objective_values[name]
        size(matrix, 1) == length(ids) == length(indices) ||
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
    n_trials = size(objective_values[first(ordered_names)], 2)

    phase_objs = Tuple{Matrix{Float64}, Vector{Int}, Bool}[]
    direct_objs = Tuple{Matrix{Float64}, Vector{Int}, Bool}[]
    station_objs = Tuple{Matrix{Float64}, Bool}[]

    for name in ordered_names
        matrix = objective_values[name]
        size(matrix, 2) == n_trials || throw(DimensionMismatch("$name trial count differs"))
        level = get(levels, name, nothing)
        make_absolute = name in absolute_modules
        mat = matrix isa Matrix{Float64} ? matrix : Matrix{Float64}(matrix)
        if haskey(channel_ids, name)
            level in (:phase, :channel) ||
                throw(ArgumentError("$name channel-indexed level must be :phase or :channel"))
            target_rows = Int[channel_row[id] for id in channel_ids[name]]
            if level == :phase
                push!(phase_objs, (mat, target_rows, make_absolute))
            else
                push!(direct_objs, (mat, target_rows, make_absolute))
            end
        else
            level == :station ||
                throw(ArgumentError("$name without channel indices must have :station level"))
            size(mat, 1) == n_stations ||
                throw(DimensionMismatch("$name must be channel-indexed or station-indexed"))
            push!(station_objs, (mat, make_absolute))
        end
    end

    channel_phase = Matrix{Float64}(undef, n_channels, n_trials)
    channel_direct = Matrix{Float64}(undef, n_channels, n_trials)
    channel_total = Matrix{Float64}(undef, n_channels, n_trials)
    station_channel = Matrix{Float64}(undef, n_stations, n_trials)
    station_direct = Matrix{Float64}(undef, n_stations, n_trials)
    station_total = Matrix{Float64}(undef, n_stations, n_trials)
    total = Vector{Float64}(undef, n_trials)

    _hierarchical_sum_kernel!(
        channel_phase,
        channel_direct,
        channel_total,
        station_channel,
        station_direct,
        station_total,
        total,
        phase_objs,
        direct_objs,
        station_objs,
        channel_station_vec,
        n_channels,
        Int(n_stations),
        n_trials,
    )

    return (
        channel_id = ordered_channels,
        channel_station_idx = channel_station_vec,
        channel_phase_sum = channel_phase,
        channel_direct_sum = channel_direct,
        channel_total = channel_total,
        station_channel_sum = station_channel,
        station_direct_sum = station_direct,
        station_total = station_total,
        total = total,
    )
end
