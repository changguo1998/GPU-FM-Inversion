# Composers: aggregate Level 1 base misfit matrices into Level 2 misfit.
# Keyed by aggregate operator name. Returns Dict{Symbol, Matrix} keyed by
# the operator's outputs(), so assess.jl selects the requested output field.
const COMPOSERS = Dict{Symbol, Function}()

# StdDev: per-station standard deviation + mean across base misfits.
# base_misfits[i]: Matrix{Float64} (N_phases_i × N_trials)
# base_station_idx[i]: Vector{Int32} mapping each phase row -> 1-based station
# Returns Dict(:relative_offset => std, :mean => mean), each [N_stations × N_trials]
COMPOSERS[:StdDev] =
    function (base_misfits::Vector{Matrix{Float64}}, base_station_idx::Vector{Vector{Int32}}, ctx)
        N_stations = Int(ctx.N_stations)
        N_trials = size(base_misfits[1], 2)
        station_entries = [Tuple{Int, Int}[] for _ in 1:N_stations]
        for (i, sidxs) in enumerate(base_station_idx)
            for (p, si) in enumerate(sidxs)
                1 <= si <= N_stations && push!(station_entries[si], (i, p))
            end
        end
        std_out = Matrix{Float64}(undef, N_stations, N_trials)
        mean_out = Matrix{Float64}(undef, N_stations, N_trials)
        Base.Threads.@threads :static for t in 1:N_trials
            @inbounds for s in 1:N_stations
                entries = station_entries[s]
                n = length(entries)
                if n < 2
                    std_out[s, t] = NaN
                    mean_out[s, t] = NaN
                    continue
                end
                acc = 0.0
                for (i, p) in entries
                    acc += base_misfits[i][p, t]
                end
                mu = acc / n
                ss = 0.0
                for (i, p) in entries
                    d = base_misfits[i][p, t] - mu
                    ss += d * d
                end
                mean_out[s, t] = mu
                std_out[s, t] = sqrt(ss / (n - 1))
            end
        end
        return Dict(:relative_offset => std_out, :mean => mean_out)
    end
