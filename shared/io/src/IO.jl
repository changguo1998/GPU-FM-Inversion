module IO

using HDF5
using Dates

# Type Structs

struct EventInfo
    longitude::Float64
    latitude::Float64
    depth::Float64
    magnitude::Float64
    origintime::String
end

struct StationInfo
    id::String
    network::String
    station::String
    channel::String
    latitude::Float64
    longitude::Float64
    elevation::Float64
    dt::Float64
    begin_time::String
end

# Helper structs for flat-schema write_database

struct ModuleData
    # Per-band observation data
    obs::Dict{String, Matrix{Float64}}               # band_key -> obs matrix
    obs_norm2::Dict{String, Vector{Float64}}         # band_key -> norm2 vector
    # Per-location_idx (1-based), per-band, per-duration GF data
    gf::Dict{Int, Dict{String, Dict{String, Array{Float64, 3}}}}
    synamp::Dict{Int, Dict{String, Dict{String, Array{Float64, 3}}}}
    # Xcorr per-lag reductions (frequency- and duration-dependent)
    synamp_lag::Dict{Int, Dict{String, Dict{String, Array{Float64, 4}}}}
    dot_obs_gf_lag::Dict{String, Dict{String, Array{Float64, 3}}}
    # PSR reductions (freq-dependent)
    amp_P::Dict{Int, Dict{String, Array{Float64, 3}}}   # location_idx -> band -> [N,6,6]
    amp_S::Dict{Int, Dict{String, Array{Float64, 3}}}   # location_idx -> band -> [N,6,6]
    obs_psr::Dict{String, Vector{Float64}}              # band -> [N]
    # Phase metadata
    channel_id::Vector{String}
    station_idx::Vector{Int32}
end

# Keyword constructor - optional fields default to empty
function ModuleData(;
    obs::Dict{String, Matrix{Float64}},
    obs_norm2::Dict{String, Vector{Float64}} = Dict{String, Vector{Float64}}(),
    gf::Dict{Int, Dict{String, Dict{String, Array{Float64, 3}}}} = Dict{
        Int,
        Dict{String, Dict{String, Array{Float64, 3}}},
    }(),
    synamp::Dict{Int, Dict{String, Dict{String, Array{Float64, 3}}}} = Dict{
        Int,
        Dict{String, Dict{String, Array{Float64, 3}}},
    }(),
    synamp_lag::Dict{Int, Dict{String, Dict{String, Array{Float64, 4}}}} = Dict{
        Int,
        Dict{String, Dict{String, Array{Float64, 4}}},
    }(),
    dot_obs_gf_lag::Dict{String, Dict{String, Array{Float64, 3}}} = Dict{
        String,
        Dict{String, Array{Float64, 3}},
    }(),
    amp_P::Dict{Int, Dict{String, Array{Float64, 3}}} = Dict{Int, Dict{String, Array{Float64, 3}}}(),
    amp_S::Dict{Int, Dict{String, Array{Float64, 3}}} = Dict{Int, Dict{String, Array{Float64, 3}}}(),
    obs_psr::Dict{String, Vector{Float64}} = Dict{String, Vector{Float64}}(),
    channel_id::Vector{String} = String[],
    station_idx::Vector{Int32} = Int32[],
)
    return ModuleData(
        obs,
        obs_norm2,
        gf,
        synamp,
        synamp_lag,
        dot_obs_gf_lag,
        amp_P,
        amp_S,
        obs_psr,
        channel_id,
        station_idx,
    )
end

struct PhasePick
    station_id::String
    P_time::String
    S_time::String
    P_polarity::Int8
end

struct TrialSet
    strike_idx::Vector{Int32}
    dip_idx::Vector{Int32}
    rake_idx::Vector{Int32}
    iso_idx::Vector{Int32}
    clvd_idx::Vector{Int32}
    location_idx::Vector{Int32}
    freq_idx::Vector{Int32}
    duration_idx::Vector{Int32}
end

TrialSet(strike_idx, dip_idx, rake_idx, location_idx, freq_idx, duration_idx) = TrialSet(
    strike_idx,
    dip_idx,
    rake_idx,
    fill(Int32(1), length(strike_idx)),
    fill(Int32(1), length(strike_idx)),
    location_idx,
    freq_idx,
    duration_idx,
)

# Default full-space 5° grid; strike wraps the full circle (0:5:355 = 72 pts).
const DEFAULT_GRID = (
    strike0 = 0.0,
    dstrike = 5.0,
    nstrike = Int32(72),
    dip0 = 0.0,
    ddip = 5.0,
    ndip = Int32(19),
    rake0 = -90.0,
    drake = 5.0,
    nrake = Int32(37),
)

struct Strategy
    strike_indices::Vector{Int32}
    dip_indices::Vector{Int32}
    rake_indices::Vector{Int32}
    iso_indices::Vector{Int32}
    clvd_indices::Vector{Int32}
    location_indices::Vector{Int32}
    freq_indices::Vector{Int32}
    duration_indices::Vector{Int32}
    iteration::Int32
end


# Exports

export EventInfo, StationInfo, PhasePick, TrialSet, Strategy, ModuleData
export h5create_group, h5exists
export DEFAULT_GRID
export read_config, read_event, read_phase_picks, read_stations
export read_waveform, read_trials, read_strategy, read_misfits
export read_greens
export write_database, write_trials, write_misfits, write_strategy, write_output
export write_paraspace, read_paraspace
export _read_group_recursive, _write_group_recursive
export parse_time_iso, haversine_distance, compute_azimuth
export extract_station, extract_phase_type
export find_latest_status

# Helpers

"""
    h5create_group(h5file, path)

Create an HDF5 group at `path`, creating intermediate groups as needed.
"""
function h5create_group(h5file, path)
    h5open(f -> begin
        parts = split(path, '/'; keepempty = false)
        node = f
        for p in parts
            if haskey(node, p) && isgroup(node[p])
                node = node[p]
            else
                node = HDF5.create_group(node, p)
            end
        end
        node
    end, h5file, "r+")
end

"""
    h5exists(h5file, path)::Bool

Check whether a group or dataset exists at `path`.
"""
function h5exists(h5file, path)::Bool
    h5open(f -> begin
        parts = split(path, '/'; keepempty = false)
        node = f
        for p in parts
            if !haskey(node, p)
                return false
            end
            node = node[p]
        end
        return true
    end, h5file, "r")
end

"""
    _read_group_recursive(gr::HDF5.Group)::Dict{String,Any}

Recursively read an HDF5 group into a nested Dict; datasets become values.
"""
function _read_group_recursive(gr)::Dict{String, Any}
    result = Dict{String, Any}()
    for name in keys(gr)
        obj = gr[name]
        if isa(obj, HDF5.Dataset)
            result[name] = read(obj)
        elseif isa(obj, HDF5.Group)
            result[name] = _read_group_recursive(obj)
        end
    end
    return result
end

"""
    read_config(h5file)::Dict{String,Any}

Recursively read `/config` group into a nested Dict.
"""
function read_config(h5file)::Dict{String, Any}
    return h5open(f -> _read_group_recursive(f["config"]), h5file, "r")
end

# Readers

"""Read event metadata from an input HDF5 `/event` group."""
function read_event(h5file)::EventInfo
    h5open(
        f -> begin
            gr = f["event"]
            EventInfo(
                read(gr["longitude"]),
                read(gr["latitude"]),
                read(gr["depth"]),
                read(gr["magnitude"]),
                String(read(gr["origintime"])),
            )
        end,
        h5file,
        "r",
    )
end

"""Read phase picks from an input HDF5 `/phase_picks` group."""
function read_phase_picks(h5file)::Vector{PhasePick}
    h5open(f -> begin
        gr = f["phase_picks"]
        ids = [String(x) for x in read(gr["station_ids"])]
        pt = [String(x) for x in read(gr["P_time"])]
        st = [String(x) for x in read(gr["S_time"])]
        pp = read(gr["P_polarity"])
        [PhasePick(ids[i], pt[i], st[i], pp[i]) for i in eachindex(ids)]
    end, h5file, "r")
end

"""Read station and channel metadata from an input HDF5 `/station` group."""
function read_stations(h5file)::Vector{StationInfo}
    h5open(
        f -> begin
            gr = f["station"]
            ids = [String(x) for x in read(gr["id"])]
            nets = [String(x) for x in read(gr["network"])]
            stas = [String(x) for x in read(gr["station"])]
            chans =
                haskey(gr, "channel") ? [String(x) for x in read(gr["channel"])] :
                fill("", length(ids))
            lats = read(gr["latitude"])
            lons = read(gr["longitude"])
            elevs = read(gr["elevation"])
            dts = read(gr["dt"])
            btimes = [String(x) for x in read(gr["begin_time"])]
            [
                StationInfo(
                    ids[i],
                    nets[i],
                    stas[i],
                    chans[i],
                    lats[i],
                    lons[i],
                    elevs[i],
                    dts[i],
                    btimes[i],
                ) for i in eachindex(ids)
            ]
        end,
        h5file,
        "r",
    )
end

"""Read one raw waveform from `/waveforms/{phase_id}` in an input HDF5 file."""
function read_waveform(h5file, phase_id)::Vector{Float64}
    h5open(f -> read(f["waveforms/$(phase_id)"]), h5file, "r")
end

"""Read trial index vectors from a status HDF5 `/trials` group."""
function read_trials(h5file)::TrialSet
    h5open(
        f -> begin
            gr = f["trials"]
            strike_idx = read(gr["strike_idx"])
            n = length(strike_idx)
            loc_idx =
                haskey(gr, "location_idx") ? read(gr["location_idx"]) : read(gr["depth_idx"])
            TrialSet(
                strike_idx,
                read(gr["dip_idx"]),
                read(gr["rake_idx"]),
                haskey(gr, "iso_idx") ? read(gr["iso_idx"]) : fill(Int32(1), n),
                haskey(gr, "clvd_idx") ? read(gr["clvd_idx"]) : fill(Int32(1), n),
                loc_idx,
                read(gr["freq_idx"]),
                haskey(gr, "duration_idx") ? read(gr["duration_idx"]) : fill(Int32(1), n),
            )
        end,
        h5file,
        "r",
    )
end

"""Read the search strategy from a status HDF5 `/strategy` group."""
function read_strategy(h5file)::Strategy
    h5open(
        f -> begin
            gr = f["strategy"]
            si = if haskey(gr, "strike_indices")
                Int32.(read(gr["strike_indices"]))
            elseif haskey(gr, "nstrike")
                Int32.(1:max(Int(read(gr["nstrike"])), 1))
            else
                Int32.(1:DEFAULT_GRID.nstrike)
            end
            di = if haskey(gr, "dip_indices")
                Int32.(read(gr["dip_indices"]))
            elseif haskey(gr, "ndip")
                Int32.(1:max(Int(read(gr["ndip"])), 1))
            else
                Int32.(1:DEFAULT_GRID.ndip)
            end
            ri = if haskey(gr, "rake_indices")
                Int32.(read(gr["rake_indices"]))
            elseif haskey(gr, "nrake")
                Int32.(1:max(Int(read(gr["nrake"])), 1))
            else
                Int32.(1:DEFAULT_GRID.nrake)
            end
            li =
                haskey(gr, "location_indices") ? Int32.(read(gr["location_indices"])) :
                Int32.(read(gr["depth_indices"]))
            ii = haskey(gr, "iso_indices") ? Int32.(read(gr["iso_indices"])) : Int32[1]
            ci = haskey(gr, "clvd_indices") ? Int32.(read(gr["clvd_indices"])) : Int32[1]
            fi = haskey(gr, "freq_indices") ? Int32.(read(gr["freq_indices"])) : Int32[]
            dui =
                haskey(gr, "duration_indices") ? Int32.(read(gr["duration_indices"])) : Int32[1]
            it = Int32(read(gr["iteration"]))
            return Strategy(si, di, ri, ii, ci, li, fi, dui, it)
        end,
        h5file,
        "r",
    )
end

"""Read all per-objective misfit matrices from a status HDF5 `/misfits` group."""
function read_misfits(h5file)::Dict{Symbol, Matrix{Float64}}
    mis = Dict{Symbol, Matrix{Float64}}()
    h5open(f -> begin
        gr = f["misfits"]
        for name in keys(gr)
            mis[Symbol(name)] = read(gr[name])
        end
    end, h5file, "r")
    return mis
end

"""Read raw Green's functions for a phase and 1-based location index."""
function read_greens(h5file, phase_id, location_idx)::Matrix{Float64}
    # /gf/{idx}/{ch}: idx = 1-based /paraspace location index; ch from phase_id
    # (e.g. "NET.ST1.Z.P" -> "NET.ST1.Z")
    parts = split(phase_id, ".")
    ch_id = join(parts[1:3], ".")
    gf_path = "/gf/$(location_idx)/$(ch_id)"
    return h5open(f -> read(f[gf_path]), h5file, "r")
end


# Recursive write helper

"""
    _write_group_recursive(parent::HDF5.Group, data::Dict)

Write nested Dict into HDF5 group recursively.
"""
function _write_group_recursive(parent, data)
    for (k, v) in data
        if v isa Dict
            sgr = HDF5.create_group(parent, k)
            _write_group_recursive(sgr, v)
        else
            write(parent, k, v)
        end
    end
end

# Writers

# Validate 1-based GF location index against /paraspace location axes.
function _validate_location_index(loc_idx::Int, n_locations::Int)::Int
    (1 <= loc_idx <= n_locations) ||
        error("write_database: GF location index $loc_idx out of range 1:$n_locations")
    return loc_idx
end

"""
    write_database(h5file, config, event, station, channel_data, gf_data, module_data; paraspace)

Create a pipeline `database.h5` with metadata, raw data, parameter space, and module data.
"""
function write_database(
    h5file,
    config,
    event,
    station,
    channel_data,
    gf_data,
    module_data::Dict{String, ModuleData};
    paraspace = nothing,
)
    paraspace_depth =
        paraspace !== nothing ? Float64.(get(paraspace, "depth", Float64[])) : Float64[]
    n_locations = length(paraspace_depth)
    if paraspace !== nothing
        if haskey(paraspace, "latitude") && length(paraspace["latitude"]) != n_locations
            error(
                "write_database: /paraspace/latitude length ($(length(paraspace["latitude"]))) != /paraspace/depth length ($n_locations)",
            )
        end
        if haskey(paraspace, "longitude") && length(paraspace["longitude"]) != n_locations
            error(
                "write_database: /paraspace/longitude length ($(length(paraspace["longitude"]))) != /paraspace/depth length ($n_locations)",
            )
        end
    end
    if !isempty(gf_data) && n_locations == 0
        error("write_database: gf_data requires /paraspace/depth for index-based group naming")
    end

    h5open(h5file, "w") do f
        # /paraspace - expanded parameter-space float arrays
        if paraspace !== nothing
            psgr = HDF5.create_group(f, "paraspace")
            for (k, v) in paraspace
                write(psgr, string(k), v)
            end
        end

        # /config - recursive write
        cfggr = HDF5.create_group(f, "config")
        _write_group_recursive(cfggr, config)

        # /event - scalar datasets
        evgr = HDF5.create_group(f, "event")
        for (k, v) in event
            write(evgr, string(k), v)
        end

        # /station - flat arrays
        stgr = HDF5.create_group(f, "station")
        for (k, v) in station
            write(stgr, string(k), v)
        end

        # /channel - raw waveforms
        chgr = HDF5.create_group(f, "channel")
        for (ch_id, wf) in channel_data
            write(chgr, ch_id, wf)
        end

        # /gf/{idx}/{channel_id} — idx = 1-based location index into /paraspace/{latitude,longitude,depth}
        gfgr = HDF5.create_group(f, "gf")
        for (loc_idx, ch_data) in gf_data
            dgr = HDF5.create_group(gfgr, string(_validate_location_index(loc_idx, n_locations)))
            for (ch_id, gf_mat) in ch_data
                write(dgr, ch_id, gf_mat)
            end
        end

        # /{ModuleName}/ - iterate over all misfit module instances
        for mod_name in sort(collect(keys(module_data)))
            md = module_data[mod_name]
            m_gr = HDF5.create_group(f, mod_name)
            # Write phase metadata
            if !isempty(md.channel_id)
                write(m_gr, "channel_id", md.channel_id)
                write(m_gr, "station_idx", md.station_idx)
            end
            # Write per-band observation data
            obs_gr = HDF5.create_group(m_gr, "obs")
            for band_key in sort(collect(keys(md.obs)))
                obs_mat = md.obs[band_key]
                b_gr = HDF5.create_group(obs_gr, band_key)
                write(b_gr, "obs", obs_mat)
                if haskey(md.obs_norm2, band_key)
                    write(b_gr, "obs_norm2", md.obs_norm2[band_key])
                end
            end
            # Write per-location, per-band, per-duration GF data
            gf_gr = HDF5.create_group(m_gr, "gf")
            for loc_idx in sort(collect(keys(md.gf)))
                bands = md.gf[loc_idx]
                d_gr =
                    HDF5.create_group(gf_gr, string(_validate_location_index(loc_idx, n_locations)))
                for band_key in sort(collect(keys(bands)))
                    b_gr = HDF5.create_group(d_gr, band_key)
                    for duration_key in sort(collect(keys(bands[band_key])))
                        du_gr = HDF5.create_group(b_gr, duration_key)
                        write(du_gr, "gf", bands[band_key][duration_key])
                        if haskey(md.synamp, loc_idx) &&
                           haskey(md.synamp[loc_idx], band_key) &&
                           haskey(md.synamp[loc_idx][band_key], duration_key)
                            write(du_gr, "synamp", md.synamp[loc_idx][band_key][duration_key])
                        end
                    end
                end
            end
            # Xcorr per-lag reductions
            if !isempty(md.synamp_lag)
                sl_gr = HDF5.create_group(m_gr, "synamp_lag")
                for loc_idx in sort(collect(keys(md.synamp_lag)))
                    bands = md.synamp_lag[loc_idx]
                    d_gr = HDF5.create_group(
                        sl_gr,
                        string(_validate_location_index(loc_idx, n_locations)),
                    )
                    for band_key in sort(collect(keys(bands)))
                        b_gr = HDF5.create_group(d_gr, band_key)
                        for duration_key in sort(collect(keys(bands[band_key])))
                            b_gr[duration_key] = bands[band_key][duration_key]
                        end
                    end
                end
            end
            if !isempty(md.dot_obs_gf_lag)
                dog_gr = HDF5.create_group(m_gr, "dot_obs_gf_lag")
                for band_key in sort(collect(keys(md.dot_obs_gf_lag)))
                    b_gr = HDF5.create_group(dog_gr, band_key)
                    for duration_key in sort(collect(keys(md.dot_obs_gf_lag[band_key])))
                        b_gr[duration_key] = md.dot_obs_gf_lag[band_key][duration_key]
                    end
                end
            end
            # PSR reductions
            if !isempty(md.amp_P)
                ap_gr = HDF5.create_group(m_gr, "amp_P")
                for loc_idx in sort(collect(keys(md.amp_P)))
                    bands = md.amp_P[loc_idx]
                    d_gr = HDF5.create_group(
                        ap_gr,
                        string(_validate_location_index(loc_idx, n_locations)),
                    )
                    for band_key in sort(collect(keys(bands)))
                        d_gr[band_key] = bands[band_key]
                    end
                end
            end
            if !isempty(md.amp_S)
                as_gr = HDF5.create_group(m_gr, "amp_S")
                for loc_idx in sort(collect(keys(md.amp_S)))
                    bands = md.amp_S[loc_idx]
                    d_gr = HDF5.create_group(
                        as_gr,
                        string(_validate_location_index(loc_idx, n_locations)),
                    )
                    for band_key in sort(collect(keys(bands)))
                        d_gr[band_key] = bands[band_key]
                    end
                end
            end
            if !isempty(md.obs_psr)
                opsr_gr = HDF5.create_group(m_gr, "obs_psr")
                for band_key in sort(collect(keys(md.obs_psr)))
                    opsr_gr[band_key] = md.obs_psr[band_key]
                end
            end
        end
    end
end

"""Replace the status HDF5 `/trials` group with a complete trial set."""
function write_trials(h5file, trials::TrialSet)
    h5open(h5file, "r+") do f
        if haskey(f, "trials")
            HDF5.delete_object(f["trials"])
        end
        gr = HDF5.create_group(f, "trials")
        write(gr, "strike_idx", trials.strike_idx)
        write(gr, "dip_idx", trials.dip_idx)
        write(gr, "rake_idx", trials.rake_idx)
        write(gr, "iso_idx", trials.iso_idx)
        write(gr, "clvd_idx", trials.clvd_idx)
        write(gr, "location_idx", trials.location_idx)
        write(gr, "freq_idx", trials.freq_idx)
        write(gr, "duration_idx", trials.duration_idx)
        write(gr, "N_trials", Int32(length(trials.strike_idx)))
    end
end

"""
    write_misfits(h5file, modname::Symbol, data::AbstractArray)

Write `modname` misfit matrix into `/misfits/{modname}`, replacing any existing.
"""
function write_misfits(h5file, modname::Symbol, data::AbstractArray)
    h5open(h5file, "r+") do f
        if !haskey(f, "misfits")
            HDF5.create_group(f, "misfits")
        end
        dsname = string(modname)
        if haskey(f["misfits"], dsname)
            HDF5.delete_object(f["misfits"][dsname])
        end
        write(f["misfits"], dsname, data)
    end
end

"""
    write_strategy(h5file, strategy::Strategy)

Write `/strategy` group, replacing any existing. Stages write complete datasets — no append mode.
"""
function write_strategy(h5file, strategy::Strategy)
    h5open(h5file, "r+") do f
        if haskey(f, "strategy")
            HDF5.delete_object(f["strategy"])
        end
        gr = HDF5.create_group(f, "strategy")
        write(gr, "strike_indices", strategy.strike_indices)
        write(gr, "dip_indices", strategy.dip_indices)
        write(gr, "rake_indices", strategy.rake_indices)
        write(gr, "iso_indices", strategy.iso_indices)
        write(gr, "clvd_indices", strategy.clvd_indices)
        write(gr, "location_indices", strategy.location_indices)
        write(gr, "freq_indices", strategy.freq_indices)
        write(gr, "duration_indices", strategy.duration_indices)
        write(gr, "iteration", strategy.iteration)
    end
end

"""Write the final solution, uncertainty, phase, station, and summary groups."""
function write_output(h5file, solution, uncertainty, per_phase, per_station_summary, summary)
    h5open(h5file, "w") do f
        # /solution
        solgr = HDF5.create_group(f, "solution")
        for (k, v) in solution
            write(solgr, k, v)
        end

        # /uncertainty
        ungr = HDF5.create_group(f, "uncertainty")
        for (k, v) in uncertainty
            write(ungr, k, v)
        end

        # /per_phase
        pphgr = HDF5.create_group(f, "per_phase")
        for (k, v) in per_phase
            write(pphgr, k, v)
        end

        # /per_station_summary
        pstgr = HDF5.create_group(f, "per_station_summary")
        for (k, v) in per_station_summary
            write(pstgr, k, v)
        end

        # /summary
        smgr = HDF5.create_group(f, "summary")
        for (k, v) in summary
            write(smgr, k, v)
        end
    end
end

"""
    parse_time_iso(t_str::String) -> Float64

Parse an ISO 8601 datetime string into seconds since epoch (NaN for empty).
"""
function parse_time_iso(t_str::String)::Float64
    isempty(t_str) && return NaN
    return datetime2unix(DateTime(t_str))
end

"""
    haversine_distance(lat1, lon1, lat2, lon2) -> Float64

Compute great-circle distance (km) on a sphere (Earth radius = 6371 km).
"""
function haversine_distance(lat1, lon1, lat2, lon2)::Float64
    R = 6371.0
    dlat = deg2rad(lat2 - lat1)
    dlon = deg2rad(lon2 - lon1)
    a = sin(dlat / 2)^2 + cos(deg2rad(lat1)) * cos(deg2rad(lat2)) * sin(dlon / 2)^2
    return 2 * R * asin(sqrt(a))
end

"""
    compute_azimuth(lat1, lon1, lat2, lon2) -> Float64

Compute azimuth (degrees, 0 = north, clockwise) from point 1 to point 2.
"""
function compute_azimuth(lat1, lon1, lat2, lon2)::Float64
    lat1r = deg2rad(lat1)
    lat2r = deg2rad(lat2)
    dlon = deg2rad(lon2 - lon1)
    x = sin(dlon) * cos(lat2r)
    y = cos(lat1r) * sin(lat2r) - sin(lat1r) * cos(lat2r) * cos(dlon)
    az = rad2deg(atan(x, y))
    return mod(az, 360.0)
end

"""
    extract_station(phase_id::String) -> String

Extract station key from phase identifier.
"NET.ST1.Z.P" → "NET.ST1"
"""
function extract_station(phase_id::String)::String
    parts = split(phase_id, '.')
    return join(parts[1:2], '.')
end

"""
    extract_phase_type(phase_id::String) -> String

Extract phase type from phase identifier.
"NET.ST1.Z.P" → "P"
"""
function extract_phase_type(phase_id::String)::String
    parts = split(phase_id, '.')
    return parts[end]
end

"""
    find_latest_status(status_dir::String) -> (filepath::String, iteration::Int)

Find the highest-numbered `status_N.h5` in a dir; returns `(full_path, N)` or errors.
"""
function find_latest_status(status_dir::String)::Tuple{String, Int}
    pattern = r"^status_(\d+)\.h5$"
    max_n = -1
    latest = ""
    for entry in readdir(status_dir; join = true)
        m = match(pattern, basename(entry))
        if m !== nothing
            n = parse(Int, m.captures[1])
            if n > max_n
                max_n = n
                latest = entry
            end
        end
    end
    if max_n == -1
        error("no status files found in $status_dir")
    end
    return (latest, max_n)
end

# ── Paraspace ────────────────────────────────────────────────────────────

"""
    write_paraspace(h5file, paraspace::Dict)

Write `/paraspace` group, replacing any existing group.
Stores expanded float arrays for the parameter-space dimensions
(strike/dip/rake, depth, frequency).
"""
function write_paraspace(h5file, paraspace::Dict)
    h5open(h5file, "r+") do f
        if haskey(f, "paraspace")
            HDF5.delete_object(f["paraspace"])
        end
        gr = HDF5.create_group(f, "paraspace")
        for (k, v) in paraspace
            write(gr, string(k), v)
        end
    end
end

"""
    read_paraspace(h5file) -> Dict{String, Any}

Read `/paraspace` group into a Dict. Each key maps a parameter-space
name to its float array.
"""
function read_paraspace(h5file)::Dict{String, Any}
    return h5open(f -> _read_group_recursive(f["paraspace"]), h5file, "r")
end

end # module
