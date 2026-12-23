# test_util.jl — shared helpers for stage (pipeline) tests.
#
# Stage scripts are flat top-level scripts (no `main()` wrapper, global Config
# state), so each stage runs as a subprocess against a fresh synthetic data
# directory; helpers assert on the HDF5 outputs.

const PROJECT_ROOT = dirname(dirname(@__DIR__))  # tests/stages -> project root

"""
    run_cmd(cmd) -> (ok, code, stdout, stderr)

Run a shell command, capturing combined output. Never throws on failure.
"""
function run_cmd(cmd::Cmd)
    out = IOBuffer()
    err = IOBuffer()
    p = run(pipeline(ignorestatus(cmd), stdout = out, stderr = err))
    return (
        ok = success(p),
        code = p.exitcode,
        stdout = String(take!(out)),
        stderr = String(take!(err)),
    )
end

"""
    forward_executable() -> path

Return the forward binary selected for stage tests.
"""
function forward_executable()
    return get(ENV, "FM_FORWARD_EXE", joinpath(PROJECT_ROOT, "forward", "build", "forward"))
end

"""
    run_forward(database, plan, output; backend, precision, batch_trials, env) -> result

Run the selected forward binary with optional backend, precision, and CUDA batch arguments.
"""
function run_forward(
    database::AbstractString,
    plan::AbstractString,
    output::AbstractString;
    backend = nothing,
    precision = nothing,
    batch_trials = nothing,
    env = nothing,
)
    args = String[forward_executable()]
    backend === nothing || append!(args, ["--backend", string(backend)])
    precision === nothing || append!(args, ["--precision", string(precision)])
    batch_trials === nothing || append!(args, ["--cuda-batch-trials", string(batch_trials)])
    append!(args, [database, plan, output])
    cmd = Cmd(args)
    env === nothing || (cmd = addenv(cmd, env))
    return run_cmd(cmd)
end

"""
    run_stage_script(script, args; env) -> (ok, code, output)

Run a Julia stage script as a subprocess in the project environment.
Optional `env` pairs (e.g. "DATA_DIR" => dir) are added to the child env.
"""
function run_stage_script(script::AbstractString, args::Vector{String}; env = nothing)
    cmd = `$(Base.julia_cmd()) --project=$PROJECT_ROOT $(joinpath(PROJECT_ROOT, script)) $(args)`
    env === nothing || (cmd = addenv(cmd, env))
    return run_cmd(cmd)
end

"""
    make_synthetic(dir; nsta, stf_sigma, strike, dip, rake, lat, lon, depth, iso, clvd, origin_shift, moment_scale)

Generate a fresh synthetic event (stations.txt, phases.txt, *.dat) into `dir`
using `tests/synthetic_data.jl`. Deterministic (fixed RNG seeds).
"""
function make_synthetic(
    dir::AbstractString;
    nsta::Int = 3,
    npts::Int = 2000,
    stf_sigma::Float64 = 0.2,
    strike::Float64 = 30.0,
    dip::Float64 = 60.0,
    rake::Float64 = 90.0,
    lat::Float64 = 0.0,
    lon::Float64 = 0.0,
    depth::Float64 = 10.0,
    iso::Float64 = 0.0,
    clvd::Float64 = 0.0,
    origin_shift::Float64 = 0.0,
    moment_scale::Union{Nothing, Float64} = nothing,
)
    mkpath(dir)
    gen = joinpath(PROJECT_ROOT, "tests", "synthetic_data.jl")
    args = String[
        gen,
        dir,
        "--nsta",
        string(nsta),
        "--npts",
        string(npts),
        "--stf-sigma",
        string(stf_sigma),
        "--strike",
        string(strike),
        "--dip",
        string(dip),
        "--rake",
        string(rake),
        "--lat",
        string(lat),
        "--lon",
        string(lon),
        "--depth",
        string(depth),
        "--iso",
        string(iso),
        "--clvd",
        string(clvd),
        "--origin-shift",
        string(origin_shift),
    ]
    if moment_scale !== nothing
        append!(args, ["--moment-scale", string(moment_scale)])
    end
    cmd = `$(Base.julia_cmd()) $args`
    r = run_cmd(cmd)
    @assert r.ok "synthetic_data.jl failed: $(r.stderr)"
    return r
end

"""
    write_test_config(dir) -> config_path

Copy the canonical `examples/synthetic/config.jl` into the test data dir.
Its `@__DIR__` then points at the freshly generated data, so all stage tests
share the same authoritative configuration as the synthetic example.
"""
function write_test_config(dir::AbstractString)
    src = joinpath(PROJECT_ROOT, "examples", "synthetic", "config.jl")
    @assert isfile(src) "missing canonical config: $src"
    dst = joinpath(dir, "config.jl")
    cp(src, dst; force = true)
    return dst
end

# Physical SDR (+ ISO/CLVD) -> MT conversion, matching tests/synthetic_data.jl (NED).
function sdr_to_mt(
    s::Float64,
    d::Float64,
    r::Float64,
    iso::Float64 = 0.0,
    clvd::Float64 = 0.0,
)::Vector{Float64}
    sd = sind(d)
    cd = cosd(d)
    ss = sind(s)
    cs = cosd(s)
    sr = sind(r)
    cr = cosd(r)
    dc_xx = -(sd * cr * sind(2s) + sind(2d) * sr * ss^2)
    dc_yy = sd * cr * sind(2s) - sind(2d) * sr * cs^2
    dc_zz = sind(2d) * sr
    dc_xy = sd * cr * cosd(2s) + 0.5 * sind(2d) * sr * sind(2s)
    dc_xz = -(cd * cr * cs + cosd(2d) * sr * ss)
    dc_yz = -(cd * cr * ss - cosd(2d) * sr * cs)
    if iso == 0.0 && clvd == 0.0
        return [dc_xx, dc_yy, dc_zz, dc_xy, dc_xz, dc_yz]
    end
    bx = cd * cr * ss - sr * cs
    by = -cd * cr * cs - sr * ss
    bz = -sd * cr
    sqrt3 = sqrt(3.0)
    inv_sqrt3 = 1.0 / sqrt3
    clvd_xx = (1.0 - 3.0 * bx * bx) * inv_sqrt3
    clvd_yy = (1.0 - 3.0 * by * by) * inv_sqrt3
    clvd_zz = (1.0 - 3.0 * bz * bz) * inv_sqrt3
    clvd_xy = -sqrt3 * bx * by
    clvd_xz = -sqrt3 * bx * bz
    clvd_yz = -sqrt3 * by * bz
    w_dev = sqrt(max(0.0, 1.0 - iso * iso))
    w_dc = w_dev * sqrt(max(0.0, 1.0 - clvd * clvd))
    w_clvd = w_dev * clvd
    w_iso = iso * sqrt(2.0 / 3.0)
    return [
        w_dc * dc_xx + w_clvd * clvd_xx + w_iso,
        w_dc * dc_yy + w_clvd * clvd_yy + w_iso,
        w_dc * dc_zz + w_clvd * clvd_zz + w_iso,
        w_dc * dc_xy + w_clvd * clvd_xy,
        w_dc * dc_xz + w_clvd * clvd_xz,
        w_dc * dc_yz + w_clvd * clvd_yz,
    ]
end
