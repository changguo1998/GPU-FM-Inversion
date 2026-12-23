# forward_test.jl — Stage 3 (forward C++/CUDA kernel) tests.
#
# Tests CLI validation, /plan virtual trials, online Gaussian STF convolution
# from padded GF, Float32 cc_max, adaptive Int8/Int16/Int32 best_lag, atomic
# temp-file cleanup on failure, multi-band independent groups, candidate
# frequency search, CPU FP64/FP32, and optional CUDA parity.
#
# Usage:
#   julia --project=. tests/stages/forward_test.jl

using Test
using HDF5

using IO, Search, Signal

include("test_util.jl")

@testset "forward CLI validation" begin
    exe = forward_executable()

    missing = run_cmd(Cmd([exe]))
    @test !missing.ok
    @test occursin("Usage: forward", missing.stderr)

    two_args = run_cmd(Cmd([exe, "database.h5", "plan.h5"]))
    @test !two_args.ok
    @test occursin("Usage: forward", two_args.stderr)

    unknown = run_cmd(Cmd([exe, "--unknown", "database.h5", "plan.h5", "out.h5"]))
    @test !unknown.ok
    @test occursin("unknown option", unknown.stderr)

    invalid_backend =
        run_cmd(Cmd([exe, "--backend", "invalid", "database.h5", "plan.h5", "out.h5"]))
    @test !invalid_backend.ok
    @test occursin("invalid backend", invalid_backend.stderr)

    invalid_precision =
        run_cmd(Cmd([exe, "--precision", "fp16", "database.h5", "plan.h5", "out.h5"]))
    @test !invalid_precision.ok
    @test occursin("invalid precision", invalid_precision.stderr)

    for batch in ("0", "-1", "abc")
        invalid_batch = run_cmd(
            Cmd([
                exe,
                "--backend",
                "cuda",
                "--cuda-batch-trials",
                batch,
                "database.h5",
                "plan.h5",
                "out.h5",
            ]),
        )
        @test !invalid_batch.ok
        @test occursin("positive integer", invalid_batch.stderr)
    end

    if get(ENV, "FM_TEST_CUDA", "0") != "1"
        cuda = run_cmd(Cmd([exe, "--backend", "cuda", "database.h5", "plan.h5", "out.h5"]))
        @test !cuda.ok
        @test occursin("CUDA backend not compiled", cuda.stderr)
    else
        hidden_auto = run_cmd(
            addenv(
                Cmd([exe, "--backend", "auto", "database.h5", "plan.h5", "out.h5"]),
                "CUDA_VISIBLE_DEVICES" => "",
            ),
        )
        @test !hidden_auto.ok
        @test occursin("selected backend=cpu", hidden_auto.stdout)

        hidden_cuda = run_cmd(
            addenv(
                Cmd([exe, "--backend", "cuda", "database.h5", "plan.h5", "out.h5"]),
                "CUDA_VISIBLE_DEVICES" => "",
            ),
        )
        @test !hidden_cuda.ok
        @test occursin("no CUDA device available", hidden_cuda.stderr)

        probe_error = run_cmd(
            addenv(
                Cmd([exe, "--backend", "auto", "database.h5", "plan.h5", "out.h5"]),
                "FM_CUDA_TEST_PROBE_ERROR" => "1",
            ),
        )
        @test !probe_error.ok
        @test occursin("injected CUDA initialization failure", probe_error.stderr)
        @test !occursin("selected backend=cpu", probe_error.stdout)
    end

    cpu_batch = run_cmd(
        Cmd([
            exe,
            "--backend",
            "cpu",
            "--cuda-batch-trials",
            "1",
            "database.h5",
            "plan.h5",
            "out.h5",
        ]),
    )
    @test !cpu_batch.ok
    @test occursin("requires CUDA backend", cpu_batch.stderr)
end

# ── Independent Julia reference: replicate online STF + XCorr math ─────────────

function reference_convolve_gf(
    gf_pad_3d::Array{Float64, 3},
    stf_pad::Int,
    sigma::Float64,
    dt::Float64,
)::Array{Float64, 3}
    n_ph, n_comp, n_pad = size(gf_pad_3d)
    n_out = n_pad - 2 * stf_pad
    out = Array{Float64, 3}(undef, n_ph, n_comp, n_out)
    for p in 1:n_ph, c in 1:n_comp
        conv = Signal.convolve_gaussian_stf(vec(gf_pad_3d[p, c, :]), sigma, dt)
        out[p, c, :] = conv[(stf_pad + 1):(stf_pad + n_out)]
    end
    return out
end

function reference_cc(
    obs::Vector{Float64},
    gf_mat::Matrix{Float64},
    m::Vector{Float64},
    obs_n2::Float64,
    maxlag::Int,
)
    N = length(obs)
    best = 0.0
    found = false
    bestl = 0
    for lag in (-maxlag):maxlag
        syn = 0.0
        for a in 1:6, b in a:6
            s = 0.0
            for t in 0:(N - 1)
                ts = t - lag
                (0 <= ts < N) || continue
                s += gf_mat[a, ts + 1] * gf_mat[b, ts + 1]
            end
            syn += (a == b ? 1 : 2) * m[a] * m[b] * s
        end
        syn <= 0.0 && continue
        cc = 0.0
        for comp in 1:6
            s = 0.0
            for t in 0:(N - 1)
                ts = t + lag
                (0 <= ts < N) || continue
                s += obs[ts + 1] * gf_mat[comp, t + 1]
            end
            cc += m[comp] * s
        end
        cn = cc / sqrt(obs_n2 * syn)
        if !found || cn > best
            best = cn
            bestl = lag
            found = true
        end
    end
    return best, bestl
end

function reference_waveform_scale(gf_mat::Matrix{Float64}, m::Vector{Float64})
    n_samples = size(gf_mat, 2)
    syn = Vector{Float64}(undef, n_samples)
    energy = 0.0
    for t in 1:n_samples
        val = 0.0
        for c in 1:6
            val += gf_mat[c, t] * m[c]
        end
        syn[t] = val
        energy += val * val
    end
    xmin, imin = findmin(syn)
    xmax, imax = findmax(syn)
    amp_scale = (xmax - xmin) / 2.0
    extreme = imin <= imax ? xmin : xmax
    sign_scale = extreme > 0.0 ? Int8(1) : (extreme < 0.0 ? Int8(-1) : Int8(0))
    return (energy = energy, amp_scale = amp_scale, sign_scale = sign_scale)
end

function replace_dataset!(path::AbstractString, dataset::AbstractString, value)
    h5open(path, "r+") do f
        haskey(f, dataset) && delete_object(f, dataset)
        write(f, dataset, value)
    end
end

@testset "forward stage" begin
    mktempdir() do dir
        make_synthetic(dir; nsta = 3)
        config = write_test_config(dir)

        r = run_stage_script(joinpath("scripts", "input.jl"), [config])
        @test r.ok

        db = joinpath(dir, "database.h5")
        status_dir = joinpath(dir, "status")
        plan0 = joinpath(status_dir, "plan_0.h5")
        inter0 = joinpath(status_dir, "intermediates_0.h5")

        # 2×2×2 SDR × 2 iso × 2 clvd × 4 locations × 1 freq × 3 durations = 384 virtual trials.
        plan = IO.Plan(
            Int32[1, 2],
            Int32[1, 2],
            Int32[1, 2],
            Int32[1, 2],
            Int32[1, 2],
            Int32[1, 2, 3, 4],
            Int32[1],
            Int32[1, 2, 3],
            Int32(0),
        )
        IO.write_plan(plan0, plan)
        N_trials = Int(Search.plan_n_trials(plan))
        @test N_trials == 384

        test_cuda = get(ENV, "FM_TEST_CUDA", "0") == "1"
        fwd = run_forward(db, plan0, inter0; backend = test_cuda ? "cpu" : nothing)
        @testset "run and immutable output" begin
            @test fwd.ok
            expected_backend = test_cuda ? "requested backend=cpu" : "requested backend=auto"
            @test occursin("$expected_backend, selected backend=cpu", fwd.stdout)
            @test !occursin("HDF5-DIAG", fwd.stderr)
            @test isempty(fwd.stderr)
            @test isfile(inter0)
            @test isempty(filter(f -> occursin(".tmp.", f), readdir(status_dir)))
        end

        fwd2 = run_forward(
            db,
            plan0,
            inter0;
            backend = "cpu",
            env = Dict("FM_FORWARD_BACKEND" => "cuda"),
        )
        @test fwd2.ok
        @test occursin("requested backend=cpu, selected backend=cpu", fwd2.stdout)

        # Read database inputs and precompute convolved reference GFs.
        h5open(db, "r") do f
            global _STRIKE = read(f["/paraspace/strike"])
            global _DIP = read(f["/paraspace/dip"])
            global _RAKE = read(f["/paraspace/rake"])
            global _ISO = read(f["/paraspace/iso"])
            global _CLVD = read(f["/paraspace/clvd"])
            global _DUR = read(f["/paraspace/duration"])
            global _DT = read(f["/station/dt"])[1]
            global _XCORR_INPUTS = Dict(
                key => begin
                    stf_pad = Int(read(f["/$key/stf_pad"]))
                    gfs_raw = Dict(loc => read(f["/$key/gf/$loc/1/gf"]) for loc in 1:4)
                    gfs_conv = Dict(
                        (loc, dur) => reference_convolve_gf(gfs_raw[loc], stf_pad, _DUR[dur], _DT) for loc in 1:4 for dur in 1:3
                    )
                    (
                        obs = read(f["/$key/obs/1/obs"]),
                        gfs = gfs_conv,
                        obs_norm2 = read(f["/$key/obs/1/obs_norm2"]),
                        stf_pad = stf_pad,
                    )
                end for key in ("XcorrP", "XcorrS")
            )
            global _NENT = length(_XCORR_INPUTS["XcorrS"].obs_norm2)
        end

        h5open(inter0, "r") do f
            @test read(f["/meta/N_trials"]) === Int64(N_trials)
            @test read(f["/meta/iteration"]) === Int32(0)
            global _INTERS = Dict(
                key => Dict(
                    ds => read(f["/intermediates/$key/$ds"]) for
                    ds in ("cc_max", "best_lag", "syn_energy", "amp_scale", "sign_scale")
                ) for key in ("XcorrP", "XcorrS")
            )
        end

        @testset "compact dtypes and output shapes" begin
            for key in ("XcorrP", "XcorrS")
                n_ent = length(_XCORR_INPUTS[key].obs_norm2)
                cc = _INTERS[key]["cc_max"]
                lag = _INTERS[key]["best_lag"]
                en = _INTERS[key]["syn_energy"]
                amp = _INTERS[key]["amp_scale"]
                sgn = _INTERS[key]["sign_scale"]
                @test size(cc) == (N_trials, n_ent)
                @test size(lag) == (N_trials, n_ent)
                @test size(en) == (N_trials, n_ent)
                @test size(amp) == (N_trials, n_ent)
                @test size(sgn) == (N_trials, n_ent)
                @test eltype(cc) == Float32
                @test eltype(lag) == Int16  # maxlag=150 > 127 and <= 32767
                @test eltype(en) == Float64
                @test eltype(amp) == Float64
                @test eltype(sgn) == Int8
                @test all(-1.0f0 .<= cc .<= 1.0f0)
                @test all(-150 .<= lag .<= 150)
            end
        end

        @testset "reference match (online STF + MT layout + non-DC + shifted epicenter)" begin
            max_dcc = 0.0
            max_dlag = 0
            for key in ("XcorrP", "XcorrS")
                inputs = _XCORR_INPUTS[key]
                inters = _INTERS[key]
                n_ent = length(inputs.obs_norm2)
                for t in 1:N_trials
                    dt_t = Search.decode_trial(plan, t)
                    gf3 = inputs.gfs[(Int(dt_t.location_idx), Int(dt_t.duration_idx))]
                    m = sdr_to_mt(
                        _STRIKE[dt_t.strike_idx],
                        _DIP[dt_t.dip_idx],
                        _RAKE[dt_t.rake_idx],
                        _ISO[dt_t.iso_idx],
                        _CLVD[dt_t.clvd_idx],
                    )
                    for ph in 1:n_ent
                        gf_mat = gf3[ph, :, :]
                        rb, rl = reference_cc(
                            vec(inputs.obs[ph, :]),
                            gf_mat,
                            m,
                            inputs.obs_norm2[ph],
                            150,
                        )
                        fb = Float64(inters["cc_max"][t, ph])
                        fl = Int(inters["best_lag"][t, ph])
                        @test rb ≈ fb atol = 1e-6
                        @test rl == fl
                        if key == "XcorrS"
                            max_dcc = max(max_dcc, abs(rb - fb))
                            max_dlag = max(max_dlag, abs(rl - fl))
                        end
                        ws = reference_waveform_scale(gf_mat, m)
                        @test inters["syn_energy"][t, ph] ≈ ws.energy rtol = 1e-9 atol = 1e-9
                        @test inters["amp_scale"][t, ph] ≈ ws.amp_scale rtol = 1e-9 atol = 1e-9
                        @test inters["sign_scale"][t, ph] == ws.sign_scale
                    end
                end
            end
            @test max_dcc < 1e-6
            @test max_dlag == 0
        end

        @testset "mid-loop failure leaves old output intact and removes temp file" begin
            mid_fail_out = joinpath(dir, "intermediates_mid_fail.h5")
            cp(inter0, mid_fail_out)
            marked_cc = h5open(f -> read(f["/intermediates/XcorrP/cc_max"]), mid_fail_out, "r")
            marked_cc[1] = 321.0f0
            replace_dataset!(mid_fail_out, "/intermediates/XcorrP/cc_max", marked_cc)

            mid_fail_db = joinpath(dir, "database_mid_fail.h5")
            cp(db, mid_fail_db)
            gf_bad = h5open(f -> read(f["/XcorrP/gf/2/1/gf"]), mid_fail_db, "r")
            gf_bad[1] = NaN
            replace_dataset!(mid_fail_db, "/XcorrP/gf/2/1/gf", gf_bad)

            mid_fail_run =
                run_forward(mid_fail_db, plan0, mid_fail_out; backend = test_cuda ? "cpu" : nothing)
            @test !mid_fail_run.ok
            @test occursin("XCorr Green function: non-finite value", mid_fail_run.stderr)
            @test isempty(filter(f -> occursin("intermediates_mid_fail.h5.tmp.", f), readdir(dir)))
            h5open(mid_fail_out, "r") do f
                @test read(f["/intermediates/XcorrP/cc_max"])[1] == 321.0f0
            end
        end

        global _CPU_F32_INTERS = Dict{Tuple{String, String}, Any}()
        @testset "CPU FP32 normalized parity" begin
            cpu_f32_out = joinpath(dir, "intermediates_cpu_fp32.h5")
            cpu_f32_run = run_forward(db, plan0, cpu_f32_out; backend = "cpu", precision = "fp32")
            @test cpu_f32_run.ok
            @test isempty(cpu_f32_run.stderr)
            @test occursin("selected backend=cpu, precision=fp32", cpu_f32_run.stdout)
            h5open(cpu_f32_out, "r") do f
                for key in ("XcorrP", "XcorrS")
                    cc = read(f["/intermediates/$key/cc_max"])
                    lag = read(f["/intermediates/$key/best_lag"])
                    energy = read(f["/intermediates/$key/syn_energy"])
                    amp = read(f["/intermediates/$key/amp_scale"])
                    sgn = read(f["/intermediates/$key/sign_scale"])
                    @test eltype(cc) == Float32
                    @test eltype(lag) == Int16
                    _CPU_F32_INTERS[(key, "cc_max")] = cc
                    _CPU_F32_INTERS[(key, "best_lag")] = lag
                    _CPU_F32_INTERS[(key, "syn_energy")] = energy
                    _CPU_F32_INTERS[(key, "amp_scale")] = amp
                    _CPU_F32_INTERS[(key, "sign_scale")] = sgn
                    @test all(isfinite, cc) && all(-1.0f0 .<= cc .<= 1.0f0)
                    @test maximum(abs.(Float64.(cc) .- Float64.(_INTERS[key]["cc_max"]))) <= 1e-5
                    @test isapprox(energy, _INTERS[key]["syn_energy"]; rtol = 1e-5, atol = 1e-9)
                    @test isapprox(amp, _INTERS[key]["amp_scale"]; rtol = 1e-5, atol = 1e-9)
                    @test count(lag .!= _INTERS[key]["best_lag"]) <= 2
                    @test count(sgn .!= _INTERS[key]["sign_scale"]) <= 2
                end
            end
        end

        if test_cuda
            @testset "CUDA parity" begin
                parity_datasets = ("cc_max", "best_lag", "syn_energy", "amp_scale", "sign_scale")
                for batch in (nothing, 1, 7, 8)
                    cuda_out = joinpath(dir, "intermediates_cuda_$(something(batch, "auto")).h5")
                    cuda_run =
                        run_forward(db, plan0, cuda_out; backend = "cuda", batch_trials = batch)
                    @test cuda_run.ok
                    @test occursin("selected backend=cuda", cuda_run.stdout)
                    h5open(cuda_out, "r") do f
                        for key in ("XcorrP", "XcorrS")
                            cc = read(f["/intermediates/$key/cc_max"])
                            lag = read(f["/intermediates/$key/best_lag"])
                            energy = read(f["/intermediates/$key/syn_energy"])
                            amp = read(f["/intermediates/$key/amp_scale"])
                            sgn = read(f["/intermediates/$key/sign_scale"])
                            @test eltype(cc) == Float32
                            @test eltype(lag) == Int16
                            @test eltype(energy) == Float64
                            @test eltype(amp) == Float64
                            @test eltype(sgn) == Int8
                            @test maximum(abs.(Float64.(cc) .- Float64.(_INTERS[key]["cc_max"]))) <=
                                  1e-6
                            @test lag == _INTERS[key]["best_lag"]
                            @test isapprox(
                                energy,
                                _INTERS[key]["syn_energy"];
                                rtol = 1e-9,
                                atol = 1e-9,
                            )
                            @test isapprox(amp, _INTERS[key]["amp_scale"]; rtol = 1e-9, atol = 1e-9)
                            @test sgn == _INTERS[key]["sign_scale"]
                        end
                    end
                end

                @testset "CUDA failure preserves old output and removes temp" begin
                    for failure_batch in (0, 1)
                        failed_out = joinpath(dir, "intermediates_cuda_fail_$failure_batch.h5")
                        cp(inter0, failed_out)
                        marked_cc = copy(_INTERS["XcorrP"]["cc_max"])
                        marked_cc[1] = Float32(123.0 + failure_batch)
                        replace_dataset!(failed_out, "/intermediates/XcorrP/cc_max", marked_cc)

                        failed = run_forward(
                            db,
                            plan0,
                            failed_out;
                            backend = "cuda",
                            batch_trials = 1,
                            env = Dict("FM_CUDA_TEST_FAIL_BATCH" => string(failure_batch)),
                        )
                        @test !failed.ok
                        @test occursin("injected CUDA batch failure", failed.stderr)
                        @test isempty(
                            filter(
                                f -> occursin("intermediates_cuda_fail_$failure_batch.h5.tmp.", f),
                                readdir(dir),
                            ),
                        )
                        h5open(failed_out, "r") do f
                            @test read(f["/intermediates/XcorrP/cc_max"])[1] ==
                                  Float32(123.0 + failure_batch)
                        end
                    end
                end

                @testset "CUDA FP32 parity" begin
                    for batch in (nothing, 7)
                        f32_out =
                            joinpath(dir, "intermediates_cuda_fp32_$(something(batch, "auto")).h5")
                        f32_run = run_forward(
                            db,
                            plan0,
                            f32_out;
                            backend = "cuda",
                            precision = "fp32",
                            batch_trials = batch,
                        )
                        @test f32_run.ok
                        @test isempty(f32_run.stderr)
                        @test occursin("selected backend=cuda, precision=fp32", f32_run.stdout)
                        h5open(f32_out, "r") do f
                            for key in ("XcorrP", "XcorrS")
                                cc = read(f["/intermediates/$key/cc_max"])
                                lag = read(f["/intermediates/$key/best_lag"])
                                energy = read(f["/intermediates/$key/syn_energy"])
                                amp = read(f["/intermediates/$key/amp_scale"])
                                sgn = read(f["/intermediates/$key/sign_scale"])
                                @test all(isfinite, cc) && all(-1.0f0 .<= cc .<= 1.0f0)
                                @test maximum(
                                    abs.(Float64.(cc) .- Float64.(_INTERS[key]["cc_max"])),
                                ) <= 1e-5
                                @test isapprox(
                                    energy,
                                    _INTERS[key]["syn_energy"];
                                    rtol = 1e-5,
                                    atol = 1e-9,
                                )
                                @test isapprox(
                                    amp,
                                    _INTERS[key]["amp_scale"];
                                    rtol = 1e-5,
                                    atol = 1e-9,
                                )
                                @test count(lag .!= _INTERS[key]["best_lag"]) <= 2
                                @test count(sgn .!= _INTERS[key]["sign_scale"]) <= 2
                                @test maximum(
                                    abs.(
                                        Float64.(cc) .- Float64.(_CPU_F32_INTERS[(key, "cc_max")]),
                                    ),
                                ) <= 1e-5
                            end
                        end
                    end
                end
            end
        end

        @testset "preflight rejects invalid input" begin
            tmp_out = joinpath(dir, "intermediates_should_not_exist.h5")

            bad_nt_plan = joinpath(dir, "plan_bad_nt.h5")
            cp(plan0, bad_nt_plan)
            replace_dataset!(bad_nt_plan, "/plan/N_trials", Int64(N_trials + 1))
            @test !run_forward(db, bad_nt_plan, tmp_out).ok

            bad_loc_plan = joinpath(dir, "plan_bad_loc.h5")
            cp(plan0, bad_loc_plan)
            replace_dataset!(bad_loc_plan, "/plan/location_indices", Int32[0, 1])
            replace_dataset!(bad_loc_plan, "/plan/N_trials", Int64(N_trials ÷ 2))
            @test !run_forward(db, bad_loc_plan, tmp_out).ok

            bad_iso_db = joinpath(dir, "database_bad_iso.h5")
            cp(db, bad_iso_db)
            replace_dataset!(bad_iso_db, "/paraspace/iso", [0.0, 1.5])
            bad_iso_run = run_forward(bad_iso_db, plan0, tmp_out)
            @test !bad_iso_run.ok
            @test occursin("/paraspace/iso value out of range", bad_iso_run.stderr)

            bad_clvd_db = joinpath(dir, "database_bad_clvd.h5")
            cp(db, bad_clvd_db)
            replace_dataset!(bad_clvd_db, "/paraspace/clvd", [0.0, -0.6])
            bad_clvd_run = run_forward(bad_clvd_db, plan0, tmp_out)
            @test !bad_clvd_run.ok
            @test occursin("/paraspace/clvd value out of range", bad_clvd_run.stderr)

            bad_pad_db = joinpath(dir, "database_bad_pad.h5")
            cp(db, bad_pad_db)
            replace_dataset!(bad_pad_db, "/XcorrP/stf_pad", Int32(5))
            bad_pad_run = run_forward(bad_pad_db, plan0, tmp_out)
            @test !bad_pad_run.ok
            @test occursin("requires stf_pad >=", bad_pad_run.stderr)

            mismatch_db = joinpath(dir, "database_config_mismatch.h5")
            cp(db, mismatch_db)
            replace_dataset!(mismatch_db, "/config/XcorrP/max_lag_periods", 4.0)
            mismatch_run = run_forward(mismatch_db, plan0, tmp_out)
            @test !mismatch_run.ok
            @test occursin("XCorr configuration mismatch", mismatch_run.stderr)

            dt_mismatch_db = joinpath(dir, "database_dt_mismatch.h5")
            cp(db, dt_mismatch_db)
            station_idx, station_dt = h5open(dt_mismatch_db, "r") do f
                read(f["/XcorrP/station_idx"]), read(f["/station/dt"])
            end
            station_dt[station_idx[1]] *= 2
            replace_dataset!(dt_mismatch_db, "/station/dt", station_dt)
            dt_mismatch_run = run_forward(dt_mismatch_db, plan0, tmp_out)
            @test !dt_mismatch_run.ok
            @test occursin("sampling interval mismatch", dt_mismatch_run.stderr)

            missing_gf_db = joinpath(dir, "database_missing_gf.h5")
            cp(db, missing_gf_db)
            h5open(missing_gf_db, "r+") do f
                delete_object(f, "/XcorrP/gf/1/1/gf")
            end
            missing_gf_run = run_forward(missing_gf_db, plan0, tmp_out)
            @test !missing_gf_run.ok
            @test occursin("DataCache: missing /XcorrP/gf/1/1/gf", missing_gf_run.stderr)

            nan_db = joinpath(dir, "database_nan.h5")
            cp(db, nan_db)
            obs_p = h5open(f -> read(f["/XcorrP/obs/1/obs"]), nan_db, "r")
            obs_p[1] = NaN
            replace_dataset!(nan_db, "/XcorrP/obs/1/obs", obs_p)
            nan_run = run_forward(nan_db, plan0, tmp_out)
            @test !nan_run.ok
            @test occursin("XCorr observation: non-finite value", nan_run.stderr)

            window_db = joinpath(dir, "database_window_mismatch.h5")
            cp(db, window_db)
            gf_p = h5open(f -> read(f["/XcorrP/gf/1/1/gf"]), window_db, "r")
            replace_dataset!(window_db, "/XcorrP/gf/1/1/gf", gf_p[:, :, 1:(end - 1)])
            window_run = run_forward(window_db, plan0, tmp_out)
            @test !window_run.ok
            @test occursin("invalid shape for /XcorrP/gf/1/1/gf", window_run.stderr)

            @test !isfile(tmp_out)
        end
    end
end

@testset "adaptive Int8 best_lag when maxlag <= 127" begin
    mktempdir() do dir
        make_synthetic(dir; nsta = 3)
        config = write_test_config(dir)
        cfg = read(config, String)
        # maxlag = 2.0 / 2.0 / 0.01 = 100 <= 127 -> Int8
        cfg = replace(cfg, "maxlag = 3" => "maxlag = 2")
        write(config, cfg)
        @test run_stage_script(joinpath("scripts", "input.jl"), [config]).ok
        db = joinpath(dir, "database.h5")
        plan0 = joinpath(dir, "status", "plan_0.h5")
        inter0 = joinpath(dir, "status", "intermediates_0.h5")
        IO.write_plan(
            plan0,
            IO.Plan(
                Int32[1, 2],
                Int32[1],
                Int32[1],
                Int32[1],
                Int32[1],
                Int32[2],
                Int32[1],
                Int32[2],
                Int32(0),
            ),
        )
        fwd = run_forward(db, plan0, inter0)
        @test fwd.ok
        @test occursin("XcorrP:int8", fwd.stdout)
        h5open(inter0, "r") do f
            for key in ("XcorrP", "XcorrS")
                @test eltype(read(f["/intermediates/$key/cc_max"])) == Float32
                @test eltype(read(f["/intermediates/$key/best_lag"])) == Int8
            end
        end
    end
end

@testset "window-clamp regression (maxlag past half window)" begin
    mktempdir() do dir
        make_synthetic(dir; nsta = 3)
        config = write_test_config(dir)
        cfg = read(config, String)
        cfg = replace(cfg, "maxlag = 3" => "maxlag = 6")
        write(config, cfg)

        @test run_stage_script(joinpath("scripts", "input.jl"), [config]).ok
        db = joinpath(dir, "database.h5")
        plan0 = joinpath(dir, "status", "plan_0.h5")
        inter0 = joinpath(dir, "status", "intermediates_0.h5")
        plan = IO.Plan(
            Int32[1, 2],
            Int32[1, 2],
            Int32[1, 2],
            Int32[1, 2],
            Int32[1, 2],
            Int32[1, 2, 3, 4],
            Int32[1],
            Int32[1, 2, 3],
            Int32(0),
        )
        IO.write_plan(plan0, plan)
        N_trials = Int(Search.plan_n_trials(plan))
        @test run_forward(db, plan0, inter0).ok

        h5open(db, "r") do f
            stf_pad = Int(read(f["/XcorrS/stf_pad"]))
            dt = read(f["/station/dt"])[1]
            dur_vals = read(f["/paraspace/duration"])
            global _GFS_CL = Dict(
                (loc, dur) => reference_convolve_gf(
                    read(f["/XcorrS/gf/$loc/1/gf"]),
                    stf_pad,
                    dur_vals[dur],
                    dt,
                ) for loc in 1:4 for dur in 1:3
            )
            global _OBS_CL = read(f["/XcorrS/obs/1/obs"])
            global _OBSN2_CL = read(f["/XcorrS/obs/1/obs_norm2"])
            global _STRIKE_CL = read(f["/paraspace/strike"])
            global _DIP_CL = read(f["/paraspace/dip"])
            global _RAKE_CL = read(f["/paraspace/rake"])
            global _ISO_CL = read(f["/paraspace/iso"])
            global _CLVD_CL = read(f["/paraspace/clvd"])
        end
        h5open(inter0, "r") do f
            global _CC_CL = read(f["/intermediates/XcorrS/cc_max"])
            global _LAG_CL = read(f["/intermediates/XcorrS/best_lag"])
        end

        n_ent = size(_CC_CL, 2)
        @test extrema(_LAG_CL) ⊆ (-250:250)
        @test eltype(_LAG_CL) == Int16
        @test all(-1.0f0 .<= _CC_CL .<= 1.0f0)
        max_dcc = 0.0
        for t in 1:N_trials
            dt_t = Search.decode_trial(plan, t)
            gf3 = _GFS_CL[(Int(dt_t.location_idx), Int(dt_t.duration_idx))]
            m = sdr_to_mt(
                _STRIKE_CL[dt_t.strike_idx],
                _DIP_CL[dt_t.dip_idx],
                _RAKE_CL[dt_t.rake_idx],
                _ISO_CL[dt_t.iso_idx],
                _CLVD_CL[dt_t.clvd_idx],
            )
            for ph in 1:n_ent
                rb, rl = reference_cc(vec(_OBS_CL[ph, :]), gf3[ph, :, :], m, _OBSN2_CL[ph], 250)
                @test rb ≈ Float64(_CC_CL[t, ph]) atol = 1e-6
                @test rl == Int(_LAG_CL[t, ph])
                max_dcc = max(max_dcc, abs(rb - Float64(_CC_CL[t, ph])))
            end
        end
        @test max_dcc < 1e-6
    end
end

@testset "multi-band independent XCorr groups (CPU FP64/FP32 and optional CUDA)" begin
    mktempdir() do dir
        make_synthetic(dir; nsta = 3, npts = 4000)
        config = write_test_config(dir)
        cfg = read(config, String)
        cfg = replace(cfg, "nt = 2000" => "nt = 4000")
        obj_start = findfirst("p_observed = ", cfg)
        obj_end = findfirst("Config.freq_bands()", cfg)
        new_objs = """
        p_hi_obs = observed(P; band = (0.5, 2.0), window = (-2, 8), filter_order = 4)
        p_hi_syn = synthetic(P; band = (0.5, 2.0), window = (-2, 8), filter_order = 4)
        p_lo_obs = observed(P; band = (0.1, 0.5), window = (-0.5, 2.5), filter_order = 4)
        p_lo_syn = synthetic(P; band = (0.1, 0.5), window = (-0.5, 2.5), filter_order = 4)
        s_lo_obs = observed(S; band = (0.1, 0.5), window = (-0.5, 2.5), filter_order = 4)
        s_lo_syn = synthetic(S; band = (0.1, 0.5), window = (-0.5, 2.5), filter_order = 4)

        Config.@objective XcorrP_hi = 1 - maxCC(p_hi_obs, p_hi_syn; maxlag = 3)
        Config.@objective XcorrP_lo = 1 - maxCC(p_lo_obs, p_lo_syn; maxlag = 1.5)
        Config.@objective XcorrS = 1 - maxCC(s_lo_obs, s_lo_syn; maxlag = 1.5)
        Config.@objective Psr_cross =
            abs2(log(rms(s_lo_obs) / rms(p_hi_obs)) - log(rms(s_lo_syn) / rms(p_hi_syn)))
        p_signed = ampScale(p_hi_obs) * signScale(p_hi_obs)
        p_syn_signed = ampScale(p_hi_syn) * signScale(p_hi_syn)
        Config.@objective PolarityP =
            abs(p_signed / energy(p_signed)^0.5 - p_syn_signed / energy(p_syn_signed)^0.5)

        """
        cfg = cfg[1:(first(obj_start) - 1)] * new_objs * cfg[first(obj_end):end]
        cfg = replace(
            cfg,
            r"Config\.freq_bands\(\) = .*" => "Config.freq_bands() = [(0.1, 0.5), (0.5, 2.0)]",
        )
        write(config, cfg)

        @test run_stage_script(joinpath("scripts", "input.jl"), [config]).ok
        db = joinpath(dir, "database.h5")
        plan0 = joinpath(dir, "status", "plan_0.h5")
        inter0 = joinpath(dir, "status", "intermediates_0.h5")
        plan = IO.Plan(
            Int32[1, 2],
            Int32[1, 2],
            Int32[1, 2],
            Int32[1],
            Int32[1],
            Int32[1, 2],
            Int32[1],
            Int32[1, 2],
            Int32(0),
        )
        IO.write_plan(plan0, plan)
        N_trials = Int(Search.plan_n_trials(plan))

        group_specs = [("XcorrP_hi", 150, 501), ("XcorrP_lo", 300, 601), ("XcorrS", 300, 601)]

        ref_data = h5open(db, "r") do f
            dt = read(f["/station/dt"])[1]
            durs = read(f["/paraspace/duration"])
            (
                strike = read(f["/paraspace/strike"]),
                dip = read(f["/paraspace/dip"]),
                rake = read(f["/paraspace/rake"]),
                iso = read(f["/paraspace/iso"]),
                clvd = read(f["/paraspace/clvd"]),
                obs = Dict(key => read(f["/$key/obs/1/obs"]) for (key, _, _) in group_specs),
                obsn2 = Dict(
                    key => read(f["/$key/obs/1/obs_norm2"]) for (key, _, _) in group_specs
                ),
                gfs = Dict(
                    (key, loc, dur) => reference_convolve_gf(
                        read(f["/$key/gf/$loc/1/gf"]),
                        Int(read(f["/$key/stf_pad"])),
                        durs[dur],
                        dt,
                    ) for (key, _, _) in group_specs for loc in 1:2 for dur in 1:2
                ),
            )
        end
        for (key, _, expected_nt) in group_specs
            @test size(ref_data.obs[key], 2) == expected_nt
        end

        @test run_forward(db, plan0, inter0; backend = "cpu", precision = "fp64").ok
        cpu64_cc = Dict{String, Matrix{Float32}}()
        h5open(inter0, "r") do f
            for (key, maxlag, _) in group_specs
                cc = read(f["/intermediates/$key/cc_max"])
                lag = read(f["/intermediates/$key/best_lag"])
                en = read(f["/intermediates/$key/syn_energy"])
                amp = read(f["/intermediates/$key/amp_scale"])
                sgn = read(f["/intermediates/$key/sign_scale"])
                cpu64_cc[key] = cc
                n_ent = size(cc, 2)
                @test size(cc) == (N_trials, n_ent)
                for t in 1:N_trials
                    dt_t = Search.decode_trial(plan, t)
                    mt = sdr_to_mt(
                        ref_data.strike[dt_t.strike_idx],
                        ref_data.dip[dt_t.dip_idx],
                        ref_data.rake[dt_t.rake_idx],
                        ref_data.iso[dt_t.iso_idx],
                        ref_data.clvd[dt_t.clvd_idx],
                    )
                    for ph in 1:n_ent
                        rb, rl = reference_cc(
                            vec(ref_data.obs[key][ph, :]),
                            ref_data.gfs[(key, Int(dt_t.location_idx), Int(dt_t.duration_idx))][
                                ph,
                                :,
                                :,
                            ],
                            mt,
                            ref_data.obsn2[key][ph],
                            min(maxlag, (size(ref_data.obs[key], 2) - 1) ÷ 2),
                        )
                        ws = reference_waveform_scale(
                            ref_data.gfs[(key, Int(dt_t.location_idx), Int(dt_t.duration_idx))][
                                ph,
                                :,
                                :,
                            ],
                            mt,
                        )
                        @test Float64(cc[t, ph]) ≈ rb atol = 1e-6
                        @test Int(lag[t, ph]) == rl
                        @test en[t, ph] ≈ ws.energy rtol = 1e-9 atol = 1e-9
                        @test amp[t, ph] ≈ ws.amp_scale rtol = 1e-9 atol = 1e-9
                        @test sgn[t, ph] == ws.sign_scale
                    end
                end
            end
        end

        out_f32 = joinpath(dir, "status", "intermediates_mb_f32.h5")
        @test run_forward(db, plan0, out_f32; backend = "cpu", precision = "fp32").ok
        h5open(out_f32, "r") do f
            for (key, _, _) in group_specs
                @test Float64.(read(f["/intermediates/$key/cc_max"])) ≈ Float64.(cpu64_cc[key]) atol =
                    1e-5 rtol = 1e-5
            end
        end

        if get(ENV, "FM_TEST_CUDA", "0") == "1"
            out_gpu = joinpath(dir, "status", "intermediates_mb_gpu.h5")
            @test run_forward(db, plan0, out_gpu; backend = "cuda", precision = "fp64").ok
            h5open(out_gpu, "r") do f
                for (key, _, _) in group_specs
                    @test Float64.(read(f["/intermediates/$key/cc_max"])) ≈ Float64.(cpu64_cc[key]) atol =
                        1e-6 rtol = 1e-6
                end
            end
        end
    end
end

@testset "multi-band candidate frequency search (freq_indices = [1, 2])" begin
    mktempdir() do dir
        make_synthetic(dir; nsta = 3, npts = 4000)
        config = write_test_config(dir)
        cfg = read(config, String)
        cfg = replace(cfg, "nt = 2000" => "nt = 4000")
        cfg = replace(cfg, "band = (0.5, 2.0)" => "band = [(0.2, 0.8), (0.5, 2.0)]")
        cfg = replace(
            cfg,
            r"Config\.freq_bands\(\) = .*" => "Config.freq_bands() = [(0.2, 0.8), (0.5, 2.0)]",
        )
        cfg = replace(cfg, r"Config\.durations\(\) = .*" => "Config.durations() = [0.2]")
        write(config, cfg)

        @test run_stage_script(joinpath("scripts", "input.jl"), [config]).ok
        db = joinpath(dir, "database.h5")
        strategy0 = joinpath(dir, "status", "strategy_0.h5")
        plan0 = joinpath(dir, "status", "plan_0.h5")
        inter0 = joinpath(dir, "status", "intermediates_0.h5")

        @test IO.read_strategy(strategy0).freq_indices == Int32[1, 2]
        plan = IO.Plan(
            Int32[1, 2],
            Int32[1, 2],
            Int32[1],
            Int32[1],
            Int32[1],
            Int32[2],
            Int32[1, 2],
            Int32[1],
            Int32(0),
        )
        IO.write_plan(plan0, plan)
        N_trials = Int(Search.plan_n_trials(plan))
        @test run_forward(db, plan0, inter0; backend = "cpu", precision = "fp64").ok

        h5open(db, "r") do fdb
            strike = read(fdb["/paraspace/strike"])
            dip = read(fdb["/paraspace/dip"])
            rake = read(fdb["/paraspace/rake"])
            iso = read(fdb["/paraspace/iso"])
            clvd = read(fdb["/paraspace/clvd"])
            durs = read(fdb["/paraspace/duration"])
            dt = read(fdb["/station/dt"])[1]
            stf_pad = Int(read(fdb["/XcorrP/stf_pad"]))
            obs1 = read(fdb["/XcorrP/obs/1/obs"])
            obs2 = read(fdb["/XcorrP/obs/2/obs"])
            @test size(obs1, 2) == 1251
            @test size(obs2, 2) == 501
            obsn1 = read(fdb["/XcorrP/obs/1/obs_norm2"])
            obsn2 = read(fdb["/XcorrP/obs/2/obs_norm2"])
            gf1 = reference_convolve_gf(read(fdb["/XcorrP/gf/2/1/gf"]), stf_pad, durs[1], dt)
            gf2 = reference_convolve_gf(read(fdb["/XcorrP/gf/2/2/gf"]), stf_pad, durs[1], dt)
            h5open(inter0, "r") do fst
                cc = read(fst["/intermediates/XcorrP/cc_max"])
                lag = read(fst["/intermediates/XcorrP/best_lag"])
                for t in 1:N_trials
                    dt_t = Search.decode_trial(plan, t)
                    mt = sdr_to_mt(
                        strike[dt_t.strike_idx],
                        dip[dt_t.dip_idx],
                        rake[dt_t.rake_idx],
                        iso[dt_t.iso_idx],
                        clvd[dt_t.clvd_idx],
                    )
                    obs_m, obsn_v, gf_a, maxlag =
                        dt_t.freq_idx == 1 ? (obs1, obsn1, gf1, 375) : (obs2, obsn2, gf2, 150)
                    for ph in 1:size(cc, 2)
                        rb, rl =
                            reference_cc(vec(obs_m[ph, :]), gf_a[ph, :, :], mt, obsn_v[ph], maxlag)
                        @test Float64(cc[t, ph]) ≈ rb atol = 1e-6
                        @test Int(lag[t, ph]) == rl
                    end
                end
            end
        end
    end
end
