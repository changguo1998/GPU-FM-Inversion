# forward_test.jl — Stage 3 (forward C++ kernel) tests.
#
# Runs `forward` on a small hand-built trial set (108–216, NOT the full 455,544
# grid) and checks `cc_max`/`best_lag` against an independent Julia reference
# recomputing the XCorr math from the stored obs/GF windows (same kernel
# definitions: window-internal zero-padded shifts, per-lag normalization) —
# validating MT layout and lag handling exactly. Also asserts `/intermediates`
# idempotence (a re-run over the same status file replaces cleanly).
#
# Usage:
#   julia --project=. tests/stages/forward_test.jl

using Test
using HDF5

using IO, Search

include("test_util.jl")

@testset "forward CLI validation" begin
    exe = forward_executable()

    missing = run_cmd(Cmd([exe]))
    @test !missing.ok
    @test occursin("Usage: forward", missing.stderr)

    unknown = run_cmd(Cmd([exe, "--unknown", "database.h5", "status.h5"]))
    @test !unknown.ok
    @test occursin("unknown option", unknown.stderr)

    invalid_backend = run_cmd(Cmd([exe, "--backend", "invalid", "database.h5", "status.h5"]))
    @test !invalid_backend.ok
    @test occursin("invalid backend", invalid_backend.stderr)

    invalid_precision = run_cmd(Cmd([exe, "--precision", "fp16", "database.h5", "status.h5"]))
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
                "status.h5",
            ]),
        )
        @test !invalid_batch.ok
        @test occursin("positive integer", invalid_batch.stderr)
    end

    if get(ENV, "FM_TEST_CUDA", "0") != "1"
        cuda = run_cmd(Cmd([exe, "--backend", "cuda", "database.h5", "status.h5"]))
        @test !cuda.ok
        @test occursin("CUDA backend not compiled", cuda.stderr)
    else
        hidden_auto = run_cmd(
            addenv(
                Cmd([exe, "--backend", "auto", "database.h5", "status.h5"]),
                "CUDA_VISIBLE_DEVICES" => "",
            ),
        )
        @test !hidden_auto.ok
        @test occursin("selected backend=cpu", hidden_auto.stdout)

        hidden_cuda = run_cmd(
            addenv(
                Cmd([exe, "--backend", "cuda", "database.h5", "status.h5"]),
                "CUDA_VISIBLE_DEVICES" => "",
            ),
        )
        @test !hidden_cuda.ok
        @test occursin("no CUDA device available", hidden_cuda.stderr)

        probe_error = run_cmd(
            addenv(
                Cmd([exe, "--backend", "auto", "database.h5", "status.h5"]),
                "FM_CUDA_TEST_PROBE_ERROR" => "1",
            ),
        )
        @test !probe_error.ok
        @test occursin("injected CUDA initialization failure", probe_error.stderr)
        @test !occursin("selected backend=cpu", probe_error.stdout)
    end

    cpu_batch = run_cmd(
        Cmd([exe, "--backend", "cpu", "--cuda-batch-trials", "1", "database.h5", "status.h5"]),
    )
    @test !cpu_batch.ok
    @test occursin("requires CUDA backend", cpu_batch.stderr)
end

# ── Independent Julia reference: replicate the C++ XCorr math ─────────────
# cc_norm[lag] = (mᵀ·dot_lag) / sqrt(obs_n2 · mᵀ·synamp_lag·m)
#   dot_lag[c] = Σ_t obs[t+lag]·gf[t,c]
#   synamp_lag = Σ_t gf[t−lag,a]·gf[t−lag,b] (GF shifted by −lag)
# zero-padded shifts; lag ∈ [−maxlag, +maxlag].

"""
    reference_cc(obs, gf_mat, m, obs_n2, maxlag) -> (cc_max, best_lag)

Recompute one (phase, trial) XCorr pair exactly as the C++ kernel does.
`gf_mat` is [6, N] (component × time); `obs` is [N].
"""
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
        # per-lag synamp (GF shifted by -lag) quadratic form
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
        # per-lag dot (obs shifted by +lag, GF fixed)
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

"""
    reference_waveform_scale(gf_mat, m) -> (energy, amp_scale, sign_scale)

Recompute center-lag synthetic energy, half peak-to-peak amplitude, and the sign
of the earlier extremum in exact component order `c = 1:6`.
"""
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
        delete_object(f, dataset)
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
        mkpath(status_dir)
        status0 = joinpath(status_dir, "status_0.h5")
        mv(joinpath(dir, "status_0.h5"), status0)

        # ── Small trial set: 2×2×2 SDR × 2 iso × 2 clvd × 4 locations × 1 freq × 3 durations = 384 ──
        strat = IO.Strategy(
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
        generated_trials = Search.generate_trials(strat)
        status_contiguous = joinpath(status_dir, "status_contiguous.h5")
        cp(status0, status_contiguous)
        IO.write_trials(status_contiguous, generated_trials)
        order =
            vcat(2:2:length(generated_trials.strike_idx), 1:2:length(generated_trials.strike_idx))
        trials = IO.TrialSet(
            generated_trials.strike_idx[order],
            generated_trials.dip_idx[order],
            generated_trials.rake_idx[order],
            generated_trials.iso_idx[order],
            generated_trials.clvd_idx[order],
            generated_trials.location_idx[order],
            generated_trials.freq_idx[order],
            generated_trials.duration_idx[order],
        )
        IO.write_trials(status0, trials)
        N_trials = length(trials.strike_idx)
        @test N_trials == 384
        status_template = joinpath(status_dir, "status_template.h5")
        cp(status0, status_template)

        # ── Run forward (twice: schema + idempotence) ──
        test_cuda = get(ENV, "FM_TEST_CUDA", "0") == "1"
        fwd = run_forward(db, status0; backend = test_cuda ? "cpu" : nothing)
        @testset "run" begin
            @test fwd.ok
            expected_backend = test_cuda ? "requested backend=cpu" : "requested backend=auto"
            @test occursin("$expected_backend, selected backend=cpu", fwd.stdout)
            @test !occursin("HDF5-DIAG", fwd.stderr)  # no H5Lexists noise
            @test isempty(fwd.stderr)                 # clean stderr
            @test isfile(status0)
        end
        fwd2 = run_forward(db, status0; backend = "cpu", env = Dict("FM_FORWARD_BACKEND" => "cuda"))
        @test fwd2.ok  # idempotent rewrite
        @test occursin("requested backend=cpu, selected backend=cpu", fwd2.stdout)
        h5open(status0, "r") do f
            @test !haskey(f, "/intermediates.__tmp__")
            @test !haskey(f, "/intermediates.__backup__")
        end

        # ── Read database intermediates for the reference ──
        h5open(db, "r") do f
            global _XCORR_INPUTS = Dict(
                key => (
                    obs = read(f["/$key/obs/1/obs"]),
                    gfs = Dict(
                        (loc, duration) => read(f["/$key/gf/$loc/1/$duration/gf"]) for
                        loc in 1:4 for duration in 1:3
                    ),
                    obs_norm2 = read(f["/$key/obs/1/obs_norm2"]),
                ) for key in ("XcorrP", "XcorrS")
            )
            global _STRIKE = read(f["/paraspace/strike"])
            global _DIP = read(f["/paraspace/dip"])
            global _RAKE = read(f["/paraspace/rake"])
            global _ISO = read(f["/paraspace/iso"])
            global _CLVD = read(f["/paraspace/clvd"])
            global _NENT = length(_XCORR_INPUTS["XcorrS"].obs_norm2)
        end

        h5open(status0, "r") do f
            global _CC = read(f["/intermediates/XcorrS/cc_max"])
            global _LAG = read(f["/intermediates/XcorrS/best_lag"])
            global _INTERS = Dict(
                key => Dict(
                    ds => read(f["/intermediates/$key/$ds"]) for
                    ds in ("cc_max", "best_lag", "syn_energy", "amp_scale", "sign_scale")
                ) for key in ("XcorrP", "XcorrS")
            )
            global _TS = read(f["/trials/strike_idx"])
            global _TD = read(f["/trials/dip_idx"])
            global _TR = read(f["/trials/rake_idx"])
            global _TISO = read(f["/trials/iso_idx"])
            global _TCLVD = read(f["/trials/clvd_idx"])
            global _TLOC = read(f["/trials/location_idx"])
            global _TDURATION = read(f["/trials/duration_idx"])
        end

        @testset "contiguous vs shuffled parity" begin
            fwd_contig = run_forward(db, status_contiguous; backend = test_cuda ? "cpu" : nothing)
            @test fwd_contig.ok
            @test isempty(fwd_contig.stderr)
            h5open(status_contiguous, "r") do f
                for key in ("XcorrP", "XcorrS"),
                    ds in ("cc_max", "best_lag", "syn_energy", "amp_scale", "sign_scale")

                    contig = read(f["/intermediates/$key/$ds"])
                    @test contig[order, :] == _INTERS[key][ds]
                end
            end
        end

        @testset "heterogeneous non-shared-MT streaming" begin
            # Contiguous slices with different lengths (32 then 16) force !shared_mt_grid + streaming.
            keep = vcat(1:32, 33:48)
            hetero_trials = IO.TrialSet(
                generated_trials.strike_idx[keep],
                generated_trials.dip_idx[keep],
                generated_trials.rake_idx[keep],
                generated_trials.iso_idx[keep],
                generated_trials.clvd_idx[keep],
                generated_trials.location_idx[keep],
                generated_trials.freq_idx[keep],
                generated_trials.duration_idx[keep],
            )
            status_hetero = joinpath(status_dir, "status_hetero.h5")
            cp(status0, status_hetero)
            h5open(status_hetero, "r+") do f
                haskey(f, "/intermediates") && delete_object(f, "/intermediates")
            end
            IO.write_trials(status_hetero, hetero_trials)

            fwd_hetero = run_forward(db, status_hetero; backend = test_cuda ? "cpu" : nothing)
            @test fwd_hetero.ok
            @test isempty(fwd_hetero.stderr)
            @test occursin("streaming=1, shared_mt=0", fwd_hetero.stdout)

            h5open(status_hetero, "r") do f
                for key in ("XcorrP", "XcorrS")
                    inputs = _XCORR_INPUTS[key]
                    cc = read(f["/intermediates/$key/cc_max"])
                    lag = read(f["/intermediates/$key/best_lag"])
                    energy = read(f["/intermediates/$key/syn_energy"])
                    amp = read(f["/intermediates/$key/amp_scale"])
                    sgn = read(f["/intermediates/$key/sign_scale"])
                    @test size(cc) == (length(keep), length(inputs.obs_norm2))
                    for t in eachindex(keep)
                        gf3 = inputs.gfs[(
                            Int(hetero_trials.location_idx[t]),
                            Int(hetero_trials.duration_idx[t]),
                        )]
                        m = sdr_to_mt(
                            _STRIKE[hetero_trials.strike_idx[t]],
                            _DIP[hetero_trials.dip_idx[t]],
                            _RAKE[hetero_trials.rake_idx[t]],
                            _ISO[hetero_trials.iso_idx[t]],
                            _CLVD[hetero_trials.clvd_idx[t]],
                        )
                        for ph in eachindex(inputs.obs_norm2)
                            rb, rl = reference_cc(
                                vec(inputs.obs[ph, :]),
                                gf3[ph, :, :],
                                m,
                                inputs.obs_norm2[ph],
                                150,
                            )
                            @test cc[t, ph] ≈ rb atol = 1e-9
                            @test lag[t, ph] == rl
                            ws = reference_waveform_scale(gf3[ph, :, :], m)
                            @test energy[t, ph] ≈ ws.energy rtol = 1e-9 atol = 1e-9
                            @test amp[t, ph] ≈ ws.amp_scale rtol = 1e-9 atol = 1e-9
                            @test sgn[t, ph] == ws.sign_scale
                        end
                    end
                end
            end
        end

        @testset "streaming mid-loop failure cleans temp group" begin
            mid_fail_status = joinpath(dir, "status_stream_mid_fail.h5")
            cp(status_contiguous, mid_fail_status)
            marked_cc = h5open(mid_fail_status, "r") do f
                read(f["/intermediates/XcorrP/cc_max"])
            end
            marked_cc[1] = 321.0
            replace_dataset!(mid_fail_status, "/intermediates/XcorrP/cc_max", marked_cc)

            mid_fail_db = joinpath(dir, "database_stream_mid_fail.h5")
            cp(db, mid_fail_db)
            gf_bad = h5open(mid_fail_db, "r") do f
                read(f["/XcorrP/gf/1/1/2/gf"])
            end
            gf_bad[1] = NaN
            replace_dataset!(mid_fail_db, "/XcorrP/gf/1/1/2/gf", gf_bad)

            mid_fail_run =
                run_forward(mid_fail_db, mid_fail_status; backend = test_cuda ? "cpu" : nothing)
            @test !mid_fail_run.ok
            @test occursin("XCorr Green function: non-finite value", mid_fail_run.stderr)
            h5open(mid_fail_status, "r") do f
                @test read(f["/intermediates/XcorrP/cc_max"])[1] == 321.0
                @test !haskey(f, "/intermediates.__tmp__")
                @test !haskey(f, "/intermediates.__backup__")
            end
        end

        @testset "output shapes" begin
            @test size(_CC) == (N_trials, _NENT)  # HDF5.jl reads C-order [N,phases]
            @test size(_LAG) == (N_trials, _NENT)
            @test all(-1.0 .<= _CC .<= 1.0)
            @test all(-150 .<= _LAG .<= 150)
            for key in ("XcorrP", "XcorrS")
                n_ent = length(_XCORR_INPUTS[key].obs_norm2)
                @test size(_INTERS[key]["syn_energy"]) == (N_trials, n_ent)
                @test size(_INTERS[key]["amp_scale"]) == (N_trials, n_ent)
                @test size(_INTERS[key]["sign_scale"]) == (N_trials, n_ent)
                @test eltype(_INTERS[key]["syn_energy"]) == Float64
                @test eltype(_INTERS[key]["amp_scale"]) == Float64
                @test eltype(_INTERS[key]["sign_scale"]) == Int8
            end
        end

        @testset "reference match (kernel math + MT layout + non-DC + shifted epicenter)" begin
            max_dcc = 0.0
            max_dlag = 0
            for key in ("XcorrP", "XcorrS")
                inputs = _XCORR_INPUTS[key]
                inters = _INTERS[key]
                n_ent = length(inputs.obs_norm2)
                for t in 1:N_trials
                    loc = Int(_TLOC[t])
                    gf3 = inputs.gfs[(loc, Int(_TDURATION[t]))]
                    m = sdr_to_mt(
                        _STRIKE[_TS[t]],
                        _DIP[_TD[t]],
                        _RAKE[_TR[t]],
                        _ISO[_TISO[t]],
                        _CLVD[_TCLVD[t]],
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
                        fb = inters["cc_max"][t, ph]
                        fl = inters["best_lag"][t, ph]
                        @test rb ≈ fb atol = 1e-9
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
            @test max_dcc < 1e-9
            @test max_dlag == 0
        end

        global _CPU_F32_INTERS = Dict{Tuple{String, String}, Any}()
        @testset "CPU FP32 normalized parity" begin
            cpu_f32_status = joinpath(dir, "status_cpu_fp32.h5")
            cp(status_contiguous, cpu_f32_status)
            cpu_f32_run = run_forward(db, cpu_f32_status; backend = "cpu", precision = "fp32")
            @test cpu_f32_run.ok
            @test isempty(cpu_f32_run.stderr)
            @test occursin("selected backend=cpu, precision=fp32", cpu_f32_run.stdout)
            h5open(cpu_f32_status, "r") do f
                for key in ("XcorrP", "XcorrS")
                    cc = read(f["/intermediates/$key/cc_max"])
                    lag = read(f["/intermediates/$key/best_lag"])
                    energy = read(f["/intermediates/$key/syn_energy"])
                    amp = read(f["/intermediates/$key/amp_scale"])
                    sgn = read(f["/intermediates/$key/sign_scale"])
                    _CPU_F32_INTERS[(key, "cc_max")] = cc
                    _CPU_F32_INTERS[(key, "best_lag")] = lag
                    _CPU_F32_INTERS[(key, "syn_energy")] = energy
                    _CPU_F32_INTERS[(key, "amp_scale")] = amp
                    _CPU_F32_INTERS[(key, "sign_scale")] = sgn
                    @test all(isfinite, cc) && all(-1.0 .<= cc .<= 1.0)
                    @test maximum(abs.(cc[order, :] .- _INTERS[key]["cc_max"])) <= 1e-5
                    @test isapprox(
                        energy[order, :],
                        _INTERS[key]["syn_energy"];
                        rtol = 1e-5,
                        atol = 1e-9,
                    )
                    @test isapprox(
                        amp[order, :],
                        _INTERS[key]["amp_scale"];
                        rtol = 1e-5,
                        atol = 1e-9,
                    )
                    @test count(lag[order, :] .!= _INTERS[key]["best_lag"]) <= 2
                    @test count(sgn[order, :] .!= _INTERS[key]["sign_scale"]) <= 2
                end
            end
        end

        if test_cuda
            @testset "CUDA parity" begin
                parity_datasets = ("cc_max", "best_lag", "syn_energy", "amp_scale", "sign_scale")
                cpu_outputs = h5open(status0, "r") do f
                    Dict(
                        (key, dataset) => read(f["/intermediates/$key/$dataset"]) for
                        key in ("XcorrP", "XcorrS") for dataset in parity_datasets
                    )
                end
                for batch in (nothing, 1, 7, 8)
                    cuda_status = joinpath(dir, "status_cuda_$(something(batch, "auto")).h5")
                    cp(status_template, cuda_status)
                    cuda_run = run_forward(db, cuda_status; backend = "cuda", batch_trials = batch)
                    @test cuda_run.ok
                    @test occursin("selected backend=cuda", cuda_run.stdout)
                    h5open(cuda_status, "r") do f
                        for key in ("XcorrP", "XcorrS")
                            cc = read(f["/intermediates/$key/cc_max"])
                            lag = read(f["/intermediates/$key/best_lag"])
                            energy = read(f["/intermediates/$key/syn_energy"])
                            amp = read(f["/intermediates/$key/amp_scale"])
                            sgn = read(f["/intermediates/$key/sign_scale"])
                            @test eltype(cc) == Float64
                            @test eltype(lag) == Int32
                            @test eltype(energy) == Float64
                            @test eltype(amp) == Float64
                            @test eltype(sgn) == Int8
                            @test size(cc) == size(cpu_outputs[(key, "cc_max")])
                            @test size(lag) == size(cpu_outputs[(key, "best_lag")])
                            @test size(energy) == size(cpu_outputs[(key, "syn_energy")])
                            @test size(amp) == size(cpu_outputs[(key, "amp_scale")])
                            @test size(sgn) == size(cpu_outputs[(key, "sign_scale")])
                            @test maximum(abs.(cc .- cpu_outputs[(key, "cc_max")])) <= 1e-9
                            @test lag == cpu_outputs[(key, "best_lag")]
                            @test isapprox(
                                energy,
                                cpu_outputs[(key, "syn_energy")];
                                rtol = 1e-9,
                                atol = 1e-9,
                            )
                            @test isapprox(
                                amp,
                                cpu_outputs[(key, "amp_scale")];
                                rtol = 1e-9,
                                atol = 1e-9,
                            )
                            @test sgn == cpu_outputs[(key, "sign_scale")]

                            inputs = _XCORR_INPUTS[key]
                            for t in 1:N_trials
                                gf = inputs.gfs[(Int(_TLOC[t]), Int(_TDURATION[t]))]
                                m = sdr_to_mt(
                                    _STRIKE[_TS[t]],
                                    _DIP[_TD[t]],
                                    _RAKE[_TR[t]],
                                    _ISO[_TISO[t]],
                                    _CLVD[_TCLVD[t]],
                                )
                                for ph in eachindex(inputs.obs_norm2)
                                    rb, rl = reference_cc(
                                        vec(inputs.obs[ph, :]),
                                        gf[ph, :, :],
                                        m,
                                        inputs.obs_norm2[ph],
                                        150,
                                    )
                                    @test cc[t, ph] ≈ rb atol = 1e-9
                                    @test lag[t, ph] == rl
                                    ws = reference_waveform_scale(gf[ph, :, :], m)
                                    @test energy[t, ph] ≈ ws.energy rtol = 1e-9 atol = 1e-9
                                    @test amp[t, ph] ≈ ws.amp_scale rtol = 1e-9 atol = 1e-9
                                    @test sgn[t, ph] == ws.sign_scale
                                end
                            end
                        end
                    end
                    if batch === nothing
                        repeated = run_forward(db, cuda_status; backend = "cuda")
                        @test repeated.ok
                        @test isempty(repeated.stderr)
                        h5open(cuda_status, "r") do f
                            @test !haskey(f, "/intermediates.__tmp__")
                            @test !haskey(f, "/intermediates.__backup__")
                            for key in ("XcorrP", "XcorrS"), dataset in parity_datasets
                                @test read(f["/intermediates/$key/$dataset"]) ==
                                      cpu_outputs[(key, dataset)]
                            end
                        end
                    end
                end

                @testset "CUDA failure preserves old intermediates" begin
                    for failure_batch in (0, 1)
                        failed_status = joinpath(dir, "status_cuda_fail_$failure_batch.h5")
                        cp(status0, failed_status)
                        marked_cc = copy(cpu_outputs[("XcorrP", "cc_max")])
                        marked_cc[1] = 123.0 + failure_batch
                        replace_dataset!(failed_status, "/intermediates/XcorrP/cc_max", marked_cc)

                        failed = run_forward(
                            db,
                            failed_status;
                            backend = "cuda",
                            batch_trials = 1,
                            env = Dict("FM_CUDA_TEST_FAIL_BATCH" => string(failure_batch)),
                        )
                        @test !failed.ok
                        @test occursin("injected CUDA batch failure", failed.stderr)
                        h5open(failed_status, "r") do f
                            @test read(f["/intermediates/XcorrP/cc_max"])[1] ==
                                  123.0 + failure_batch
                            @test !haskey(f, "/intermediates.__tmp__")
                            @test !haskey(f, "/intermediates.__backup__")
                        end

                        recovered =
                            run_forward(db, failed_status; backend = "cuda", batch_trials = 1)
                        @test recovered.ok
                        h5open(failed_status, "r") do f
                            @test read(f["/intermediates/XcorrP/cc_max"]) ==
                                  cpu_outputs[("XcorrP", "cc_max")]
                        end
                    end
                end

                if get(ENV, "FM_TEST_SANITIZER", "0") == "1"
                    @testset "CUDA memcheck" begin
                        sanitized_status = joinpath(dir, "status_cuda_memcheck.h5")
                        cp(status_template, sanitized_status)
                        sanitizer = get(ENV, "FM_COMPUTE_SANITIZER", "compute-sanitizer")
                        sanitized = run_cmd(
                            Cmd([
                                sanitizer,
                                "--tool",
                                "memcheck",
                                forward_executable(),
                                "--backend",
                                "cuda",
                                "--cuda-batch-trials",
                                "7",
                                db,
                                sanitized_status,
                            ]),
                        )
                        @test sanitized.ok
                        sanitizer_output = sanitized.stdout * sanitized.stderr
                        @test occursin("ERROR SUMMARY: 0 errors", sanitizer_output)
                    end
                end

                @testset "CUDA FP32 parity" begin
                    for batch in (nothing, 7)
                        f32_status =
                            joinpath(dir, "status_cuda_fp32_$(something(batch, "auto")).h5")
                        cp(status_contiguous, f32_status)
                        f32_run = run_forward(
                            db,
                            f32_status;
                            backend = "cuda",
                            precision = "fp32",
                            batch_trials = batch,
                        )
                        @test f32_run.ok
                        @test isempty(f32_run.stderr)
                        @test occursin("selected backend=cuda, precision=fp32", f32_run.stdout)
                        @test occursin("streaming=1, shared_mt=1", f32_run.stdout)
                        h5open(f32_status, "r") do f
                            for key in ("XcorrP", "XcorrS")
                                cc = read(f["/intermediates/$key/cc_max"])
                                lag = read(f["/intermediates/$key/best_lag"])
                                energy = read(f["/intermediates/$key/syn_energy"])
                                amp = read(f["/intermediates/$key/amp_scale"])
                                sgn = read(f["/intermediates/$key/sign_scale"])
                                @test all(isfinite, cc) && all(-1.0 .<= cc .<= 1.0)
                                @test maximum(abs.(cc[order, :] .- cpu_outputs[(key, "cc_max")])) <=
                                      1e-5
                                @test isapprox(
                                    energy[order, :],
                                    cpu_outputs[(key, "syn_energy")];
                                    rtol = 1e-5,
                                    atol = 1e-9,
                                )
                                @test isapprox(
                                    amp[order, :],
                                    cpu_outputs[(key, "amp_scale")];
                                    rtol = 1e-5,
                                    atol = 1e-9,
                                )
                                @test count(lag[order, :] .!= cpu_outputs[(key, "best_lag")]) <= 2
                                @test count(sgn[order, :] .!= cpu_outputs[(key, "sign_scale")]) <= 2
                                @test maximum(abs.(cc .- _CPU_F32_INTERS[(key, "cc_max")])) <= 1e-5
                                @test isapprox(
                                    energy,
                                    _CPU_F32_INTERS[(key, "syn_energy")];
                                    rtol = 1e-5,
                                    atol = 1e-9,
                                )
                                @test isapprox(
                                    amp,
                                    _CPU_F32_INTERS[(key, "amp_scale")];
                                    rtol = 1e-5,
                                    atol = 1e-9,
                                )
                                @test count(lag .!= _CPU_F32_INTERS[(key, "best_lag")]) <= 2
                                @test count(sgn .!= _CPU_F32_INTERS[(key, "sign_scale")]) <= 2
                            end
                        end
                    end

                    if get(ENV, "FM_TEST_SANITIZER", "0") == "1"
                        sanitized_f32_status = joinpath(dir, "status_cuda_fp32_memcheck.h5")
                        cp(status_contiguous, sanitized_f32_status)
                        sanitizer = get(ENV, "FM_COMPUTE_SANITIZER", "compute-sanitizer")
                        sanitized_f32 = run_cmd(
                            Cmd([
                                sanitizer,
                                "--tool",
                                "memcheck",
                                forward_executable(),
                                "--backend",
                                "cuda",
                                "--precision",
                                "fp32",
                                "--cuda-batch-trials",
                                "7",
                                db,
                                sanitized_f32_status,
                            ]),
                        )
                        @test sanitized_f32.ok
                        sanitizer_f32_output = sanitized_f32.stdout * sanitized_f32.stderr
                        @test occursin("ERROR SUMMARY: 0 errors", sanitizer_f32_output)
                    end
                end
            end
        end

        @testset "preflight rejects invalid input" begin
            short_status = joinpath(dir, "status_short.h5")
            cp(status0, short_status)
            strike_idx = h5open(short_status, "r") do f
                read(f["/trials/strike_idx"])
            end
            replace_dataset!(short_status, "/trials/strike_idx", strike_idx[1:(end - 1)])
            short_run = run_forward(db, short_status)
            @test !short_run.ok
            @test occursin("trial index length mismatch for strike", short_run.stderr)

            bad_index_status = joinpath(dir, "status_bad_index.h5")
            cp(status0, bad_index_status)
            location_idx = h5open(bad_index_status, "r") do f
                read(f["/trials/location_idx"])
            end
            location_idx[1] = 0
            replace_dataset!(bad_index_status, "/trials/location_idx", location_idx)
            bad_index_run = run_forward(db, bad_index_status)
            @test !bad_index_run.ok
            @test occursin("invalid location index", bad_index_run.stderr)

            bad_iso_idx_status = joinpath(dir, "status_bad_iso_index.h5")
            cp(status0, bad_iso_idx_status)
            iso_idx = h5open(bad_iso_idx_status, "r") do f
                read(f["/trials/iso_idx"])
            end
            iso_idx[1] = 9
            replace_dataset!(bad_iso_idx_status, "/trials/iso_idx", iso_idx)
            bad_iso_idx_run = run_forward(db, bad_iso_idx_status)
            @test !bad_iso_idx_run.ok
            @test occursin("invalid iso index", bad_iso_idx_run.stderr)

            bad_clvd_idx_status = joinpath(dir, "status_bad_clvd_index.h5")
            cp(status0, bad_clvd_idx_status)
            clvd_idx = h5open(bad_clvd_idx_status, "r") do f
                read(f["/trials/clvd_idx"])
            end
            clvd_idx[1] = 0
            replace_dataset!(bad_clvd_idx_status, "/trials/clvd_idx", clvd_idx)
            bad_clvd_idx_run = run_forward(db, bad_clvd_idx_status)
            @test !bad_clvd_idx_run.ok
            @test occursin("invalid clvd index", bad_clvd_idx_run.stderr)

            bad_iso_db = joinpath(dir, "database_bad_iso.h5")
            cp(db, bad_iso_db)
            replace_dataset!(bad_iso_db, "/paraspace/iso", [0.0, 1.5])
            bad_iso_run = run_forward(bad_iso_db, status0)
            @test !bad_iso_run.ok
            @test occursin("/paraspace/iso value out of range", bad_iso_run.stderr)

            bad_clvd_db = joinpath(dir, "database_bad_clvd.h5")
            cp(db, bad_clvd_db)
            replace_dataset!(bad_clvd_db, "/paraspace/clvd", [0.0, -0.6])
            bad_clvd_run = run_forward(bad_clvd_db, status0)
            @test !bad_clvd_run.ok
            @test occursin("/paraspace/clvd value out of range", bad_clvd_run.stderr)

            mismatch_db = joinpath(dir, "database_config_mismatch.h5")
            cp(db, mismatch_db)
            replace_dataset!(mismatch_db, "/config/XcorrP/max_lag_periods", 4.0)
            mismatch_run = run_forward(mismatch_db, status0)
            @test !mismatch_run.ok
            @test occursin("XCorr configuration mismatch", mismatch_run.stderr)

            dt_mismatch_db = joinpath(dir, "database_dt_mismatch.h5")
            cp(db, dt_mismatch_db)
            station_idx, station_dt = h5open(dt_mismatch_db, "r") do f
                read(f["/XcorrP/station_idx"]), read(f["/station/dt"])
            end
            station_dt[station_idx[1]] *= 2
            replace_dataset!(dt_mismatch_db, "/station/dt", station_dt)
            dt_mismatch_run = run_forward(dt_mismatch_db, status0)
            @test !dt_mismatch_run.ok
            @test occursin("sampling interval mismatch", dt_mismatch_run.stderr)

            missing_gf_db = joinpath(dir, "database_missing_gf.h5")
            cp(db, missing_gf_db)
            h5open(missing_gf_db, "r+") do f
                delete_object(f, "/XcorrP/gf/1/1/1/gf")
            end
            missing_gf_run = run_forward(missing_gf_db, status0)
            @test !missing_gf_run.ok
            @test occursin("DataCache: missing /XcorrP/gf/1/1/1/gf", missing_gf_run.stderr)

            nan_db = joinpath(dir, "database_nan.h5")
            cp(db, nan_db)
            obs_p = h5open(nan_db, "r") do f
                read(f["/XcorrP/obs/1/obs"])
            end
            obs_p[1] = NaN
            replace_dataset!(nan_db, "/XcorrP/obs/1/obs", obs_p)
            nan_run = run_forward(nan_db, status0)
            @test !nan_run.ok
            @test occursin("XCorr observation: non-finite value", nan_run.stderr)

            inf_db = joinpath(dir, "database_inf.h5")
            cp(db, inf_db)
            obs_p = h5open(inf_db, "r") do f
                read(f["/XcorrP/obs/1/obs"])
            end
            obs_p[1] = Inf
            replace_dataset!(inf_db, "/XcorrP/obs/1/obs", obs_p)
            inf_run = run_forward(inf_db, status0)
            @test !inf_run.ok
            @test occursin("XCorr observation: non-finite value", inf_run.stderr)

            window_db = joinpath(dir, "database_window_mismatch.h5")
            cp(db, window_db)
            gf_p = h5open(window_db, "r") do f
                read(f["/XcorrP/gf/1/1/1/gf"])
            end
            replace_dataset!(window_db, "/XcorrP/gf/1/1/1/gf", gf_p[:, :, 1:(end - 1)])
            window_run = run_forward(window_db, status0)
            @test !window_run.ok
            @test occursin("invalid shape for /XcorrP/gf/1/1/1/gf", window_run.stderr)

            for path in (status0, short_status, bad_index_status)
                h5open(path, "r") do f
                    @test haskey(f, "/intermediates/XcorrP/cc_max")
                    @test haskey(f, "/intermediates/XcorrS/cc_max")
                    @test !haskey(f, "/intermediates.__tmp__")
                    @test !haskey(f, "/intermediates.__backup__")
                end
            end
        end
    end
end


@testset "window-clamp regression (maxlag past half window)" begin
    mktempdir() do dir
        make_synthetic(dir; nsta = 3)
        config = write_test_config(dir)
        # Request max_lag_periods=6.0 -> configured maxlag = 6.0/2.0/0.01 = 300,
        # which exceeds (501-1)/2 = 250; DataCache must clamp to 250.
        cfg = read(config, String)
        cfg = replace(cfg, "maxlag = 3" => "maxlag = 6")
        write(config, cfg)

        r = run_stage_script(joinpath("scripts", "input.jl"), [config])
        @test r.ok
        db = joinpath(dir, "database.h5")
        status_dir = joinpath(dir, "status")
        mkpath(status_dir)
        status0 = joinpath(status_dir, "status_0.h5")
        mv(joinpath(dir, "status_0.h5"), status0)

        strat = IO.Strategy(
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
        trials = Search.generate_trials(strat)
        IO.write_trials(status0, trials)
        N_trials = length(trials.strike_idx)

        fwd = run_forward(db, status0)
        @test fwd.ok  # must not crash / overrun the clamped allocation

        h5open(db, "r") do f
            global _GFS_CL = Dict(
                (loc, duration) => read(f["/XcorrS/gf/$loc/1/$duration/gf"]) for loc in 1:4 for
                duration in 1:3
            )
            global _OBS_CL = read(f["/XcorrS/obs/1/obs"])
            global _OBSN2_CL = read(f["/XcorrS/obs/1/obs_norm2"])
            global _STRIKE_CL = read(f["/paraspace/strike"])
            global _DIP_CL = read(f["/paraspace/dip"])
            global _RAKE_CL = read(f["/paraspace/rake"])
            global _ISO_CL = read(f["/paraspace/iso"])
            global _CLVD_CL = read(f["/paraspace/clvd"])
        end
        h5open(status0, "r") do f
            global _CC_CL = read(f["/intermediates/XcorrS/cc_max"])
            global _LAG_CL = read(f["/intermediates/XcorrS/best_lag"])
            global _TS_CL = read(f["/trials/strike_idx"])
            global _TD_CL = read(f["/trials/dip_idx"])
            global _TR_CL = read(f["/trials/rake_idx"])
            global _ISO_IDX_CL = read(f["/trials/iso_idx"])
            global _CLVD_IDX_CL = read(f["/trials/clvd_idx"])
            global _LOC_CL = read(f["/trials/location_idx"])
            global _DURATION_CL = read(f["/trials/duration_idx"])
        end

        n_ent = size(_CC_CL, 2)
        @test n_ent >= 1
        # lag range clamped to ±(501-1)/2 = ±250, not the requested 300
        @test extrema(_LAG_CL) ⊆ (-250:250)
        @test all(-1.0 .<= _CC_CL .<= 1.0)

        max_dcc = 0.0
        for t in 1:N_trials
            loc = Int(_LOC_CL[t])
            gf3 = _GFS_CL[(loc, Int(_DURATION_CL[t]))]
            m = sdr_to_mt(
                _STRIKE_CL[_TS_CL[t]],
                _DIP_CL[_TD_CL[t]],
                _RAKE_CL[_TR_CL[t]],
                _ISO_CL[_ISO_IDX_CL[t]],
                _CLVD_CL[_CLVD_IDX_CL[t]],
            )
            for ph in 1:n_ent
                rb, rl = reference_cc(vec(_OBS_CL[ph, :]), gf3[ph, :, :], m, _OBSN2_CL[ph], 250)
                @test rb ≈ _CC_CL[t, ph] atol = 1e-9
                @test rl == _LAG_CL[t, ph]
                max_dcc = max(max_dcc, abs(rb - _CC_CL[t, ph]))
            end
        end
        @test max_dcc < 1e-9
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

        r = run_stage_script(joinpath("scripts", "input.jl"), [config])
        @test r.ok
        db = joinpath(dir, "database.h5")
        status_dir = joinpath(dir, "status")
        mkpath(status_dir)
        status0 = joinpath(status_dir, "status_0.h5")
        mv(joinpath(dir, "status_0.h5"), status0)

        strat = IO.Strategy(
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
        trials = Search.generate_trials(strat)
        IO.write_trials(status0, trials)
        N_trials = length(trials.strike_idx)

        group_specs = [
            ("XcorrP_hi", "XcorrP_hi", 150, 501),
            ("XcorrP_lo", "XcorrP_lo", 300, 601),
            ("XcorrS", "XcorrS", 300, 601),
        ]

        ref_data = h5open(db, "r") do f
            @test String(read(f["/config/XcorrP_hi/intermediate_key"])) == "XcorrP_hi"
            @test String(read(f["/config/XcorrP_lo/intermediate_key"])) == "XcorrP_lo"
            @test String(read(f["/config/XcorrS/intermediate_key"])) == "XcorrS"
            (
                strike = read(f["/paraspace/strike"]),
                dip = read(f["/paraspace/dip"]),
                rake = read(f["/paraspace/rake"]),
                iso = read(f["/paraspace/iso"]),
                clvd = read(f["/paraspace/clvd"]),
                obs = Dict(m => read(f["/$m/obs/1/obs"]) for (m, _, _, _) in group_specs),
                obsn2 = Dict(m => read(f["/$m/obs/1/obs_norm2"]) for (m, _, _, _) in group_specs),
                gfs = Dict(
                    (m, loc, dur) => read(f["/$m/gf/$loc/1/$dur/gf"]) for
                    (m, _, _, _) in group_specs for loc in 1:2 for dur in 1:2
                ),
            )
        end
        for (m, _, _, expected_nt) in group_specs
            @test size(ref_data.obs[m], 2) == expected_nt
        end

        fwd_cpu64 = run_forward(db, status0; backend = "cpu", precision = "fp64")
        @test fwd_cpu64.ok
        cpu64_cc = Dict{String, Matrix{Float64}}()
        h5open(status0, "r") do f
            for (m, key, maxlag, _) in group_specs
                cc = read(f["/intermediates/$key/cc_max"])
                lag = read(f["/intermediates/$key/best_lag"])
                en = read(f["/intermediates/$key/syn_energy"])
                amp = read(f["/intermediates/$key/amp_scale"])
                sgn = read(f["/intermediates/$key/sign_scale"])
                cpu64_cc[key] = cc
                n_ent = size(cc, 2)
                @test size(cc) == (N_trials, n_ent)
                for t in 1:N_trials
                    loc = Int(trials.location_idx[t])
                    dur = Int(trials.duration_idx[t])
                    mt = sdr_to_mt(
                        ref_data.strike[trials.strike_idx[t]],
                        ref_data.dip[trials.dip_idx[t]],
                        ref_data.rake[trials.rake_idx[t]],
                        ref_data.iso[trials.iso_idx[t]],
                        ref_data.clvd[trials.clvd_idx[t]],
                    )
                    for ph in 1:n_ent
                        rb, rl = reference_cc(
                            vec(ref_data.obs[m][ph, :]),
                            ref_data.gfs[(m, loc, dur)][ph, :, :],
                            mt,
                            ref_data.obsn2[m][ph],
                            min(maxlag, (size(ref_data.obs[m], 2) - 1) ÷ 2),
                        )
                        ws = reference_waveform_scale(ref_data.gfs[(m, loc, dur)][ph, :, :], mt)
                        @test cc[t, ph] ≈ rb atol = 1e-9
                        @test lag[t, ph] == rl
                        @test en[t, ph] ≈ ws.energy rtol = 1e-9 atol = 1e-9
                        @test amp[t, ph] ≈ ws.amp_scale rtol = 1e-9 atol = 1e-9
                        @test sgn[t, ph] == ws.sign_scale
                    end
                end
            end
        end

        st_f32 = joinpath(status_dir, "status_mb_f32.h5")
        cp(status0, st_f32)
        fwd_cpu32 = run_forward(db, st_f32; backend = "cpu", precision = "fp32")
        @test fwd_cpu32.ok
        h5open(st_f32, "r") do f
            for (_, key, _, _) in group_specs
                @test read(f["/intermediates/$key/cc_max"]) ≈ cpu64_cc[key] atol = 1e-5 rtol = 1e-5
            end
        end

        if get(ENV, "FM_TEST_CUDA", "0") == "1"
            st_gpu = joinpath(status_dir, "status_mb_gpu.h5")
            cp(status0, st_gpu)
            fwd_gpu = run_forward(db, st_gpu; backend = "cuda", precision = "fp64")
            @test fwd_gpu.ok
            h5open(st_gpu, "r") do f
                for (_, key, _, _) in group_specs
                    @test read(f["/intermediates/$key/cc_max"]) ≈ cpu64_cc[key] atol = 1e-9 rtol =
                        1e-9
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

        r = run_stage_script(joinpath("scripts", "input.jl"), [config])
        @test r.ok
        db = joinpath(dir, "database.h5")
        status_dir = joinpath(dir, "status")
        mkpath(status_dir)
        status0 = joinpath(status_dir, "status_0.h5")
        mv(joinpath(dir, "status_0.h5"), status0)

        h5open(status0, "r") do f
            @test read(f["/strategy/freq_indices"]) == Int32[1, 2]
        end

        strat = IO.Strategy(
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
        trials = Search.generate_trials(strat)
        IO.write_trials(status0, trials)
        N_trials = length(trials.strike_idx)

        fwd = run_forward(db, status0; backend = "cpu", precision = "fp64")
        @test fwd.ok

        h5open(db, "r") do fdb
            strike = read(fdb["/paraspace/strike"])
            dip = read(fdb["/paraspace/dip"])
            rake = read(fdb["/paraspace/rake"])
            iso = read(fdb["/paraspace/iso"])
            clvd = read(fdb["/paraspace/clvd"])
            obs1 = read(fdb["/XcorrP/obs/1/obs"])
            obs2 = read(fdb["/XcorrP/obs/2/obs"])
            @test size(obs1, 2) == 1251  # (-2, 8) at 0.8 Hz, dt=0.01
            @test size(obs2, 2) == 501   # (-2, 8) at 2.0 Hz, dt=0.01
            obsn1 = read(fdb["/XcorrP/obs/1/obs_norm2"])
            obsn2 = read(fdb["/XcorrP/obs/2/obs_norm2"])
            gf1 = read(fdb["/XcorrP/gf/2/1/1/gf"])
            gf2 = read(fdb["/XcorrP/gf/2/2/1/gf"])
            h5open(status0, "r") do fst
                cc = read(fst["/intermediates/XcorrP/cc_max"])
                lag = read(fst["/intermediates/XcorrP/best_lag"])
                for t in 1:N_trials
                    fidx = Int(trials.freq_idx[t])
                    mt = sdr_to_mt(
                        strike[trials.strike_idx[t]],
                        dip[trials.dip_idx[t]],
                        rake[trials.rake_idx[t]],
                        iso[trials.iso_idx[t]],
                        clvd[trials.clvd_idx[t]],
                    )
                    obs_m, obsn_v, gf_a, maxlag =
                        fidx == 1 ? (obs1, obsn1, gf1, 375) : (obs2, obsn2, gf2, 150)
                    for ph in 1:size(cc, 2)
                        rb, rl =
                            reference_cc(vec(obs_m[ph, :]), gf_a[ph, :, :], mt, obsn_v[ph], maxlag)
                        @test cc[t, ph] ≈ rb atol = 1e-9
                        @test lag[t, ph] == rl
                    end
                end
            end
        end
    end
end
