# assess_test.jl — Stage 4 (assess) tests.
#
# Chains input → forward on a small trial set, then runs assess.jl and checks:
#   - `/misfits/XcorrP|S` == 1 − cc_max (extract correct)
#   - misfit matrix shape [N_entries × N_trials]
#   - channel indices and station-level matrices are written independently
#   - empty `.decision.txt` = converged when DATA_DIR set
#   - `/strategy` and `/trials` untouched
#
# Usage:
#   julia --project=. tests/stages/assess_test.jl

using Test
using HDF5

using IO, Search, Misfit

include("test_util.jl")

function _replace_h5_dataset!(path, dset, value)
    h5open(path, "r+") do f
        haskey(f, dset) && delete_object(f, dset)
        f[dset] = value
    end
end

@testset "assess stage" begin
    mktempdir() do dir
        make_synthetic(dir; nsta = 3)
        config = write_test_config(dir)
        open(config, "a") do io
            println(
                io,
                "Config.@objective CombinedP = abs(1 - maxCC(p_observed, p_synthetic; maxlag = 3)) + 0.01 * abs(lagCC(p_observed, p_synthetic; maxlag = 3))",
            )
        end

        r = run_stage_script(joinpath("scripts", "input.jl"), [config])
        @test r.ok

        db = joinpath(dir, "database.h5")
        status_dir = joinpath(dir, "status")
        mkpath(status_dir)
        status0 = joinpath(status_dir, "status_0.h5")
        mv(joinpath(dir, "status_0.h5"), status0)

        # Small trial set (144 trials) covering locations and all three STF durations.
        strat = IO.Strategy(
            Int32[1, 2, 3],
            Int32[1, 2],
            Int32[1, 2],
            Int32[1],
            Int32[1],
            Int32[1, 2, 3, 4],
            Int32[1],
            Int32[1, 2, 3],
            Int32(0),
        )
        trials = Search.generate_trials(strat)
        IO.write_trials(status0, trials)
        N_trials = length(trials.strike_idx)

        fwd = run_forward(db, status0)
        @test fwd.ok

        # ── Assess with DATA_DIR set (exercises the decision-file path) ──
        a = run_stage_script(
            joinpath("scripts", "assess.jl"),
            [db, status0];
            env = Dict("DATA_DIR" => dir),
        )
        @testset "run" begin
            @test a.ok
            @test isfile(joinpath(dir, "assess.log"))
            @test isfile(joinpath(dir, ".decision.txt"))
            @test isempty(read(joinpath(dir, ".decision.txt"), String))  # converged
        end

        @testset "misfits written" begin
            h5open(status0, "r") do f
                @test haskey(f, "/misfits")
                for name in ("XcorrP", "XcorrS")
                    @test haskey(f["/misfits"], name)
                    m = read(f["/misfits/$name"])
                    n_ent = size(m, 1)  # entries; channel_id may be absent when 0 entries
                    @test size(m) == (n_ent, N_trials)
                    @test all(0.0 .<= m .<= 2.0)

                    # extract: misfit = 1 − cc_max
                    cc = read(f["/intermediates/$name/cc_max"])  # (N_trials, N_entries)
                    expect = 1.0 .- permutedims(cc)
                    @test m ≈ expect atol = 1e-12
                end
                for name in ("LagP", "LagS")
                    @test haskey(f["/misfits"], name)
                    m = read(f["/misfits/$name"])
                    @test size(m, 2) == N_trials
                    @test all(isfinite, m)
                end
                for name in ("Psr", "PolarityP")
                    @test haskey(f["/misfits"], name)
                    m = read(f["/misfits/$name"])
                    @test size(m, 2) == N_trials
                    @test all(m .>= 0.0)
                end
                combined = read(f["/misfits/CombinedP"])
                cc = permutedims(read(f["/intermediates/XcorrP/cc_max"]))
                lag = permutedims(read(f["/intermediates/XcorrP/best_lag"])) .* 0.01
                @test combined ≈ abs.(1.0 .- cc) .+ 0.01 .* abs.(lag) atol = 1e-12
                @test haskey(f, "/intermediates/XcorrP/syn_energy")
                @test haskey(f, "/intermediates/XcorrS/syn_energy")
                @test haskey(f, "/intermediates/XcorrP/amp_scale")
                @test haskey(f, "/intermediates/XcorrP/sign_scale")
                @test haskey(f, "/intermediates/XcorrS/amp_scale")
                @test haskey(f, "/intermediates/XcorrS/sign_scale")
                @test haskey(f, "/aggregate/total")
                aggregate = read(f["/aggregate/total"])
                @test size(aggregate) == (N_trials,)
                @test all(aggregate .>= 0.0)
                aggregate_channels = String.(read(f["/aggregate/channel/channel_id"]))
                aggregate_station_idx = read(f["/aggregate/channel/station_idx"])
                channel_phase_sum = read(f["/aggregate/channel/phase_sum"])
                channel_direct_sum = read(f["/aggregate/channel/direct_sum"])
                channel_total = read(f["/aggregate/channel/total"])
                expected_phase = zeros(size(channel_total))
                expected_direct = zeros(size(channel_total))
                for name in ("XcorrP", "XcorrS", "LagP", "LagS", "Psr", "PolarityP", "CombinedP")
                    @test haskey(f, "/misfit_index/$name/channel_id")
                    ids = String.(read(f["/misfit_index/$name/channel_id"]))
                    values = read(f["/misfits/$name"])
                    @test length(ids) == size(values, 1)
                    name in ("LagP", "LagS") && (values = abs.(values))
                    target_matrix =
                        name in ("XcorrP", "XcorrS", "LagP", "LagS") ? expected_phase :
                        expected_direct
                    for (row, channel_id) in enumerate(ids)
                        target = only(findall(==(channel_id), aggregate_channels))
                        target_matrix[target, :] .+= values[row, :]
                    end
                end
                @test channel_phase_sum ≈ expected_phase
                @test channel_direct_sum ≈ expected_direct
                @test channel_total ≈ expected_phase .+ expected_direct

                station_channel = read(f["/aggregate/station/channel_sum"])
                expected_station = zeros(size(station_channel))
                for row in axes(channel_total, 1)
                    expected_station[aggregate_station_idx[row], :] .+= channel_total[row, :]
                end
                @test station_channel ≈ expected_station
                @test all(iszero, read(f["/aggregate/station/direct_sum"]))
                @test read(f["/aggregate/station/total"]) ≈ expected_station
                @test aggregate ≈ vec(sum(expected_station; dims = 1))
            end
            h5open(db, "r") do f
                @test string.(read(f["/config/misfit_modules"])) ==
                      ["XcorrP", "XcorrS", "LagP", "LagS", "Psr", "PolarityP", "CombinedP"]
            end
        end

        @testset "strategy & trials untouched" begin
            h5open(status0, "r") do f
                @test read(f["/strategy/iteration"]) == 0
                @test length(read(f["/strategy/strike_indices"])) == 72  # input's full grid, untouched by assess
                @test length(read(f["/trials/strike_idx"])) == N_trials
            end
        end

        @testset "square-matrix intermediate transpose" begin
            n_p = h5open(f -> length(read(f["/XcorrP/channel_id"])), db, "r")
            sq_status = joinpath(status_dir, "status_square.h5")
            sq_strat = IO.Strategy(
                Int32.(1:n_p),
                Int32[1],
                Int32[1],
                Int32[1],
                Int32[1],
                Int32[1],
                Int32[1],
                Int32[1],
                Int32(0),
            )
            h5open(_ -> nothing, sq_status, "w")
            IO.write_strategy(sq_status, sq_strat)
            IO.write_trials(sq_status, Search.generate_trials(sq_strat))
            @test run_forward(db, sq_status).ok
            sq_a = run_stage_script(joinpath("scripts", "assess.jl"), [db, sq_status])
            @test sq_a.ok
            h5open(sq_status, "r") do f
                cc = read(f["/intermediates/XcorrP/cc_max"])
                @test size(cc) == (n_p, n_p)
                @test cc != permutedims(cc)
                @test read(f["/misfits/XcorrP"]) ≈ 1.0 .- permutedims(cc) atol = 1e-12
            end
        end

        @testset "per-station heterogeneous dt" begin
            db_dt = joinpath(dir, "database_dt.h5")
            st_dt = joinpath(status_dir, "status_dt.h5")
            cp(db, db_dt; force = true)
            cp(status0, st_dt; force = true)
            old_dt = h5open(f -> read(f["/station/dt"]), db_dt, "r")
            new_dt = Float64[0.01 + 0.01 * (i - 1) for i in eachindex(old_dt)]
            _replace_h5_dataset!(db_dt, "/station/dt", new_dt)

            lag_p = h5open(f -> read(f["/intermediates/XcorrP/best_lag"]), st_dt, "r")
            lag_p_mod = copy(lag_p)
            lag_p_mod[:, end] .= Int32(3)
            _replace_h5_dataset!(st_dt, "/intermediates/XcorrP/best_lag", lag_p_mod)
            p_sidx = h5open(f -> Int.(read(f["/XcorrP/station_idx"])), db_dt, "r")

            @test run_stage_script(joinpath("scripts", "assess.jl"), [db_dt, st_dt]).ok
            h5open(st_dt, "r") do f
                got_lag = read(f["/misfits/LagP"])
                expected = permutedims(Float64.(lag_p_mod)) .* new_dt[p_sidx]
                @test got_lag ≈ expected atol = 1e-12
                @test new_dt[p_sidx[end]] != new_dt[1]
                @test all(got_lag[end, :] .≈ 3.0 * new_dt[p_sidx[end]])
            end
        end

        @testset "non-1 and multi-band freq_idx observations" begin
            mb_dir = joinpath(dir, "mb_obs")
            make_synthetic(mb_dir; nsta = 3, npts = 4000)
            mb_config = write_test_config(mb_dir)
            mb_cfg = read(mb_config, String)
            mb_cfg = replace(mb_cfg, "nt = 2000" => "nt = 4000")
            mb_cfg = replace(
                mb_cfg,
                "band = (0.5, 2.0), window = (-2, 8)" => "band = [(0.1, 0.5), (0.5, 2.0)], window = (-0.5, 2.5)",
            )
            mb_cfg = replace(mb_cfg, "maxlag = 3" => "maxlag = 1.5")
            mb_cfg = replace(
                mb_cfg,
                r"Config\.freq_bands\(\) = .*" => "Config.freq_bands() = [(0.1, 0.5), (0.5, 2.0)]",
            )
            mb_cfg = replace(mb_cfg, r"Config\.durations\(\) = .*" => "Config.durations() = [0.2]")
            mb_cfg *= """

            p_fix_o = observed(P; band = (0.5, 2.0), window = (-2, 8), filter_order = 4)
            p_fix_s = synthetic(P; band = (0.5, 2.0), window = (-2, 8), filter_order = 4)
            Config.@objective XcorrP_fixed = 1 - maxCC(p_fix_o, p_fix_s; maxlag = 3)
            p_fix_o_signed = ampScale(p_fix_o) * signScale(p_fix_o)
            p_fix_s_signed = ampScale(p_fix_s) * signScale(p_fix_s)
            Config.@objective PolarityP_fixed = abs(
                p_fix_o_signed / energy(p_fix_o_signed)^0.5 -
                p_fix_s_signed / energy(p_fix_s_signed)^0.5,
            )
            """
            write(mb_config, mb_cfg)

            @test run_stage_script(joinpath("scripts", "input.jl"), [mb_config]).ok
            db_mb = joinpath(mb_dir, "database.h5")
            mb_status_dir = joinpath(mb_dir, "status")
            mkpath(mb_status_dir)
            st_mb_base = joinpath(mb_status_dir, "status_0.h5")
            mv(joinpath(mb_dir, "status_0.h5"), st_mb_base)

            mb_strat = IO.Strategy(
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
            mb_trials = Search.generate_trials(mb_strat)
            IO.write_trials(st_mb_base, mb_trials)
            N_mb = length(mb_trials.strike_idx)
            @test N_mb == 8
            @test run_forward(db_mb, st_mb_base).ok

            p_obs1 = h5open(f -> read(f["/XcorrP/obs/1/obs"]), db_mb, "r")
            s_obs1 = h5open(f -> read(f["/XcorrS/obs/1/obs"]), db_mb, "r")
            p_fix_obs1 = h5open(f -> read(f["/XcorrP_fixed/obs/1/obs"]), db_mb, "r")
            # Band 2 has distinct amplitude scaling and shorter sample window.
            p_obs2 = p_obs1[:, 1:(end - 20)] .* 2.5
            s_obs2 = s_obs1[:, 1:(end - 10)] .* 0.5
            _replace_h5_dataset!(db_mb, "/XcorrP/obs/2/obs", p_obs2)
            _replace_h5_dataset!(db_mb, "/XcorrS/obs/2/obs", s_obs2)

            p_ids = h5open(f -> String.(read(f["/XcorrP/channel_id"])), db_mb, "r")
            s_ids = h5open(f -> String.(read(f["/XcorrS/channel_id"])), db_mb, "r")
            s_row_of = Dict(id => r for (r, id) in enumerate(s_ids))
            p_rows = [r for (r, id) in enumerate(p_ids) if haskey(s_row_of, id)]
            s_rows = [s_row_of[p_ids[r]] for r in p_rows]

            function manual_psr_pol(fidx_vec, syn_ep, syn_es, amp_p, sgn_p)
                n_t = length(fidx_vec)
                p_obs_by_f = Dict(1 => p_obs1, 2 => p_obs2)
                s_obs_by_f = Dict(1 => s_obs1, 2 => s_obs2)
                psr = Matrix{Float64}(undef, length(p_rows), n_t)
                pol = Matrix{Float64}(undef, size(p_obs1, 1), n_t)
                for t in 1:n_t
                    fi = Int(fidx_vec[t])
                    po = p_obs_by_f[fi]
                    so = s_obs_by_f[fi]
                    for (i, pr) in enumerate(p_rows)
                        sr = s_rows[i]
                        obs_prms = sqrt(sum(abs2, view(po, pr, :)) / size(po, 2))
                        obs_srms = sqrt(sum(abs2, view(so, sr, :)) / size(so, 2))
                        syn_prms = sqrt(syn_ep[pr, t] / size(po, 2))
                        syn_srms = sqrt(syn_es[sr, t] / size(so, 2))
                        psr[i, t] = abs2(log(obs_srms / obs_prms) - log(syn_srms / syn_prms))
                    end
                    obs_signed = [
                        Misfit.ampScale(view(po, r, :)) * Misfit.signScale(view(po, r, :)) for
                        r in axes(po, 1)
                    ]
                    syn_signed = Float64.(amp_p[:, t]) .* Float64.(sgn_p[:, t])
                    obs_norm = sqrt(sum(abs2, obs_signed))
                    syn_norm = sqrt(sum(abs2, syn_signed))
                    pol[:, t] = abs.(obs_signed ./ obs_norm .- syn_signed ./ syn_norm)
                end
                return psr, pol
            end

            function manual_fixed_pol(amp_pf, sgn_pf)
                n_t = size(amp_pf, 2)
                pol = Matrix{Float64}(undef, size(p_fix_obs1, 1), n_t)
                obs_signed = [
                    Misfit.ampScale(view(p_fix_obs1, r, :)) *
                    Misfit.signScale(view(p_fix_obs1, r, :)) for r in axes(p_fix_obs1, 1)
                ]
                obs_norm = sqrt(sum(abs2, obs_signed))
                for t in 1:n_t
                    syn_signed = Float64.(amp_pf[:, t]) .* Float64.(sgn_pf[:, t])
                    syn_norm = sqrt(sum(abs2, syn_signed))
                    pol[:, t] = abs.(obs_signed ./ obs_norm .- syn_signed ./ syn_norm)
                end
                return pol
            end

            for (label, fidx_vec) in [
                ("all band 2", fill(Int32(2), N_mb)),
                ("mixed bands 1 and 2", Int32[isodd(t) ? 1 : 2 for t in 1:N_mb]),
            ]
                st_mb = joinpath(mb_status_dir, "status_mb_" * replace(label, " " => "_") * ".h5")
                cp(st_mb_base, st_mb; force = true)
                _replace_h5_dataset!(st_mb, "/trials/freq_idx", fidx_vec)
                @test run_stage_script(joinpath("scripts", "assess.jl"), [db_mb, st_mb]).ok
                h5open(st_mb, "r") do f
                    syn_ep = permutedims(read(f["/intermediates/XcorrP/syn_energy"]))
                    syn_es = permutedims(read(f["/intermediates/XcorrS/syn_energy"]))
                    amp_p = permutedims(read(f["/intermediates/XcorrP/amp_scale"]))
                    sgn_p = permutedims(read(f["/intermediates/XcorrP/sign_scale"]))
                    amp_pf = permutedims(read(f["/intermediates/XcorrP_fixed/amp_scale"]))
                    sgn_pf = permutedims(read(f["/intermediates/XcorrP_fixed/sign_scale"]))
                    exp_psr, exp_pol = manual_psr_pol(fidx_vec, syn_ep, syn_es, amp_p, sgn_p)
                    exp_pol_fixed = manual_fixed_pol(amp_pf, sgn_pf)
                    @test read(f["/misfits/Psr"]) ≈ exp_psr atol = 1e-12
                    @test read(f["/misfits/PolarityP"]) ≈ exp_pol atol = 1e-12
                    @test read(f["/misfits/PolarityP_fixed"]) ≈ exp_pol_fixed atol = 1e-12
                end
            end
        end

        @testset "non-finite nodal resilience" begin
            base_total = h5open(f -> read(f["/aggregate/total"]), status0, "r")
            base_psr = h5open(f -> read(f["/misfits/Psr"]), status0, "r")
            base_pol = h5open(f -> read(f["/misfits/PolarityP"]), status0, "r")
            psr_ids = h5open(f -> String.(read(f["/misfit_index/Psr/channel_id"])), status0, "r")
            p_ids = h5open(f -> String.(read(f["/XcorrP/channel_id"])), db, "r")
            p_row_for_psr1 = only(findall(==(psr_ids[1]), p_ids))

            st_nf = joinpath(status_dir, "status_nonfinite.h5")
            cp(status0, st_nf; force = true)

            ep = h5open(f -> read(f["/intermediates/XcorrP/syn_energy"]), st_nf, "r")
            ep_mod = copy(ep)
            ep_mod[1, p_row_for_psr1] = 0.0  # trial 1, Psr row 1 -> Psr = Inf
            _replace_h5_dataset!(st_nf, "/intermediates/XcorrP/syn_energy", ep_mod)

            ap = h5open(f -> read(f["/intermediates/XcorrP/amp_scale"]), st_nf, "r")
            ap_mod = copy(ap)
            ap_mod[2, :] .= 0.0  # trial 2, all P entries -> PolarityP = NaN (0/0)
            _replace_h5_dataset!(st_nf, "/intermediates/XcorrP/amp_scale", ap_mod)

            r_nf = run_stage_script(joinpath("scripts", "assess.jl"), [db, st_nf])
            @test r_nf.ok
            h5open(st_nf, "r") do f
                @test isinf(read(f["/misfits/Psr"])[1, 1])
                @test all(isnan, read(f["/misfits/PolarityP"])[:, 2])
                tot = read(f["/aggregate/total"])
                @test all(isfinite, tot)
                @test tot[1] ≈ base_total[1] - base_psr[1, 1] atol = 1e-12
                @test tot[2] ≈ base_total[2] - sum(base_pol[:, 2]) atol = 1e-12
                @test tot[3:end] ≈ base_total[3:end] atol = 1e-12
            end

            # All non-finite values in an objective must still fail assess.
            st_all_nf = joinpath(status_dir, "status_all_nonfinite.h5")
            cp(status0, st_all_nf; force = true)
            _replace_h5_dataset!(st_all_nf, "/intermediates/XcorrP/syn_energy", zeros(size(ep)))
            r_all_nf = run_stage_script(joinpath("scripts", "assess.jl"), [db, st_all_nf])
            @test !r_all_nf.ok
        end

        @testset "multi-chunk and multi-threaded equivalence" begin
            st_mt = joinpath(status_dir, "status_mt.h5")
            cp(status0, st_mt; force = true)
            mt_cmd = addenv(
                `$(Base.julia_cmd()) --threads=2 --project=$PROJECT_ROOT $(joinpath(PROJECT_ROOT, "scripts", "assess.jl")) $db $st_mt`,
                "FM_ASSESS_CHUNK_TRIALS" => "17",
            )
            r_mt = run_cmd(mt_cmd)
            @test r_mt.ok
            h5open(status0, "r") do f_ref
                h5open(st_mt, "r") do f_mt
                    for name in
                        ("XcorrP", "XcorrS", "LagP", "LagS", "Psr", "PolarityP", "CombinedP")
                        @test read(f_mt["/misfits/$name"]) ≈ read(f_ref["/misfits/$name"]) atol =
                            1e-12
                    end
                    @test read(f_mt["/aggregate/channel/total"]) ≈
                          read(f_ref["/aggregate/channel/total"]) atol = 1e-12
                    @test read(f_mt["/aggregate/station/total"]) ≈
                          read(f_ref["/aggregate/station/total"]) atol = 1e-12
                    @test read(f_mt["/aggregate/total"]) ≈ read(f_ref["/aggregate/total"]) atol =
                        1e-12
                end
            end
        end
    end
end

@testset "multi-band assess combination and selective --modules" begin
    mktempdir() do dir
        make_synthetic(dir; nsta = 3, npts = 4000)
        config = write_test_config(dir)
        cfg = read(config, String)
        cfg = replace(cfg, "nt = 2000" => "nt = 4000")
        obj_start = findfirst("p_observed = ", cfg)
        obj_end = findfirst("Config.freq_bands()", cfg)
        new_objs = """
        p_lo_o = observed(P; band = (0.1, 0.5), window = (-0.5, 2.5), filter_order = 4)
        p_lo_s = synthetic(P; band = (0.1, 0.5), window = (-0.5, 2.5), filter_order = 4)
        p_hi_o = observed(P; band = (0.5, 2.0), window = (-2, 8), filter_order = 4)
        p_hi_s = synthetic(P; band = (0.5, 2.0), window = (-2, 8), filter_order = 4)
        s_lo_o = observed(S; band = (0.1, 0.5), window = (-0.5, 2.5), filter_order = 4)
        s_lo_s = synthetic(S; band = (0.1, 0.5), window = (-0.5, 2.5), filter_order = 4)
        s_hi_o = observed(S; band = (0.5, 2.0), window = (-2, 8), filter_order = 4)
        s_hi_s = synthetic(S; band = (0.5, 2.0), window = (-2, 8), filter_order = 4)

        Config.@objective XcorrP_lo = 1 - maxCC(p_lo_o, p_lo_s; maxlag = 1.5)
        Config.@objective XcorrP_hi = 1 - maxCC(p_hi_o, p_hi_s; maxlag = 3)
        Config.@objective XcorrS_lo = 1 - maxCC(s_lo_o, s_lo_s; maxlag = 1.5)
        Config.@objective XcorrS_hi = 1 - maxCC(s_hi_o, s_hi_s; maxlag = 3)
        Config.@objective Psr_Cross =
            abs2(log(rms(s_lo_o) / rms(p_hi_o)) - log(rms(s_lo_s) / rms(p_hi_s)))

        """
        cfg = cfg[1:(first(obj_start) - 1)] * new_objs * cfg[first(obj_end):end]
        cfg = replace(
            cfg,
            r"Config\.freq_bands\(\) = .*" => "Config.freq_bands() = [(0.1, 0.5), (0.5, 2.0)]",
        )
        cfg = replace(cfg, r"Config\.durations\(\) = .*" => "Config.durations() = [0.2]")
        write(config, cfg)

        @test run_stage_script(joinpath("scripts", "input.jl"), [config]).ok
        db = joinpath(dir, "database.h5")
        status_dir = joinpath(dir, "status")
        mkpath(status_dir)
        status0 = joinpath(status_dir, "status_0.h5")
        mv(joinpath(dir, "status_0.h5"), status0)

        strat = IO.Strategy(
            Int32[1, 2],
            Int32[1, 2],
            Int32[1],
            Int32[1],
            Int32[1],
            Int32[2],
            Int32[1],
            Int32[1],
            Int32(0),
        )
        IO.write_trials(status0, Search.generate_trials(strat))
        @test run_forward(db, status0).ok

        # Full assess across all 5 objectives.
        r_full = run_stage_script(joinpath("scripts", "assess.jl"), [db, status0])
        @test r_full.ok
        h5open(status0, "r") do f
            @test Set(String.(keys(f["/misfits"]))) ==
                  Set(["XcorrP_lo", "XcorrP_hi", "XcorrS_lo", "XcorrS_hi", "Psr_Cross"])
            @test isfinite(minimum(read(f["/aggregate/total"])))
        end
        @test run_stage_script(
            joinpath("scripts", "output.jl"),
            String[];
            env = Dict("DATA_DIR" => dir),
        ).ok
        h5open(joinpath(dir, "output.h5"), "r") do f
            pids = String.(read(f["/per_phase/phase_id"]))
            @test any(id -> occursin(".P@XcorrP_hi", id), pids)
            @test any(id -> occursin(".P@XcorrP_lo", id), pids)
            @test any(id -> occursin(".S@XcorrS_hi", id), pids)
            @test any(id -> occursin(".S@XcorrS_lo", id), pids)
        end

        # Selective re-assess leaves zero stale misfits and computes cross-band Psr_Cross accurately.
        r_sel = run_stage_script(
            joinpath("scripts", "assess.jl"),
            ["--modules", "XcorrP_hi,XcorrS_lo,Psr_Cross", db, status0],
        )
        @test r_sel.ok
        h5open(status0, "r") do f
            @test Set(String.(keys(f["/misfits"]))) == Set(["XcorrP_hi", "XcorrS_lo", "Psr_Cross"])
            tot = read(f["/aggregate/total"])
            exp_tot =
                vec(sum(read(f["/misfits/XcorrP_hi"]); dims = 1)) .+
                vec(sum(read(f["/misfits/XcorrS_lo"]); dims = 1)) .+
                vec(sum(read(f["/misfits/Psr_Cross"]); dims = 1))
            @test tot ≈ exp_tot atol = 1e-12
        end
        @test run_stage_script(
            joinpath("scripts", "output.jl"),
            String[];
            env = Dict("DATA_DIR" => dir),
        ).ok
        @test run_stage_script(
            joinpath("scripts", "report.jl"),
            String[];
            env = Dict("DATA_DIR" => dir),
        ).ok
        h5open(joinpath(dir, "output.h5"), "r") do f
            pids = String.(read(f["/per_phase/phase_id"]))
            @test all(id -> !occursin("@", id), pids)
            @test all(id -> endswith(id, ".P") || endswith(id, ".S"), pids)
        end
    end
end
