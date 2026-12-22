# output_test.jl — Stage 5 (output) tests.
#
# Chains input → forward → assess on a small trial set, then runs output.jl
# and checks `output.h5` against assess aggregation: `/solution` best
# trial == argmin hierarchical sum, `/per_phase` cross_correlation == cc_max at
# best, `/uncertainty` fields, `/summary` counts.
#
# Usage:
#   julia --project=. tests/stages/output_test.jl

using Test
using HDF5
using Statistics
using TOML

using IO, MT, Search

include("test_util.jl")

@testset "output stage" begin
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

        # 144-trial set covering iso, clvd, locations, and all three STF durations.
        strat = IO.Strategy(
            Int32[1, 2],
            Int32[1, 2],
            Int32[1],
            Int32[1, 2],
            Int32[1, 2],
            Int32[1, 2, 3],
            Int32[1],
            Int32[1, 2, 3],
            Int32(0),
        )
        trials = Search.generate_trials(strat)
        IO.write_trials(status0, trials)
        N_trials = length(trials.strike_idx)

        @test run_forward(db, status0).ok
        @test run_stage_script(joinpath("scripts", "assess.jl"), [db, status0]).ok

        out = run_stage_script(
            joinpath("scripts", "output.jl"),
            String[];
            env = Dict("DATA_DIR" => dir),
        )
        @testset "run" begin
            @test out.ok
            @test isfile(joinpath(dir, "output.h5"))
        end

        # ── Independent best-trial computation ──
        h5open(db, "r") do f
            global _STRIKE = read(f["/paraspace/strike"])
            global _DIP = read(f["/paraspace/dip"])
            global _RAKE = read(f["/paraspace/rake"])
            global _ISO = read(f["/paraspace/iso"])
            global _CLVD = read(f["/paraspace/clvd"])
            global _LAT = read(f["/paraspace/latitude"])
            global _LON = read(f["/paraspace/longitude"])
            global _DEPTH = read(f["/paraspace/depth"])
            global _DURATION = read(f["/paraspace/duration"])
            global _CH_P = String.(read(f["/XcorrP/channel_id"]))
            global _CH_S = String.(read(f["/XcorrS/channel_id"]))
            global _CH = vcat([string(c, ".P") for c in _CH_P], [string(c, ".S") for c in _CH_S])
            global _DT = read(f["/station/dt"])
            global _STA_IDX =
                vcat(Int.(read(f["/XcorrP/station_idx"])), Int.(read(f["/XcorrS/station_idx"])))
        end
        h5open(status0, "r") do f
            global _MISFIT_P = read(f["/misfits/XcorrP"])  # [entries × trials]
            global _MISFIT_S = read(f["/misfits/XcorrS"])
            global _TS = read(f["/trials/strike_idx"])
            global _TD = read(f["/trials/dip_idx"])
            global _TR = read(f["/trials/rake_idx"])
            global _TISO = read(f["/trials/iso_idx"])
            global _TCLVD = read(f["/trials/clvd_idx"])
            global _TLOC = read(f["/trials/location_idx"])
            global _TDURATION = read(f["/trials/duration_idx"])
            global _CCMAX_P = read(f["/intermediates/XcorrP/cc_max"])  # [trials × entries]
            global _CCMAX_S = read(f["/intermediates/XcorrS/cc_max"])
            global _CCMAX = hcat(_CCMAX_P, _CCMAX_S)
            global _LAG_P = read(f["/intermediates/XcorrP/best_lag"])
            global _LAG_S = read(f["/intermediates/XcorrS/best_lag"])
            global _LAG = hcat(_LAG_P, _LAG_S)
            global _TOTAL = read(f["/aggregate/total"])
            global _PSR_CHANNEL = String.(read(f["/misfit_index/Psr/channel_id"]))
            global _STATION_TOTAL = read(f["/aggregate/station/total"])
        end
        best_idx = argmin(_TOTAL)
        expected_shifts = [Float64(_LAG[best_idx, i]) * _DT[_STA_IDX[i]] for i in eachindex(_CH)]

        @testset "output.h5 schema" begin
            h5open(joinpath(dir, "output.h5"), "r") do f
                @testset "/solution" begin
                    s = f["/solution"]
                    @test haskey(s, "strike") && read(s["strike"]) ≈ _STRIKE[_TS[best_idx]]
                    @test read(s["dip"]) ≈ _DIP[_TD[best_idx]]
                    @test read(s["rake"]) ≈ _RAKE[_TR[best_idx]]
                    @test read(s["iso"]) ≈ _ISO[_TISO[best_idx]]
                    @test read(s["clvd"]) ≈ _CLVD[_TCLVD[best_idx]]
                    @test read(s["latitude"]) ≈ _LAT[_TLOC[best_idx]]
                    @test read(s["longitude"]) ≈ _LON[_TLOC[best_idx]]
                    @test read(s["depth"]) ≈ _DEPTH[_TLOC[best_idx]]
                    @test read(s["location_idx"]) == _TLOC[best_idx]
                    @test read(s["duration"]) ≈ _DURATION[_TDURATION[best_idx]]
                    @test read(s["duration_idx"]) == _TDURATION[best_idx]
                    @test read(s["misfit"]) ≈ _TOTAL[best_idx] atol = 1e-12
                    @test read(s["origin_time_shift"]) ≈ mean(expected_shifts) atol = 1e-12
                    @test !isempty(String(read(s["origin_time"])))
                    mt = read(s["moment_tensor"])
                    @test length(mt) == 6
                    @test all(isfinite, mt)
                    @test MT.scalar_moment(mt) ≈ 1.0 atol = 1e-12
                    @test haskey(s, "scalar_moment") &&
                          isfinite(read(s["scalar_moment"])) &&
                          read(s["scalar_moment"]) > 0.0
                    @test haskey(s, "magnitude")
                    @test read(s["magnitude"]) ≈ MT.moment_to_mw(read(s["scalar_moment"])) atol =
                        1e-12
                    @test String(read(s["magnitude_method"])) == "rms_median"
                end

                @testset "/uncertainty" begin
                    u = f["/uncertainty"]
                    @test haskey(u, "strike_std") && haskey(u, "dip_std") && haskey(u, "rake_std")
                    @test haskey(u, "iso_std") && haskey(u, "clvd_std")
                    @test haskey(u, "latitude_range") && length(read(u["latitude_range"])) == 2
                    @test haskey(u, "longitude_range") && length(read(u["longitude_range"])) == 2
                    @test haskey(u, "depth_range") && length(read(u["depth_range"])) == 2
                    @test haskey(u, "magnitude_std") && isfinite(read(u["magnitude_std"]))
                    @test haskey(u, "origin_time_std") && isfinite(read(u["origin_time_std"]))
                    @test all(v -> isfinite(v), read(u["strike_std"]))
                end

                @testset "/per_phase" begin
                    pp = f["/per_phase"]
                    pids = String.(read(pp["phase_id"]))
                    @test pids == _CH
                    cc = read(pp["cross_correlation"])
                    @test length(cc) == length(pids)
                    # cross_correlation column == cc_max at best trial (per phase)
                    @test cc ≈ _CCMAX[best_idx, :] atol = 1e-12
                    ts = read(pp["time_shift"])
                    @test ts ≈ expected_shifts atol = 1e-12
                    # Every objective gets a row; channel-aligned bases populate phase columns.
                    mpm = read(pp["misfit_per_module"])
                    @test size(mpm, 1) == 6
                    @test size(mpm, 2) == length(pids)
                    for (pi, pid) in enumerate(pids)
                        channel_id = join(split(pid, ".")[1:(end - 1)], ".")
                        @test isfinite(mpm[4, pi]) == (channel_id in _PSR_CHANNEL)
                    end
                    @test all(isfinite, mpm[3, 1:length(_CH_P)])
                    @test all(isnan, mpm[3, (length(_CH_P) + 1):end])
                end

                @testset "/per_station_summary" begin
                    ps = f["/per_station_summary"]
                    mpm = read(ps["misfit_per_module"])
                    @test size(mpm) == (6, 3)
                    for (ri, name) in
                        enumerate(["LagP", "LagS", "PolarityP", "Psr", "XcorrP", "XcorrS"],)
                        expected = zeros(3)
                        h5open(status0, "r") do status
                            values = read(status["/misfits/$name"])[:, best_idx]
                            station_idx = read(status["/misfit_index/$name/station_idx"])
                            name in ("LagP", "LagS") && (values = abs.(values))
                            for (value, si) in zip(values, station_idx)
                                expected[si] += value
                            end
                        end
                        @test mpm[ri, :] ≈ expected
                    end
                    @test read(ps["misfit_total"]) ≈ _STATION_TOTAL[:, best_idx]
                end

                @testset "/summary" begin
                    s = f["/summary"]
                    @test read(s["total_trials"]) == N_trials
                    @test read(s["total_iterations"]) >= 1
                end
            end
        end

        @testset "result.toml" begin
            txt = joinpath(dir, "result.toml")
            @test isfile(txt)
            parsed = TOML.parsefile(txt)
            @test parsed["format_version"] == 1
            @test parsed["solution"]["duration"] ≈ _DURATION[_TDURATION[best_idx]]
            @test parsed["solution"]["iso"] ≈ _ISO[_TISO[best_idx]]
            @test parsed["solution"]["clvd"] ≈ _CLVD[_TCLVD[best_idx]]
            @test parsed["solution"]["latitude"] ≈ _LAT[_TLOC[best_idx]]
            @test parsed["solution"]["longitude"] ≈ _LON[_TLOC[best_idx]]
            @test parsed["solution"]["origin_time_shift"] ≈ mean(expected_shifts) atol = 1e-12
            @test parsed["solution"]["magnitude_method"] == "rms_median"
            @test isfinite(parsed["solution"]["scalar_moment"]) &&
                  parsed["solution"]["scalar_moment"] > 0.0
            @test parsed["solution"]["magnitude"] ≈
                  MT.moment_to_mw(parsed["solution"]["scalar_moment"]) atol = 1e-12
            @test isfinite(parsed["uncertainty"]["magnitude_std"])
            @test parsed["per_phase"]["phase_id"] == _CH
            @test parsed["per_phase"]["time_shift"] ≈ expected_shifts atol = 1e-12
            @test parsed["per_phase"]["misfit_modules"] ==
                  ["LagP", "LagS", "PolarityP", "Psr", "XcorrP", "XcorrS"]
            @test length(parsed["per_phase"]["cross_correlation"]) == length(_CH)
            @test parsed["per_station_summary"]["misfit_modules"] ==
                  ["LagP", "LagS", "PolarityP", "Psr", "XcorrP", "XcorrS"]
            @test parsed["summary"]["total_trials"] == N_trials
        end

        function _clone_data_dir(name)
            sub = joinpath(dir, name)
            sub_status = joinpath(sub, "status")
            mkpath(sub_status)
            db_sub = joinpath(sub, "database.h5")
            st_sub = joinpath(sub_status, "status_0.h5")
            cp(db, db_sub; force = true)
            cp(status0, st_sub; force = true)
            return sub, db_sub, st_sub
        end

        function _replace_dset!(path, dset, value)
            h5open(path, "r+") do f
                haskey(f, dset) && delete_object(f, dset)
                f[dset] = value
            end
        end

        @testset "single-trial neighborhood and negative best misfit" begin
            sub_a, _, st_a = _clone_data_dir("case_single")
            tot_a = fill(10.0, N_trials)
            tot_a[1] = 0.0
            _replace_dset!(st_a, "/aggregate/total", tot_a)
            r_a = run_stage_script(
                joinpath("scripts", "output.jl"),
                String[];
                env = Dict("DATA_DIR" => sub_a),
            )
            @test r_a.ok
            h5open(joinpath(sub_a, "output.h5"), "r") do f
                u = f["/uncertainty"]
                @test read(u["strike_std"]) == 0.0
                @test read(u["dip_std"]) == 0.0
                @test read(u["rake_std"]) == 0.0
                @test read(u["iso_std"]) == 0.0
                @test read(u["clvd_std"]) == 0.0
                @test read(u["latitude_range"]) == [_LAT[_TLOC[1]], _LAT[_TLOC[1]]]
                @test read(u["longitude_range"]) == [_LON[_TLOC[1]], _LON[_TLOC[1]]]
                @test read(u["depth_range"]) == [_DEPTH[_TLOC[1]], _DEPTH[_TLOC[1]]]
            end

            sub_b, _, st_b = _clone_data_dir("case_neg")
            tot_b = fill(10.0, N_trials)
            tot_b[1] = -2.0
            tot_b[2] = -1.95
            _replace_dset!(st_b, "/aggregate/total", tot_b)
            r_b = run_stage_script(
                joinpath("scripts", "output.jl"),
                String[];
                env = Dict("DATA_DIR" => sub_b),
            )
            @test r_b.ok
            h5open(joinpath(sub_b, "output.h5"), "r") do f
                @test read(f["/solution/misfit"]) ≈ -2.0 atol = 1e-12
                @test read(f["/uncertainty/strike_std"]) ≈ std(_STRIKE[_TS[1:2]]) atol = 1e-12
            end
        end

        @testset "circular strike_std across 0/360 wrap" begin
            sub_c, _, st_c = _clone_data_dir("case_wrap")
            i0 = only(findall(==(0.0), _STRIKE))
            i355 = only(findall(==(355.0), _STRIKE))
            i5 = only(findall(==(5.0), _STRIKE))
            i180 = only(findall(==(180.0), _STRIKE))
            s_idx_new = copy(_TS)
            s_idx_new[1:4] .= Int32[i0, i355, i5, i180]
            _replace_dset!(st_c, "/trials/strike_idx", s_idx_new)
            tot_c = fill(50.0, N_trials)
            tot_c[1:3] .= [1.0, 1.01, 1.02]
            _replace_dset!(st_c, "/aggregate/total", tot_c)

            r_c = run_stage_script(
                joinpath("scripts", "output.jl"),
                String[];
                env = Dict("DATA_DIR" => sub_c),
            )
            @test r_c.ok
            h5open(joinpath(sub_c, "output.h5"), "r") do f
                @test read(f["/uncertainty/strike_std"]) ≈ std([0.0, -5.0, 5.0]) atol = 1e-12
            end
        end

        @testset "custom Xcorr module names and station-level module" begin
            sub_m, db_m, st_m = _clone_data_dir("case_custom")
            h5open(db_m, "r+") do f
                mods = String.(read(f["/config/misfit_modules"]))
                mods_new = [m == "XcorrP" ? "WaveformP" : m for m in mods]
                push!(mods_new, "RelShift")
                delete_object(f, "/config/misfit_modules")
                f["/config/misfit_modules"] = mods_new

                HDF5.move_link(f, "/config/XcorrP", f, "/config/WaveformP")
                HDF5.move_link(f, "/XcorrP", f, "/WaveformP")
                for m in mods
                    bpath = "/config/$m/bases"
                    haskey(f, bpath) || continue
                    bs = String.(read(f[bpath]))
                    if "XcorrP" in bs
                        delete_object(f, bpath)
                        f[bpath] = [b == "XcorrP" ? "WaveformP" : b for b in bs]
                    end
                end
                rs_grp = create_group(f["/config"], "RelShift")
                rs_grp["is_composed"] = Int8(1)
                rs_grp["operator"] = "StdDev"
                rs_grp["output"] = "relative_offset"
                rs_grp["bases"] = ["LagP", "LagS"]
            end

            rel_vals = [0.1, 0.2, 0.3]
            rel_mat = zeros(Float64, 3, N_trials)
            rel_mat[:, best_idx] .= rel_vals
            h5open(st_m, "r+") do f
                HDF5.move_link(f, "/misfits/XcorrP", f, "/misfits/WaveformP")
                HDF5.move_link(f, "/misfit_index/XcorrP", f, "/misfit_index/WaveformP")
                f["/misfits/RelShift"] = rel_mat
            end

            r_m = run_stage_script(
                joinpath("scripts", "output.jl"),
                String[];
                env = Dict("DATA_DIR" => sub_m),
            )
            @test r_m.ok
            h5open(joinpath(sub_m, "output.h5"), "r") do f
                pp = f["/per_phase"]
                pids = String.(read(pp["phase_id"]))
                st_ids_p = String.(read(pp["station_id"]))
                @test length(pids) == length(_CH)
                @test all(isfinite, read(pp["cross_correlation"]))
                @test all(isfinite, read(pp["time_shift"]))
                parsed_m = TOML.parsefile(joinpath(sub_m, "result.toml"))
                mod_names = parsed_m["per_phase"]["misfit_modules"]
                rs_row = only(findall(==("RelShift"), mod_names))
                mpm_p = read(pp["misfit_per_module"])
                uniq_sta = String.(read(f["/per_station_summary/station_id"]))
                sta_map = Dict(s => rel_vals[i] for (i, s) in enumerate(uniq_sta))
                @test mpm_p[rs_row, :] ≈ [sta_map[s] for s in st_ids_p] atol = 1e-12
                mpm_s = read(f["/per_station_summary/misfit_per_module"])
                @test mpm_s[rs_row, :] ≈ rel_vals atol = 1e-12
            end
        end

        @testset "all non-finite aggregate misfit fails cleanly" begin
            sub_nf, _, st_nf = _clone_data_dir("case_all_inf")
            _replace_dset!(st_nf, "/aggregate/total", fill(Inf, N_trials))
            r_nf = run_stage_script(
                joinpath("scripts", "output.jl"),
                String[];
                env = Dict("DATA_DIR" => sub_nf),
            )
            @test !r_nf.ok
        end

        @testset "magnitude methods, precedence, gf_moment scaling, and legacy DB fallback" begin
            base_m0, base_mw = h5open(joinpath(dir, "output.h5"), "r") do f
                (read(f["/solution/scalar_moment"]), read(f["/solution/magnitude"]))
            end

            # All 4 methods via CLI flag.
            for m in MT.MAGNITUDE_METHODS
                sub_mm, _, _ = _clone_data_dir("case_mm_$m")
                r_mm = run_stage_script(
                    joinpath("scripts", "output.jl"),
                    ["--magnitude-method", m];
                    env = Dict("DATA_DIR" => sub_mm),
                )
                @test r_mm.ok
                h5open(joinpath(sub_mm, "output.h5"), "r") do f
                    @test String(read(f["/solution/magnitude_method"])) == m
                    @test isfinite(read(f["/solution/scalar_moment"]))
                    @test isfinite(read(f["/solution/magnitude"]))
                end
            end

            # Precedence: CLI > ENV > DB, plus --gf-moment scaling.
            sub_p, db_p, _ = _clone_data_dir("case_prec")
            _replace_dset!(db_p, "/config/magnitude_method", "rms_mean")
            _replace_dset!(db_p, "/config/gf_moment", 1.0e10)

            r_db = run_stage_script(
                joinpath("scripts", "output.jl"),
                String[];
                env = Dict("DATA_DIR" => sub_p),
            )
            @test r_db.ok
            h5open(joinpath(sub_p, "output.h5"), "r") do f
                @test String(read(f["/solution/magnitude_method"])) == "rms_mean"
                @test read(f["/solution/scalar_moment"]) > base_m0 * 1.0e9
            end

            r_env = run_stage_script(
                joinpath("scripts", "output.jl"),
                String[];
                env = Dict("DATA_DIR" => sub_p, "FM_MAGNITUDE_METHOD" => "lsq_median"),
            )
            @test r_env.ok
            h5open(joinpath(sub_p, "output.h5"), "r") do f
                @test String(read(f["/solution/magnitude_method"])) == "lsq_median"
            end

            gf_scale = 1.0e13
            r_cli = run_stage_script(
                joinpath("scripts", "output.jl"),
                ["--magnitude-method", "rms_median", "--gf-moment", string(gf_scale)];
                env = Dict("DATA_DIR" => sub_p, "FM_MAGNITUDE_METHOD" => "lsq_global"),
            )
            @test r_cli.ok
            h5open(joinpath(sub_p, "output.h5"), "r") do f
                @test String(read(f["/solution/magnitude_method"])) == "rms_median"
                @test read(f["/solution/scalar_moment"]) ≈ base_m0 * gf_scale rtol = 1e-12
                @test read(f["/solution/magnitude"]) ≈ base_mw + (2.0 / 3.0) * log10(gf_scale) atol =
                    1e-12
            end

            # Legacy DB without /config/gf_moment or /config/magnitude_method falls back cleanly.
            sub_leg, db_leg, _ = _clone_data_dir("case_legacy_mag")
            h5open(db_leg, "r+") do f
                delete_object(f, "/config/gf_moment")
                delete_object(f, "/config/magnitude_method")
            end
            r_leg = run_stage_script(
                joinpath("scripts", "output.jl"),
                String[];
                env = Dict("DATA_DIR" => sub_leg),
            )
            @test r_leg.ok
            h5open(joinpath(sub_leg, "output.h5"), "r") do f
                @test String(read(f["/solution/magnitude_method"])) == "rms_median"
                @test read(f["/solution/scalar_moment"]) ≈ base_m0 rtol = 1e-12
            end

            # Invalid method fails cleanly.
            r_bad = run_stage_script(
                joinpath("scripts", "output.jl"),
                ["--magnitude-method", "no_such_method"];
                env = Dict("DATA_DIR" => sub_leg),
            )
            @test !r_bad.ok
        end
    end
end
