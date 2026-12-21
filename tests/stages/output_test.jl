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

using IO, Search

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
                end

                @testset "/uncertainty" begin
                    u = f["/uncertainty"]
                    @test haskey(u, "strike_std") && haskey(u, "dip_std") && haskey(u, "rake_std")
                    @test haskey(u, "iso_std") && haskey(u, "clvd_std")
                    @test haskey(u, "latitude_range") && length(read(u["latitude_range"])) == 2
                    @test haskey(u, "longitude_range") && length(read(u["longitude_range"])) == 2
                    @test haskey(u, "depth_range") && length(read(u["depth_range"])) == 2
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
            @test parsed["per_phase"]["phase_id"] == _CH
            @test parsed["per_phase"]["time_shift"] ≈ expected_shifts atol = 1e-12
            @test parsed["per_phase"]["misfit_modules"] ==
                  ["LagP", "LagS", "PolarityP", "Psr", "XcorrP", "XcorrS"]
            @test length(parsed["per_phase"]["cross_correlation"]) == length(_CH)
            @test parsed["per_station_summary"]["misfit_modules"] ==
                  ["LagP", "LagS", "PolarityP", "Psr", "XcorrP", "XcorrS"]
            @test parsed["summary"]["total_trials"] == N_trials
        end
    end
end
