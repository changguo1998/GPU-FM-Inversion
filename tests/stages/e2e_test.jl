# e2e_test.jl — End-to-end pipeline test (input → preprocess → forward → assess → output → report).
#
# Drives the real `driver.sh` on a fresh synthetic event and asserts the single
# iteration loop: driver exits 0, converges after one iteration, and `output.h5`
# recovers the true moment tensor, 3D location, ISO/CLVD, STF σ, and derived
# origin time. Also runs a second focused test with shifted epicenter, non-zero
# ISO/CLVD, and non-zero origin time shift.
#
# Usage:
#   julia --project=. tests/stages/e2e_test.jl

using Test
using HDF5
using LinearAlgebra
using Statistics
using IO, MT

include("test_util.jl")

@testset "end-to-end pipeline" begin
    mktempdir() do dir
        make_synthetic(dir; nsta = 6, strike = 30.0, dip = 60.0, rake = 90.0)
        config = write_test_config(dir)

        drv = run_cmd(`bash $(joinpath(PROJECT_ROOT, "driver.sh")) --data-dir $dir`)
        combined_out = drv.stdout * "\n" * drv.stderr
        if get(ENV, "FM_REPORT_TIMING", "0") == "1"
            for line in split(combined_out, '\n')
                occursin("timing ms", line) && println(line)
            end
        end

        out_path = joinpath(dir, "output.h5")
        plan0 = joinpath(dir, "status", "plan_0.h5")
        assess0 = joinpath(dir, "status", "assess_0.h5")
        @testset "driver run" begin
            @test drv.ok
            expected_backend = get(ENV, "FM_TEST_CUDA", "0") == "1" ? "cuda" : "cpu"
            @test occursin("selected backend=$expected_backend", combined_out)
            if expected_backend == "cuda"
                @test occursin("device=0 (NVIDIA", combined_out)
                @test occursin("CUDA timing ms", combined_out)
            end
            @test isfile(out_path)
            @test isfile(joinpath(dir, "result.toml"))
            @test isfile(joinpath(dir, "report.md"))
            @test isfile(plan0)
            @test isfile(assess0)
            @test !isfile(joinpath(dir, "status", "intermediates_0.h5"))
            @test isfile(joinpath(dir, ".decision.txt"))
            @test isempty(read(joinpath(dir, ".decision.txt"), String))
        end

        @testset "convergence" begin
            @test h5open(f -> read(f["/plan/N_trials"]), plan0, "r") == 2_429_568
            h5open(assess0, "r") do f
                @test String(read(f["/meta/save_level"])) == "compact"
                @test read(f["/meta/N_trials"]) == 2_429_568
                @test !haskey(f, "/misfits")
                for m in ("XcorrP", "XcorrS", "LagP", "LagS", "Psr", "PolarityP")
                    @test haskey(f, "/top_k/misfits/$m")
                end
                for key in ("XcorrP", "XcorrS")
                    @test haskey(f, "/top_k/intermediates/$key/cc_max")
                    @test haskey(f, "/top_k/intermediates/$key/best_lag")
                end
                @test all(iszero, read(f["/top_k/misfits/LagP"])[:, 1])
                @test all(iszero, read(f["/top_k/misfits/LagS"])[:, 1])
                @test maximum(read(f["/top_k/misfits/Psr"])[:, 1]) < 1.0e-3
                @test maximum(read(f["/top_k/misfits/PolarityP"])[:, 1]) < 2.0e-3
            end
        end

        @testset "solution recovers true source" begin
            h5open(out_path, "r") do f
                s = f["/solution"]
                lat = read(s["latitude"])
                lon = read(s["longitude"])
                depth = read(s["depth"])
                location_idx = read(s["location_idx"])
                iso = read(s["iso"])
                clvd = read(s["clvd"])
                duration = read(s["duration"])
                duration_idx = read(s["duration_idx"])
                origin_time_shift = read(s["origin_time_shift"])
                origin_time = String(read(s["origin_time"]))
                misfit = read(s["misfit"])

                mt = read(s["moment_tensor"])
                mt_true = sdr_to_mt(30.0, 60.0, 90.0, 0.0, 0.0)
                @test maximum(abs.(mt .- mt_true)) < 1.0e-12
                @test lat == 0.0
                @test lon == 0.0
                @test depth == 10.0
                @test location_idx == 2
                @test iso == 0.0
                @test clvd == 0.0
                @test duration == 0.2
                @test duration_idx == 2
                @test origin_time_shift == 0.0
                @test origin_time == "2024-01-01T00:00:00.000"
                @test misfit ≈ 0.0036231623414367305 rtol = 1.0e-6
                @test String(read(s["magnitude_method"])) == "rms_median"
                m0 = read(s["scalar_moment"])
                @test m0 ≈ 1.0 / norm(mt_true) rtol = 1.0e-2
                @test read(s["magnitude"]) ≈ MT.moment_to_mw(m0) atol = 1.0e-12
                @test read(f["/uncertainty/magnitude_std"]) < 0.05

                smry = f["/summary"]
                @test read(smry["total_trials"]) == 2_429_568
                @test read(smry["total_iterations"]) == 1
            end
        end

        @testset "cached mode matches stream mode" begin
            mktempdir() do run2
                drv_cached = run_cmd(
                    `bash $(joinpath(PROJECT_ROOT, "driver.sh")) --data-dir $dir --run-dir $run2 --skip-input --mode cached`,
                )
                @test drv_cached.ok
                @test isfile(joinpath(run2, "status", "intermediates_0.h5"))
                @test isfile(joinpath(run2, "output.h5"))
                h5open(out_path, "r") do fs
                    h5open(joinpath(run2, "output.h5"), "r") do fc
                        for field in (
                            "misfit",
                            "moment_tensor",
                            "location_idx",
                            "duration_idx",
                            "origin_time_shift",
                            "magnitude",
                        )
                            @test read(fc["/solution/$field"]) == read(fs["/solution/$field"])
                        end
                    end
                end
            end
        end
    end
end

@testset "non-DC, shifted epicenter, and origin-time recovery" begin
    mktempdir() do dir
        target_mw = 4.5
        gf_ref = 1.0e13
        target_m0 = MT.mw_to_moment(target_mw)
        make_synthetic(
            dir;
            nsta = 6,
            strike = 30.0,
            dip = 60.0,
            rake = 90.0,
            lat = 0.05,
            lon = -0.05,
            depth = 10.0,
            iso = 0.2,
            clvd = -0.2,
            origin_shift = 0.25,
            stf_sigma = 0.2,
            moment_scale = target_m0 / gf_ref,
        )
        config = write_test_config(dir)
        cfg = read(config, String)
        cfg = replace(
            cfg,
            "Config.@objective LagP = lagCC(p_observed, p_synthetic; maxlag = 3)\n" => "",
        )
        cfg = replace(
            cfg,
            "Config.@objective LagS = lagCC(s_observed, s_synthetic; maxlag = 3)\n" => "",
        )
        cfg = replace(
            cfg,
            r"Config\.locations\(\) = .*" => "Config.locations() = [(0.0, 0.0, 5.0), (0.0, 0.0, 10.0), (0.05, -0.05, 10.0), (0.05, -0.05, 15.0)]",
        )
        cfg = replace(
            cfg,
            r"Config\.mt_grid\(\) =[\s\S]*?\)\n?" => "Config.mt_grid() = (strike = 25:5:35, dip = 55:5:65, rake = 80:5:90, iso = [-0.2, 0.0, 0.2], clvd = [-0.2, 0.0, 0.2])\n",
        )
        cfg = replace(cfg, r"Config\.durations\(\) = .*" => "Config.durations() = [0.2]")
        cfg *= "\nConfig.gf_moment() = 1.0e13\n"
        write(config, cfg)

        @test run_stage_script(joinpath("scripts", "input.jl"), [config]).ok
        db = joinpath(dir, "database.h5")
        status_dir = joinpath(dir, "status")
        plan0 = joinpath(status_dir, "plan_0.h5")
        inter0 = joinpath(status_dir, "intermediates_0.h5")
        assess0 = joinpath(status_dir, "assess_0.h5")

        @test run_stage_script(
            joinpath("scripts", "preprocess.jl"),
            String[];
            env = Dict("DATA_DIR" => dir),
        ).ok
        @test h5open(f -> read(f["/plan/N_trials"]), plan0, "r") == 972

        @test run_forward(db, plan0, inter0).ok
        @test run_stage_script(
            joinpath("scripts", "assess.jl"),
            [db, plan0, inter0, assess0];
            env = Dict("DATA_DIR" => dir),
        ).ok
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
            s = f["/solution"]
            @test read(s["latitude"]) ≈ 0.05
            @test read(s["longitude"]) ≈ -0.05
            @test read(s["depth"]) ≈ 10.0
            @test read(s["location_idx"]) == 3
            @test read(s["iso"]) ≈ 0.2
            @test read(s["clvd"]) ≈ -0.2
            @test read(s["moment_tensor"]) ≈ sdr_to_mt(30.0, 60.0, 90.0, 0.2, -0.2) atol = 1.0e-12
            @test read(s["origin_time_shift"]) ≈ 0.25 atol = 0.01
            @test String(read(s["origin_time"])) == "2024-01-01T00:00:00.250"
            @test read(s["magnitude"]) ≈ target_mw atol = 0.01
            @test read(s["scalar_moment"]) ≈ target_m0 rtol = 0.02
            @test read(f["/uncertainty/magnitude_std"]) < 0.05
        end
    end
end

@testset "cross-band P/S joint inversion end-to-end" begin
    mktempdir() do dir
        make_synthetic(dir; nsta = 6, npts = 4000, strike = 30.0, dip = 60.0, rake = 90.0)
        config = write_test_config(dir)
        cfg = read(config, String)
        cfg = replace(cfg, "nt = 2000" => "nt = 4000")
        cfg = replace(
            cfg,
            "s_observed = observed(S; band = (0.5, 2.0), window = (-2, 8), filter_order = 4)" => "s_observed = observed(S; band = (0.1, 0.5), window = (-0.5, 2.5), filter_order = 4)",
        )
        cfg = replace(
            cfg,
            "s_synthetic = synthetic(S; band = (0.5, 2.0), window = (-2, 8), filter_order = 4)" => "s_synthetic = synthetic(S; band = (0.1, 0.5), window = (-0.5, 2.5), filter_order = 4)",
        )
        cfg = replace(
            cfg,
            "Config.@objective XcorrS = 1 - maxCC(s_observed, s_synthetic; maxlag = 3)" => "Config.@objective XcorrS = 1 - maxCC(s_observed, s_synthetic; maxlag = 1.5)",
        )
        cfg = replace(
            cfg,
            "Config.@objective LagS = lagCC(s_observed, s_synthetic; maxlag = 3)" => "Config.@objective LagS = lagCC(s_observed, s_synthetic; maxlag = 1.5)",
        )
        cfg = replace(
            cfg,
            r"Config\.freq_bands\(\) = .*" => "Config.freq_bands() = [(0.1, 0.5), (0.5, 2.0)]",
        )
        cfg = replace(
            cfg,
            r"Config\.locations\(\) = .*" => "Config.locations() = [(0.0, 0.0, 5.0), (0.0, 0.0, 10.0)]",
        )
        cfg = replace(
            cfg,
            r"Config\.mt_grid\(\) =[\s\S]*?\)\n?" => "Config.mt_grid() = (strike = 25:5:35, dip = 55:5:65, rake = 85:5:90, iso = [0.0], clvd = [0.0])\n",
        )
        cfg = replace(cfg, r"Config\.durations\(\) = .*" => "Config.durations() = [0.2]")
        write(config, cfg)

        drv = run_cmd(`bash $(joinpath(PROJECT_ROOT, "driver.sh")) --data-dir $dir`)
        @test drv.ok
        h5open(joinpath(dir, "output.h5"), "r") do f
            s = f["/solution"]
            @test read(s["depth"]) == 10.0
            @test read(s["origin_time_shift"]) == 0.0
            @test read(s["moment_tensor"]) ≈ sdr_to_mt(30.0, 60.0, 90.0, 0.0, 0.0) atol = 1.0e-12
        end
        plot_wf = run_cmd(
            `bash $(joinpath(PROJECT_ROOT, "plot_waveforms.sh")) --data-dir $dir --backend gnuplot`,
        )
        @test plot_wf.ok
        @test isfile(joinpath(dir, "figures", "waveform_comparison.png"))
    end
end

@testset "resampled end-to-end inversion (Config.sample_rate)" begin
    mktempdir() do dir
        make_synthetic(dir; nsta = 6, strike = 30.0, dip = 60.0, rake = 90.0)
        config = write_test_config(dir)
        cfg = read(config, String)
        cfg = replace(
            cfg,
            r"Config\.locations\(\) = .*" => "Config.locations() = [(0.0, 0.0, 5.0), (0.0, 0.0, 10.0), (0.0, 0.0, 15.0)]",
        )
        cfg = replace(
            cfg,
            r"Config\.mt_grid\(\) =[\s\S]*?\)\n?" => "Config.mt_grid() = (strike = 25:5:35, dip = 55:5:65, rake = 85:5:90, iso = [0.0], clvd = [0.0])\n",
        )
        cfg = replace(cfg, r"Config\.durations\(\) = .*" => "Config.durations() = [0.1, 0.2, 0.3]")
        cfg *= "\nConfig.sample_rate() = 25.0\n"
        write(config, cfg)

        drv = run_cmd(`bash $(joinpath(PROJECT_ROOT, "driver.sh")) --data-dir $dir`)
        @test drv.ok
        h5open(joinpath(dir, "database.h5"), "r") do f
            @test read(f["/config/sample_rate"]) == 25.0
            @test all(dt -> isapprox(dt, 0.04; rtol = 1.0e-12), read(f["/station/dt"]))
        end
        h5open(joinpath(dir, "output.h5"), "r") do f
            s = f["/solution"]
            mt = read(s["moment_tensor"])
            mt_true = sdr_to_mt(30.0, 60.0, 90.0, 0.0, 0.0)
            @test maximum(abs.(mt .- mt_true)) < 1.0e-12
            @test read(s["depth"]) == 10.0
            @test read(s["duration"]) == 0.2
            @test read(s["origin_time_shift"]) == 0.0
            @test read(s["misfit"]) < 0.01
            @test read(s["scalar_moment"]) ≈ 1.0 / norm(mt_true) rtol = 0.02
        end

        cmp_dir = joinpath(dir, "wf_cmp")
        cmp_res = run_stage_script(
            joinpath("scripts", "extract_waveform_comparison.jl"),
            [
                joinpath(dir, "database.h5"),
                joinpath(dir, "status", "plan_0.h5"),
                joinpath(dir, "status", "assess_0.h5"),
                joinpath(dir, "output.h5"),
                cmp_dir,
            ],
        )
        @test cmp_res.ok
        @test isfile(joinpath(cmp_dir, "001_P.dat"))
    end
end
