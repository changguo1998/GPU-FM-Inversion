# driver_plot_test.jl — CLI checks for driver.sh and end-to-end plotting tests.
#
# Covers driver.sh argument/error handling, space-containing data directories
# with --trial-budget, --skip-input --run-dir reuse, plot.sh, and
# plot_waveforms.sh (FP64, FP32, and renamed P-only Xcorr modules).

using Test
using HDF5

include("test_util.jl")

const PNG_MAGIC = UInt8[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]

function is_valid_png(path::AbstractString)::Bool
    isfile(path) || return false
    bytes = read(path)
    return length(bytes) >= length(PNG_MAGIC) && bytes[1:length(PNG_MAGIC)] == PNG_MAGIC
end

@testset "driver.sh CLI and error handling" begin
    driver = joinpath(PROJECT_ROOT, "driver.sh")

    r_no_dir = run_cmd(`bash $driver`)
    @test !r_no_dir.ok
    @test occursin("data directory not specified", r_no_dir.stderr)
    @test !occursin("unbound variable", r_no_dir.stderr)

    r_missing_dir_val = run_cmd(`bash $driver --data-dir`)
    @test !r_missing_dir_val.ok
    @test occursin("Usage:", r_missing_dir_val.stderr)

    r_missing_budget_val = run_cmd(`bash $driver --data-dir /tmp --trial-budget`)
    @test !r_missing_budget_val.ok
    @test occursin("Usage:", r_missing_budget_val.stderr)

    mktempdir() do root
        missing_dir = joinpath(root, "does-not-exist")
        r_not_found = run_cmd(`bash $driver --data-dir $missing_dir`)
        @test !r_not_found.ok
        @test occursin("data directory not found", r_not_found.stderr)

        empty_dir = joinpath(root, "no config")
        mkpath(empty_dir)
        r_no_cfg = run_cmd(`bash $driver --data-dir $empty_dir`)
        @test !r_no_cfg.ok
        @test occursin("config file not found", r_no_cfg.stderr)

        r_bad_save = run_cmd(`bash $driver --data-dir $empty_dir --save-level invalid`)
        @test !r_bad_save.ok
        @test occursin("invalid --save-level", r_bad_save.stderr)

        r_bad_mode = run_cmd(`bash $driver --data-dir $empty_dir --mode invalid`)
        @test !r_bad_mode.ok
        @test occursin("invalid --mode", r_bad_mode.stderr)

        r_bad_topk = run_cmd(`bash $driver --data-dir $empty_dir --top-k 0`)
        @test !r_bad_topk.ok
        @test occursin("invalid --top-k", r_bad_topk.stderr)

        r_skip_missing = run_cmd(`bash $driver --data-dir $empty_dir --skip-input`)
        @test !r_skip_missing.ok
        @test occursin("database.h5 not found", r_skip_missing.stderr)
    end
end

@testset "plot.sh and plot_waveforms.sh error handling" begin
    plot_sh = joinpath(PROJECT_ROOT, "plot.sh")
    plot_wf_sh = joinpath(PROJECT_ROOT, "plot_waveforms.sh")

    r_plot_no_dir = run_cmd(`bash $plot_sh`)
    @test !r_plot_no_dir.ok
    @test occursin("--data-dir is required", r_plot_no_dir.stderr)

    mktempdir() do dir
        r_bad_backend = run_cmd(`bash $plot_sh --data-dir $dir --backend invalid`)
        @test !r_bad_backend.ok
        @test occursin("unsupported backend", r_bad_backend.stderr)

        if Sys.which("gnuplot") !== nothing
            r_missing_status = run_cmd(`bash $plot_wf_sh --data-dir $dir`)
            @test !r_missing_status.ok
            @test occursin("required pipeline output not found", r_missing_status.stderr)
        end
    end
end

@testset "mini pipeline in space path and plotting" begin
    mktempdir() do root
        dir = joinpath(root, "event space")
        make_synthetic(dir; nsta = 3, strike = 30.0, dip = 60.0, rake = 90.0)
        write_test_config(dir)

        driver = joinpath(PROJECT_ROOT, "driver.sh")
        drv = run_cmd(`bash $driver --data-dir $dir --trial-budget 128`)
        @test drv.ok
        @test isfile(joinpath(dir, "output.h5"))
        @test isfile(joinpath(dir, "result.toml"))
        @test isfile(joinpath(dir, "report.md"))
        @test isfile(joinpath(dir, "driver.log"))
        @test !isfile(joinpath(dir, "status", "intermediates_0.h5"))

        db_path = joinpath(dir, "database.h5")
        plan_path = joinpath(dir, "status", "plan_0.h5")
        assess_path = joinpath(dir, "status", "assess_0.h5")
        out_path = joinpath(dir, "output.h5")

        # Verify --skip-input --run-dir reuses database.h5 cleanly without mutating dir/output.h5.
        run2 = joinpath(root, "rerun space")
        mkpath(run2)
        orig_mtime = stat(out_path).mtime
        drv2 =
            run_cmd(`bash $driver --data-dir $dir --run-dir $run2 --skip-input --trial-budget 128`)
        @test drv2.ok
        @test isfile(joinpath(run2, "output.h5"))
        @test isfile(joinpath(run2, "result.toml"))
        @test isfile(joinpath(run2, "report.md"))
        @test isfile(joinpath(run2, "status", "plan_0.h5"))
        @test isfile(joinpath(run2, "status", "assess_0.h5"))
        @test stat(out_path).mtime == orig_mtime

        if Sys.which("gnuplot") !== nothing
            plot_sh = joinpath(PROJECT_ROOT, "plot.sh")
            plot_wf_sh = joinpath(PROJECT_ROOT, "plot_waveforms.sh")

            r_map = run_cmd(`bash $plot_sh --data-dir $dir`)
            @test r_map.ok
            @test is_valid_png(joinpath(dir, "figures", "event_stations.png"))

            r_wf_fp64 = run_cmd(`bash $plot_wf_sh --data-dir $dir`)
            @test r_wf_fp64.ok
            @test is_valid_png(joinpath(dir, "figures", "waveform_comparison.png"))

            r_wf_run2 = run_cmd(`bash $plot_wf_sh --data-dir $dir --run-dir $run2`)
            @test r_wf_run2.ok
            @test is_valid_png(joinpath(run2, "figures", "waveform_comparison.png"))

            # Re-run forward in FP32 and verify plot_waveforms.sh accepts FP32 CC parity.
            mktempdir() do f32_dir
                f32_db = joinpath(f32_dir, "database.h5")
                cp(db_path, f32_db)
                mkpath(joinpath(f32_dir, "status"))
                f32_plan = joinpath(f32_dir, "status", "plan_0.h5")
                f32_inter = joinpath(f32_dir, "status", "intermediates_0.h5")
                f32_assess = joinpath(f32_dir, "status", "assess_0.h5")
                cp(plan_path, f32_plan)

                f32_fwd =
                    run_forward(f32_db, f32_plan, f32_inter; backend = "cpu", precision = "fp32")
                @test f32_fwd.ok

                f32_a = run_stage_script(
                    joinpath("scripts", "assess.jl"),
                    [f32_db, f32_plan, f32_inter, f32_assess];
                    env = Dict("DATA_DIR" => f32_dir),
                )
                @test f32_a.ok

                f32_out = run_stage_script(
                    joinpath("scripts", "output.jl"),
                    String[];
                    env = Dict("DATA_DIR" => f32_dir),
                )
                @test f32_out.ok

                r_wf_fp32 = run_cmd(`bash $plot_wf_sh --data-dir $f32_dir`)
                @test r_wf_fp32.ok
                @test is_valid_png(joinpath(f32_dir, "figures", "waveform_comparison.png"))
            end

            # Renamed P-only Xcorr module using deduplicated /XcorrP DB group.
            mktempdir() do ponly_dir
                ponly_db = joinpath(ponly_dir, "database.h5")
                cp(db_path, ponly_db)
                mkpath(joinpath(ponly_dir, "status"))
                cp(plan_path, joinpath(ponly_dir, "status", "plan_0.h5"))
                cp(assess_path, joinpath(ponly_dir, "status", "assess_0.h5"))
                cp(out_path, joinpath(ponly_dir, "output.h5"))

                h5open(ponly_db, "r+") do f
                    HDF5.delete_object(f, "/XcorrS")
                    cfg_grp = f["/config"]
                    HDF5.copy_object(cfg_grp, "XcorrP", cfg_grp, "WaveformP")
                    HDF5.delete_object(cfg_grp, "XcorrP")
                    HDF5.delete_object(cfg_grp, "XcorrS")
                    HDF5.delete_object(cfg_grp, "misfit_modules")
                    write(cfg_grp, "misfit_modules", ["WaveformP"])
                end

                r_wf_ponly = run_cmd(`bash $plot_wf_sh --data-dir $ponly_dir`)
                @test r_wf_ponly.ok
                @test is_valid_png(joinpath(ponly_dir, "figures", "waveform_comparison.png"))
            end
        end
    end
end
