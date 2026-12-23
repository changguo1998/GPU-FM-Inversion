# report_test.jl — Markdown report generation test.
#
# Uses a compact result.toml fixture to verify report rendering independently
# of the inversion stages.

using Test
using TOML

include("test_util.jl")

@testset "report stage" begin
    mktempdir() do dir
        result = Dict{String, Any}(
            "format_version" => 1,
            "solution" => Dict{String, Any}(
                "strike" => 30.0,
                "dip" => 60.0,
                "rake" => 90.0,
                "iso" => 0.2,
                "clvd" => -0.1,
                "latitude" => 31.25,
                "longitude" => 120.75,
                "depth" => 10.0,
                "location_idx" => 2.0,
                "magnitude" => 4.5,
                "scalar_moment" => 7.079457843841373e15,
                "magnitude_method" => "rms_median",
                "origin_time" => "2024-01-01T00:00:00.250",
                "origin_time_shift" => 0.25,
                "duration" => 0.2,
                "freq_idx" => 1.0,
                "duration_idx" => 2.0,
                "misfit" => 0.001,
                "moment_tensor" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            ),
            "uncertainty" => Dict{String, Any}(
                "strike_std" => 1.0,
                "dip_std" => 2.0,
                "rake_std" => 3.0,
                "iso_std" => 0.05,
                "clvd_std" => 0.04,
                "latitude_range" => [31.2, 31.3],
                "longitude_range" => [120.7, 120.8],
                "depth_range" => [9.0, 11.0],
                "magnitude_std" => 0.02,
                "origin_time_std" => 0.01,
                "freq_test_misfit_curve" => [[NaN]],
            ),
            "summary" => Dict{String, Any}(
                "total_iterations" => 1,
                "total_trials" => 12,
                "convergence_reason" => "single iteration",
            ),
            "per_phase" => Dict{String, Any}(
                "phase_id" => ["NET.STA.Z.P", "NET.STA.Z.S"],
                "station_id" => ["NET.STA", "NET.STA"],
                "phase_type" => ["P", "S"],
                "cross_correlation" => [0.99, 0.95],
                "time_shift" => [0.24, 0.26],
                "misfit_modules" => ["XcorrP", "XcorrS"],
                "misfit_per_module" => [[0.01, 0.05], [0.02, 0.06]],
            ),
            "per_station_summary" => Dict{String, Any}(
                "station_id" => ["NET.STA"],
                "n_phases" => [2],
                "mean_cross_correlation" => [0.97],
                "misfit_modules" => ["XcorrP", "XcorrS"],
                "misfit_per_module" => [[0.01], [0.02]],
                "misfit_total" => [0.03],
            ),
        )
        open(joinpath(dir, "result.toml"), "w") do io
            TOML.print(io, result)
        end

        run = run_stage_script(
            joinpath("scripts", "report.jl"),
            String[];
            env = Dict("DATA_DIR" => dir),
        )
        @test run.ok
        report_path = joinpath(dir, "report.md")
        @test isfile(report_path)
        report = read(report_path, String)
        @test occursin("# 震源机制反演报告", report)
        @test occursin("30", report)
        @test occursin("ISO (ζ)", report)
        @test occursin("CLVD (χ)", report)
        @test occursin("Latitude (deg)", report)
        @test occursin("Longitude (deg)", report)
        @test occursin("| Magnitude (Mw) | 4.5 |", report)
        @test occursin("Scalar moment M0 (N·m)", report)
        @test occursin("| Magnitude method | rms_median |", report)
        @test occursin("| Magnitude std (Mw) | 0.02 |", report)
        @test occursin("Origin time", report)
        @test occursin("2024-01-01T00:00:00.250", report)
        @test occursin("Origin time shift (s)", report)
        @test occursin("Time shift (s)", report)
        @test occursin("NET.STA.Z.P", report)
        @test occursin("Misfit XcorrP", report)
        @test occursin("未归一化、未加权", report)
        @test occursin("Total misfit", report)
        @test occursin("N/A", report)
        @test occursin("[Mxx, Myy, Mzz, Mxy, Mxz, Myz]", report)
        @test !occursin("[[N/A]]", report)
    end

    @testset "CLI precedence and blank DATA_DIR" begin
        mktempdir() do dir_arg
            mktempdir() do dir_env
                for (d, strike) in ((dir_arg, 123.0), (dir_env, 45.0))
                    open(joinpath(d, "result.toml"), "w") do io
                        TOML.print(
                            io,
                            Dict("format_version" => 1, "solution" => Dict("strike" => strike)),
                        )
                    end
                end
                run = run_stage_script(
                    joinpath("scripts", "report.jl"),
                    [dir_arg];
                    env = Dict("DATA_DIR" => dir_env),
                )
                @test run.ok
                report = read(joinpath(dir_arg, "report.md"), String)
                @test occursin("| Strike (deg) | 123 |", report)
                @test !isfile(joinpath(dir_env, "report.md"))

                bad_run = run_stage_script(
                    joinpath("scripts", "report.jl"),
                    String[];
                    env = Dict("DATA_DIR" => "   "),
                )
                @test !bad_run.ok

                # RUN_DIR takes precedence over DATA_DIR; ARGS[1] beats both.
                mktempdir() do dir_run
                    open(joinpath(dir_run, "result.toml"), "w") do io
                        TOML.print(
                            io,
                            Dict("format_version" => 1, "solution" => Dict("strike" => 77.0)),
                        )
                    end
                    r_rundir = run_stage_script(
                        joinpath("scripts", "report.jl"),
                        String[];
                        env = Dict("DATA_DIR" => dir_env, "RUN_DIR" => dir_run),
                    )
                    @test r_rundir.ok
                    @test occursin(
                        "| Strike (deg) | 77 |",
                        read(joinpath(dir_run, "report.md"), String),
                    )
                    @test !isfile(joinpath(dir_env, "report.md"))
                end
            end
        end
    end

    @testset "blank strings, nested NaN, header escaping, and time_shift length" begin
        mktempdir() do dir
            result = Dict{String, Any}(
                "format_version" => 2,
                "solution" => Dict{String, Any}(
                    "origin_time" => "",
                    "moment_tensor" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                ),
                "uncertainty" => Dict{String, Any}("freq_test_misfit_curve" => [[NaN]]),
                "per_phase" => Dict{String, Any}(
                    "phase_id" => ["NET.STA.Z.P"],
                    "station_id" => ["NET.STA"],
                    "phase_type" => ["P"],
                    "cross_correlation" => [0.95],
                    "time_shift" => [0.1, 0.2],
                    "misfit_modules" => ["Mod|A"],
                    "misfit_per_module" => [[0.01, 0.02]],
                ),
                "per_station_summary" => Dict{String, Any}(
                    "station_id" => ["NET.STA"],
                    "n_phases" => [1],
                    "mean_cross_correlation" => [0.95],
                    "misfit_modules" => ["Mod|A"],
                    "misfit_per_module" => [[0.03]],
                    "misfit_total" => [0.03],
                ),
            )
            open(joinpath(dir, "result.toml"), "w") do io
                TOML.print(io, result)
            end

            run = run_stage_script(joinpath("scripts", "report.jl"), [dir];)
            @test run.ok
            @test occursin("format_version=2", run.stderr)
            report = read(joinpath(dir, "report.md"), String)
            @test occursin("| Origin time | N/A |", report)
            @test occursin("| Magnitude (Mw) | N/A |", report)
            @test occursin("| Scalar moment M0 (N·m) | N/A |", report)
            @test occursin("| Magnitude method | N/A |", report)
            @test occursin("| Magnitude std (Mw) | N/A |", report)
            @test occursin("| Frequency test misfit curve | N/A |", report)
            @test !occursin("[[N/A]]", report)
            @test occursin("Misfit Mod\\|A", report)
            @test occursin("| N/A | N/A | N/A | N/A | 0.2 | 0.02 |", report)
        end
    end
end
