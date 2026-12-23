# preprocess_test.jl — Stage 2 (preprocess) tests.
#
# Runs `scripts/preprocess.jl` against a prepared `status/strategy_0.h5`
# and asserts immutable `status/plan_0.h5` containing compact `/plan` axes.
#
# Usage:
#   julia --project=. tests/stages/preprocess_test.jl

using Test
using HDF5

using IO, Search

include("test_util.jl")

@testset "preprocess stage" begin
    mktempdir() do dir
        status_dir = joinpath(dir, "status")
        mkpath(status_dir)
        strategy0 = joinpath(status_dir, "strategy_0.h5")
        plan0 = joinpath(status_dir, "plan_0.h5")

        strategy = IO.Strategy(
            Int32.(1:72),
            Int32.(1:19),
            Int32.(1:37),
            Int32[1, 2],
            Int32[1, 2],
            Int32[1, 2, 3],
            Int32[1],
            Int32[1, 2, 3],
            Int32(0),
        )
        IO.write_strategy(strategy0, strategy)

        r = run_stage_script(
            joinpath("scripts", "preprocess.jl"),
            String[];
            env = Dict("DATA_DIR" => dir),
        )
        @testset "stage run" begin
            @test r.ok
            @test isfile(plan0)
            @test isfile(joinpath(dir, "preprocess.log"))
        end

        @testset "/plan schema" begin
            p = IO.read_plan(plan0)
            expected = Int64(72 * 19 * 37 * 2 * 2 * 3 * 1 * 3)
            @test Search.plan_n_trials(p) == expected
            @test p.strike_indices == Int32.(1:72)
            @test p.dip_indices == Int32.(1:19)
            @test p.rake_indices == Int32.(1:37)
            @test p.iso_indices == Int32[1, 2]
            @test p.clvd_indices == Int32[1, 2]
            @test p.location_indices == Int32[1, 2, 3]
            @test p.freq_indices == Int32[1]
            @test p.duration_indices == Int32[1, 2, 3]
            @test p.iteration == Int32(0)
            h5open(plan0, "r") do f
                @test read(f["/plan/N_trials"]) === expected
                @test !haskey(f, "/trials")
                @test !haskey(f, "/strategy")
            end
        end

        @testset "strategy untouched" begin
            s = IO.read_strategy(strategy0)
            @test s.strike_indices == Int32.(1:72)
            @test s.iteration == Int32(0)
            h5open(strategy0, "r") do f
                @test !haskey(f, "/trials")
                @test !haskey(f, "/plan")
            end
        end

        @testset "budgeted planning and RUN_DIR isolation" begin
            run_dir = joinpath(dir, "run_budget")
            r_budget = run_stage_script(
                joinpath("scripts", "preprocess.jl"),
                String[];
                env = Dict("DATA_DIR" => dir, "RUN_DIR" => run_dir, "FM_TRIAL_BUDGET" => "256"),
            )
            @test r_budget.ok
            run_plan0 = joinpath(run_dir, "status", "plan_0.h5")
            @test isfile(run_plan0)
            @test isfile(joinpath(run_dir, "preprocess.log"))
            p = IO.read_plan(run_plan0)
            n_trials = Search.plan_n_trials(p)
            @test 128 <= n_trials <= 256
            @test all(1 .<= p.strike_indices .<= 72)
            @test all(1 .<= p.dip_indices .<= 19)
            @test all(1 .<= p.rake_indices .<= 37)
            @test all(1 .<= p.iso_indices .<= 2)
            @test all(1 .<= p.clvd_indices .<= 2)
            @test all(1 .<= p.location_indices .<= 3)
            # Original data dir plan_0.h5 remains untouched
            @test Search.plan_n_trials(IO.read_plan(plan0)) ==
                  Int64(72 * 19 * 37 * 2 * 2 * 3 * 1 * 3)
        end

        @testset "non-periodic strike endpoint coverage" begin
            db_path = joinpath(dir, "database.h5")
            h5open(db_path, "w") do f
                ps = create_group(f, "paraspace")
                write(ps, "strike", [25.0, 30.0, 35.0, 40.0, 45.0])
            end
            partial = IO.Strategy(
                Int32.(1:5),
                Int32[1, 2],
                Int32[1, 2],
                Int32[1],
                Int32[1],
                Int32[1],
                Int32[1],
                Int32[1],
                Int32(0),
            )
            IO.write_strategy(strategy0, partial)
            r_np = run_stage_script(
                joinpath("scripts", "preprocess.jl"),
                String[];
                env = Dict("DATA_DIR" => dir, "FM_TRIAL_BUDGET" => "8"),
            )
            @test r_np.ok
            p = IO.read_plan(plan0)
            @test 1 in p.strike_indices && 5 in p.strike_indices
        end
    end
end
