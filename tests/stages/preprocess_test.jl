# preprocess_test.jl — Stage 2 (preprocess) tests.
#
# Runs `scripts/preprocess.jl` against a prepared `status_0.h5` (strategy
# written like input.jl) and asserts `/trials`: index-only Cartesian product
# of location × freq × duration × strike × dip × rake × iso × clvd,
# 1-based into /paraspace axes.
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
        status0 = joinpath(status_dir, "status_0.h5")

        # Full-space 5° grid (same as input.jl status_0), all iso/clvd/locations/freqs/durations.
        strategy = IO.Strategy(
            Int32.(1:72),
            Int32.(1:19),
            Int32.(1:37),
            Int32[1, 2],     # /paraspace/iso
            Int32[1, 2],     # /paraspace/clvd
            Int32[1, 2, 3],  # /paraspace/location
            Int32[1],        # /paraspace/frequency
            Int32[1, 2, 3],  # /paraspace/duration
            Int32(0),
        )
        # create file then write strategy into it
        h5open(status0, "w") do f
        end
        IO.write_strategy(status0, strategy)

        r = run_stage_script(
            joinpath("scripts", "preprocess.jl"),
            String[];
            env = Dict("DATA_DIR" => dir),
        )
        @testset "stage run" begin
            @test r.ok
        end

        @testset "/trials" begin
            h5open(status0, "r") do f
                tr = f["/trials"]
                strike_idx = read(tr["strike_idx"])
                dip_idx = read(tr["dip_idx"])
                rake_idx = read(tr["rake_idx"])
                iso_idx = read(tr["iso_idx"])
                clvd_idx = read(tr["clvd_idx"])
                location_idx = read(tr["location_idx"])
                freq_idx = read(tr["freq_idx"])
                duration_idx = read(tr["duration_idx"])
                n_trials = read(tr["N_trials"])
                nd = length(read(f["/strategy"]["strike_indices"]))

                expected = Int(72 * 19 * 37 * 2 * 2 * 3 * 1 * 3)
                @test n_trials == expected
                @test length(strike_idx) == expected
                @test length(dip_idx) == expected
                @test length(rake_idx) == expected
                @test length(iso_idx) == expected
                @test length(clvd_idx) == expected
                @test length(location_idx) == expected
                @test length(freq_idx) == expected
                @test length(duration_idx) == expected

                # index ranges: 1-based into /paraspace axes
                @test all(1 .<= strike_idx .<= 72)
                @test all(1 .<= dip_idx .<= 19)
                @test all(1 .<= rake_idx .<= 37)
                @test all(1 .<= iso_idx .<= 2)
                @test all(1 .<= clvd_idx .<= 2)
                @test all(1 .<= location_idx .<= 3)
                @test all(freq_idx .== 1)
                @test all(1 .<= duration_idx .<= 3)

                # uniformity: location is outermost, each value forms a contiguous block of n/3 trials
                @test all(count(==(s), strike_idx) == expected ÷ 72 for s in 1:72)
                @test count(==(1), iso_idx) == expected ÷ 2
                @test count(==(1), clvd_idx) == expected ÷ 2
                @test count(==(1), location_idx) == expected ÷ 3
                @test location_idx[1:(expected ÷ 3)] == fill(Int32(1), expected ÷ 3)
                @test all(sort(unique(location_idx)) == [1, 2, 3])

                # full Cartesian coverage: every combination exactly once
                combos = Set(
                    (
                        strike_idx[i],
                        dip_idx[i],
                        rake_idx[i],
                        iso_idx[i],
                        clvd_idx[i],
                        location_idx[i],
                        freq_idx[i],
                        duration_idx[i],
                    ) for i in 1:expected
                )
                @test length(combos) == expected

                @test nd == 72  # sanity: read uses /strategy group intact
            end
        end

        @testset "strategy preserved" begin
            h5open(status0, "r") do f
                st = f["/strategy"]
                @test read(st["strike_indices"]) == collect(1:72)
                @test read(st["dip_indices"]) == collect(1:19)
                @test read(st["rake_indices"]) == collect(1:37)
                @test read(st["iso_indices"]) == [1, 2]
                @test read(st["clvd_indices"]) == [1, 2]
                @test read(st["location_indices"]) == [1, 2, 3]
                @test read(st["iteration"]) == 0
            end
        end

        @testset "budgeted planning" begin
            r_budget = run_stage_script(
                joinpath("scripts", "preprocess.jl"),
                String[];
                env = Dict("DATA_DIR" => dir, "FM_TRIAL_BUDGET" => "256"),
            )
            @test r_budget.ok
            h5open(status0, "r") do f
                tr = f["/trials"]
                n_trials = read(tr["N_trials"])
                @test n_trials <= 256
                @test n_trials >= 128
                @test all(1 .<= read(tr["strike_idx"]) .<= 72)
                @test all(1 .<= read(tr["dip_idx"]) .<= 19)
                @test all(1 .<= read(tr["rake_idx"]) .<= 37)
                @test all(1 .<= read(tr["iso_idx"]) .<= 2)
                @test all(1 .<= read(tr["clvd_idx"]) .<= 2)
                @test all(1 .<= read(tr["location_idx"]) .<= 3)
            end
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
            IO.write_strategy(status0, partial)
            r_np = run_stage_script(
                joinpath("scripts", "preprocess.jl"),
                String[];
                env = Dict("DATA_DIR" => dir, "FM_TRIAL_BUDGET" => "8"),
            )
            @test r_np.ok
            h5open(status0, "r") do f
                s_idx = read(f["/trials/strike_idx"])
                @test 1 in s_idx && 5 in s_idx
            end
        end
    end
end
