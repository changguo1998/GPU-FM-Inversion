# Search module tests: expand_axis and generate_trials.
# Run from the repo root environment: julia --project=. -e 'include("shared/search/test/runtests.jl")'

using IO
using Search
using Test

@testset "expand_axis" begin
    @test Search.expand_axis(0.0, 5.0, Int32(3)) == [0.0, 5.0, 10.0]
    @test Search.expand_axis(30.0, 5.0, Int32(0)) == [30.0]
    @test Search.expand_axis(30.0, 5.0, Int32(-2)) == [30.0]
end

@testset "default_grid matches IO.DEFAULT_GRID" begin
    grid = Search.default_grid()
    @test grid == IO.DEFAULT_GRID
    @test grid.nstrike == 72 && grid.ndip == 19 && grid.nrake == 37
end

@testset "is_periodic_strike" begin
    @test Search.is_periodic_strike(0.0:5.0:355.0)
    @test Search.is_periodic_strike(0.0:10.0:350.0)
    @test Search.is_periodic_strike([0.0, 180.0])
    @test Search.is_periodic_strike([0.0, 90.0, 180.0, 270.0])
    @test !Search.is_periodic_strike([30.0])
    @test !Search.is_periodic_strike(25.0:5.0:35.0)
    @test !Search.is_periodic_strike(0.0:5.0:180.0)
    @test !Search.is_periodic_strike(10.0:5.0:355.0)
    @test !Search.is_periodic_strike([0.0, 10.0, 350.0])
end

function full_strategy()
    return IO.Strategy(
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
end

@testset "generate_trials count and nesting" begin
    trials = Search.generate_trials(full_strategy())
    n_mt = 72 * 19 * 37 * 2 * 2
    n_trials = 3 * 1 * 3 * n_mt
    @test length(trials.strike_idx) == n_trials
    @test trials.location_idx[1] == 1 &&
          trials.location_idx[3 * n_mt] == 1 &&
          trials.location_idx[3 * n_mt + 1] == 2 &&
          trials.location_idx[n_trials] == 3
    @test trials.freq_idx[1] == 1
    @test trials.duration_idx[1] == 1 &&
          trials.duration_idx[n_mt] == 1 &&
          trials.duration_idx[n_mt + 1] == 2
    @test trials.strike_idx[1] == 1 && trials.strike_idx[n_mt] == 72
    @test trials.iso_idx[1:4] == Int32[1, 1, 2, 2]
    @test trials.clvd_idx[1:4] == Int32[1, 2, 1, 2]

    compact = IO.Strategy(
        Int32[1, 2],
        Int32[1, 2],
        Int32[1, 2],
        Int32[1, 2],
        Int32[1, 2],
        Int32[1, 2],
        Int32[1, 2],
        Int32[1, 2],
        Int32(0),
    )
    ct = Search.generate_trials(compact)
    @test length(ct.strike_idx) == 256
    @test ct.clvd_idx[1:4] == Int32[1, 2, 1, 2]
    @test ct.iso_idx[1:4] == Int32[1, 1, 2, 2]
    @test ct.rake_idx[1:8] == Int32[1, 1, 1, 1, 2, 2, 2, 2]
    @test ct.dip_idx[1:16] == vcat(fill(Int32(1), 8), fill(Int32(2), 8))
    @test ct.strike_idx[1:32] == vcat(fill(Int32(1), 16), fill(Int32(2), 16))
    @test ct.duration_idx[1:64] == vcat(fill(Int32(1), 32), fill(Int32(2), 32))
    @test ct.freq_idx[1:128] == vcat(fill(Int32(1), 64), fill(Int32(2), 64))
    @test ct.location_idx == vcat(fill(Int32(1), 128), fill(Int32(2), 128))
end

@testset "generate_trials empty indices default to [1]" begin
    strategy = IO.Strategy(
        Int32[1, 2, 3],
        Int32[1, 2, 3],
        Int32[1, 2, 3],
        Int32[],
        Int32[],
        Int32[],
        Int32[],
        Int32[],
        Int32(0),
    )
    trials = Search.generate_trials(strategy)
    @test length(trials.strike_idx) == 27
    @test all(trials.iso_idx .== 1)
    @test all(trials.clvd_idx .== 1)
    @test all(trials.location_idx .== 1)
    @test all(trials.freq_idx .== 1)
    @test all(trials.duration_idx .== 1)
end

@testset "budgeted plan stays within budget and preserves global indices" begin
    strategy = IO.Strategy(
        Int32[2, 4, 6, 8, 10, 12, 14, 16],
        Int32[1, 3, 5, 7, 9],
        Int32[2, 5, 8, 11, 14, 17],
        Int32[1, 2, 3],
        Int32[2, 4],
        Int32[2, 4, 6],
        Int32[1],
        Int32[3, 5, 7],
        Int32(0),
    )
    plan = Search.budgeted_plan(strategy, 256)
    trials = Search.generate_trials(plan)
    @test length(trials.strike_idx) <= 256
    @test plan.strike_indices[1] == 2
    @test all(x -> x in strategy.strike_indices, plan.strike_indices)
    @test all(x -> x in strategy.dip_indices, plan.dip_indices)
    @test all(x -> x in strategy.rake_indices, plan.rake_indices)
    @test all(x -> x in strategy.iso_indices, plan.iso_indices)
    @test all(x -> x in strategy.clvd_indices, plan.clvd_indices)
    @test all(x -> x in strategy.location_indices, plan.location_indices)
    @test all(x -> x in strategy.duration_indices, plan.duration_indices)
    @test extrema(plan.dip_indices) == (Int32(1), Int32(9))
    @test extrema(plan.rake_indices) == (Int32(2), Int32(17))
    @test extrema(plan.iso_indices) == (Int32(1), Int32(3))
    @test extrema(plan.clvd_indices) == (Int32(2), Int32(4))
    @test extrema(plan.location_indices) == (Int32(2), Int32(6))
    @test extrema(plan.duration_indices) == (Int32(3), Int32(7))

    nonperiodic_plan = Search.budgeted_plan(strategy, 256; strike_periodic = false)
    @test extrema(nonperiodic_plan.strike_indices) == (Int32(2), Int32(16))
end

@testset "budgeted plan reaches the complete space" begin
    strategy = full_strategy()
    full_count = 72 * 19 * 37 * 2 * 2 * 3 * 1 * 3
    plan = Search.budgeted_plan(strategy, full_count)
    trials = Search.generate_trials(plan)
    @test length(trials.strike_idx) == full_count
    @test plan.strike_indices == Int32.(1:72)
    @test plan.dip_indices == Int32.(1:19)
    @test plan.rake_indices == Int32.(1:37)
    @test plan.iso_indices == Int32[1, 2]
    @test plan.clvd_indices == Int32[1, 2]
end

@testset "budgeted plan validates minimum budget" begin
    @test_throws ArgumentError Search.budgeted_plan(full_strategy(), 0)
    @test_throws ArgumentError Search.budgeted_plan(full_strategy(), 127)
    plan = Search.budgeted_plan(full_strategy(), 128)
    @test length(Search.generate_trials(plan).strike_idx) == 128
    @test plan.strike_indices == Int32[1, 37]
    @test plan.dip_indices == Int32[1, 19]
    @test plan.rake_indices == Int32[1, 37]
    @test plan.iso_indices == Int32[1, 2]
    @test plan.clvd_indices == Int32[1, 2]
end
