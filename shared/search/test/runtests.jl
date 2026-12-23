# Search module tests: expand_axis, budgeted planning, and virtual /plan decoding.
# Run from the repo root environment: julia --project=. shared/search/test/runtests.jl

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

@testset "virtual plan counts and exhaustive decode parity" begin
    plan = Search.plan_from_strategy(full_strategy())
    n_mt = Int64(72 * 19 * 37 * 2 * 2)
    n_combos = Int64(3 * 1 * 3)
    @test Search.plan_n_mt(plan) == n_mt
    @test Search.plan_n_combos(plan) == n_combos
    @test Search.plan_n_trials(plan) == n_combos * n_mt

    @test Search.decode_trial(plan, 1).location_idx == 1
    @test Search.decode_trial(plan, 3 * n_mt).location_idx == 1
    @test Search.decode_trial(plan, 3 * n_mt + 1).location_idx == 2
    @test Search.decode_trial(plan, n_combos * n_mt).location_idx == 3
    @test Search.decode_trial(plan, 1).duration_idx == 1
    @test Search.decode_trial(plan, n_mt).duration_idx == 1
    @test Search.decode_trial(plan, n_mt + 1).duration_idx == 2
    @test Search.decode_trial(plan, 1).strike_idx == 1
    @test Search.decode_trial(plan, n_mt).strike_idx == 72

    compact = IO.Plan(
        Int32[2, 5],
        Int32[1, 4],
        Int32[3, 7, 9],
        Int32[1, 2],
        Int32[2, 3],
        Int32[10, 20],
        Int32[3, 6],
        Int32[4, 8, 12],
        Int32(2),
    )
    expected_n = Int64(2 * 2 * 3 * 2 * 2 * 2 * 2 * 3)
    @test Search.plan_n_trials(compact) == expected_n
    t = 1
    combo = 1
    for l in compact.location_indices, f in compact.freq_indices, du in compact.duration_indices
        c = Search.decode_combo(compact, combo)
        @test c == (location_idx = l, freq_idx = f, duration_idx = du)
        for s in compact.strike_indices,
            d in compact.dip_indices,
            r in compact.rake_indices,
            iso in compact.iso_indices,
            clvd in compact.clvd_indices

            got = Search.decode_trial(compact, t)
            @test got == (
                strike_idx = s,
                dip_idx = d,
                rake_idx = r,
                iso_idx = iso,
                clvd_idx = clvd,
                location_idx = l,
                freq_idx = f,
                duration_idx = du,
            )
            @test Search.decode_freq_idx(compact, t) == f
            t += 1
        end
        combo += 1
    end
    @test_throws BoundsError Search.decode_trial(compact, 0)
    @test_throws BoundsError Search.decode_trial(compact, expected_n + 1)
    @test_throws BoundsError Search.decode_freq_idx(compact, expected_n + 1)
    @test_throws BoundsError Search.decode_combo(compact, 0)
end

@testset "plan_from_strategy empty indices default to [1]" begin
    strategy = IO.Strategy(
        Int32[1, 2, 3],
        Int32[1, 2, 3],
        Int32[1, 2, 3],
        Int32[],
        Int32[],
        Int32[],
        Int32[],
        Int32[],
        Int32(4),
    )
    p = Search.plan_from_strategy(strategy)
    @test Search.plan_n_trials(p) == Int64(27)
    @test p.iteration == Int32(4)
    @test p.iso_indices == Int32[1]
    @test p.clvd_indices == Int32[1]
    @test p.location_indices == Int32[1]
    @test p.freq_indices == Int32[1]
    @test p.duration_indices == Int32[1]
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
        Int32(1),
    )
    sp = Search.budgeted_plan(strategy, 256)
    io_plan = Search.to_io_plan(sp, strategy.iteration)
    @test Search.plan_n_trials(io_plan) <= 256
    @test io_plan.iteration == Int32(1)
    @test io_plan.strike_indices[1] == 2
    @test all(x -> x in strategy.strike_indices, io_plan.strike_indices)
    @test all(x -> x in strategy.dip_indices, io_plan.dip_indices)
    @test all(x -> x in strategy.rake_indices, io_plan.rake_indices)
    @test all(x -> x in strategy.iso_indices, io_plan.iso_indices)
    @test all(x -> x in strategy.clvd_indices, io_plan.clvd_indices)
    @test all(x -> x in strategy.location_indices, io_plan.location_indices)
    @test all(x -> x in strategy.duration_indices, io_plan.duration_indices)
    @test extrema(io_plan.dip_indices) == (Int32(1), Int32(9))
    @test extrema(io_plan.rake_indices) == (Int32(2), Int32(17))
    @test extrema(io_plan.iso_indices) == (Int32(1), Int32(3))
    @test extrema(io_plan.clvd_indices) == (Int32(2), Int32(4))
    @test extrema(io_plan.location_indices) == (Int32(2), Int32(6))
    @test extrema(io_plan.duration_indices) == (Int32(3), Int32(7))

    nonperiodic_plan = Search.budgeted_plan(strategy, 256; strike_periodic = false)
    @test extrema(nonperiodic_plan.strike_indices) == (Int32(2), Int32(16))
end

@testset "budgeted plan reaches the complete space" begin
    strategy = full_strategy()
    full_count = 72 * 19 * 37 * 2 * 2 * 3 * 1 * 3
    sp = Search.budgeted_plan(strategy, full_count)
    io_plan = Search.to_io_plan(sp, 0)
    @test Search.plan_n_trials(io_plan) == full_count
    @test io_plan.strike_indices == Int32.(1:72)
    @test io_plan.dip_indices == Int32.(1:19)
    @test io_plan.rake_indices == Int32.(1:37)
    @test io_plan.iso_indices == Int32[1, 2]
    @test io_plan.clvd_indices == Int32[1, 2]
end

@testset "budgeted plan validates minimum budget" begin
    @test_throws ArgumentError Search.budgeted_plan(full_strategy(), 0)
    @test_throws ArgumentError Search.budgeted_plan(full_strategy(), 127)
    sp = Search.budgeted_plan(full_strategy(), 128)
    io_plan = Search.to_io_plan(sp, 0)
    @test Search.plan_n_trials(io_plan) == 128
    @test io_plan.strike_indices == Int32[1, 37]
    @test io_plan.dip_indices == Int32[1, 19]
    @test io_plan.rake_indices == Int32[1, 37]
    @test io_plan.iso_indices == Int32[1, 2]
    @test io_plan.clvd_indices == Int32[1, 2]
end
