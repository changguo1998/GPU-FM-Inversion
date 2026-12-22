using Aggregate
using Statistics
using Test

@testset "StdDev outputs" begin
    @test :relative_offset in Aggregate.StdDev.outputs()
    @test :mean in Aggregate.StdDev.outputs()
end

@testset "XCorr extractors" begin
    inter = Dict("cc_max" => [0.8 -0.6; -0.9 0.5], "best_lag" => Int32[2 -1; 0 3])
    ctx = (dt = 0.5,)
    cc = Aggregate.EXTRACTORS[(:Xcorr, :cc_max)](inter, ctx)
    @test cc ≈ [0.2 1.6; 1.9 0.5]
    sh = Aggregate.EXTRACTORS[(:Xcorr, :best_lag)](inter, ctx)
    @test sh ≈ [1.0 -0.5; 0.0 1.5]
    sh_vec = Aggregate.EXTRACTORS[(:Xcorr, :best_lag)](inter, (dt = [0.5, 0.25],))
    @test sh_vec ≈ [1.0 -0.5; 0.0 0.75]
end

@testset "StdDev composer" begin
    # two bases, each 1 phase × 2 trials, both belong to station 1
    base_misfits = [[1.0 2.0], [3.0 4.0]]
    base_station_idx = [Int32[1], Int32[1]]
    ctx = (N_stations = 1,)
    out = Aggregate.COMPOSERS[:StdDev](base_misfits, base_station_idx, ctx)
    @test :relative_offset in keys(out)
    @test out[:relative_offset][1, 1] ≈ std([1.0, 3.0])
    @test out[:relative_offset][1, 2] ≈ std([2.0, 4.0])

    # Multi-station: sta 1 has 3 phases, sta 2 has 1 phase (NaN), sta 3 has 0 phases (NaN).
    ms_bases = [[1.0 10.0; 5.0 20.0], [3.0 30.0; 7.0 40.0]]
    ms_sidx = [Int32[1, 1], Int32[1, 2]]
    ms_out = Aggregate.COMPOSERS[:StdDev](ms_bases, ms_sidx, (N_stations = 3,))
    @test ms_out[:relative_offset][1, 1] ≈ std([1.0, 5.0, 3.0])
    @test ms_out[:mean][1, 1] ≈ mean([1.0, 5.0, 3.0])
    @test ms_out[:relative_offset][1, 2] ≈ std([10.0, 20.0, 30.0])
    @test ms_out[:mean][1, 2] ≈ mean([10.0, 20.0, 30.0])
    @test all(isnan, ms_out[:relative_offset][2:3, :])
    @test all(isnan, ms_out[:mean][2:3, :])
end

@testset "Hierarchical misfit sum" begin
    objective_values = Dict(
        :PhaseA => [1.0 -2.0; 3.0 4.0],
        :PhaseB => [10.0 20.0],
        :Channel => [100.0 200.0],
        :Station => [1000.0 2000.0; NaN 3000.0],
    )
    channel_ids =
        Dict(:PhaseA => ["NET.A.Z", "NET.B.Z"], :PhaseB => ["NET.A.Z"], :Channel => ["NET.A.Z"])
    station_indices = Dict(:PhaseA => Int32[1, 2], :PhaseB => Int32[1], :Channel => Int32[1])
    levels = Dict(:PhaseA => :phase, :PhaseB => :phase, :Channel => :channel, :Station => :station)
    result = Aggregate.hierarchical_sum(
        objective_values,
        channel_ids,
        station_indices,
        levels,
        2;
        absolute_modules = Set([:PhaseA]),
    )

    @test result.channel_id == ["NET.A.Z", "NET.B.Z"]
    @test result.channel_phase_sum == [11.0 22.0; 3.0 4.0]
    @test result.channel_direct_sum == [100.0 200.0; 0.0 0.0]
    @test result.channel_total == [111.0 222.0; 3.0 4.0]
    @test result.station_channel_sum == result.channel_total
    @test result.station_direct_sum == [1000.0 2000.0; 0.0 3000.0]
    @test result.station_total == [1111.0 2222.0; 3.0 3004.0]
    @test result.total == [1114.0, 5226.0]

    # Partial non-finite trial still sums finite values; all-non-finite trial becomes Inf.
    degenerate = Aggregate.hierarchical_sum(
        Dict(:PhaseA => [1.0 NaN; Inf Inf], :Station => [10.0 NaN; NaN Inf]),
        Dict(:PhaseA => ["NET.A.Z", "NET.B.Z"]),
        Dict(:PhaseA => Int32[1, 2]),
        Dict(:PhaseA => :phase, :Station => :station),
        2,
    )
    @test degenerate.total == [11.0, Inf]

    # Deterministic ordering across different Dict insertion orders.
    rev_objectives = Dict{Symbol, Matrix{Float64}}()
    for name in (:Station, :Channel, :PhaseB, :PhaseA)
        rev_objectives[name] = objective_values[name]
    end
    rev_result = Aggregate.hierarchical_sum(
        rev_objectives,
        channel_ids,
        station_indices,
        levels,
        2;
        absolute_modules = Set([:PhaseA]),
    )
    @test rev_result.total == result.total
    @test rev_result.channel_total == result.channel_total
    @test rev_result.station_total == result.station_total
end
