using Config
using IO
using Misfit
using Test

@testset "duration, location, and mt_grid interface" begin
    @test isdefined(Config, :durations)
    @test_throws Config.ConfigError Config.durations()

    @test Config.MAGNITUDE_METHODS == ("rms_median", "rms_mean", "lsq_median", "lsq_global")
    @test Config.sample_rate() === nothing
    @test Config.resolve_sample_rate() === nothing
    @test Config.resolve_sample_rate(20) == 20.0
    @test Config.resolve_sample_rate(20.0) == 20.0
    @test Config.resolve_sample_rate(100 // 3) ≈ 100 / 3
    @test_throws ArgumentError Config.resolve_sample_rate(0.0)
    @test_throws ArgumentError Config.resolve_sample_rate(-5.0)
    @test_throws ArgumentError Config.resolve_sample_rate(NaN)
    @test_throws ArgumentError Config.resolve_sample_rate(Inf)
    @test_throws ArgumentError Config.resolve_sample_rate(true)
    @test_throws ArgumentError Config.resolve_sample_rate("20")
    @test Config.gf_moment() == 1.0
    @test Config.resolve_gf_moment() == 1.0
    @test Config.resolve_gf_moment(1.0e13) == 1.0e13
    @test_throws ArgumentError Config.resolve_gf_moment(0.0)
    @test_throws ArgumentError Config.resolve_gf_moment(-1.0)
    @test_throws ArgumentError Config.resolve_gf_moment(NaN)
    @test_throws ArgumentError Config.resolve_gf_moment("1e13")

    @test Config.magnitude_method() == "rms_median"
    @test Config.resolve_magnitude_method() == "rms_median"
    @test Config.resolve_magnitude_method("  LSQ_GLOBAL ") == "lsq_global"
    @test Config.resolve_magnitude_method(:lsq_median) == "lsq_median"
    @test_throws ArgumentError Config.resolve_magnitude_method("unknown")
    @test_throws ArgumentError Config.resolve_magnitude_method(123)

    default_mt = Config.resolve_mt_grid()
    @test default_mt.strike == collect(0.0:5.0:355.0)
    @test default_mt.dip == collect(0.0:5.0:90.0)
    @test default_mt.rake == collect(-90.0:5.0:90.0)
    @test default_mt.iso == [0.0]
    @test default_mt.clvd == [0.0]

    partial_mt = Config.resolve_mt_grid((iso = [-0.2, 0.0, 0.2], clvd = [-0.1, 0.0, 0.1]))
    @test partial_mt.strike == collect(0.0:5.0:355.0)
    @test partial_mt.dip == collect(0.0:5.0:90.0)
    @test partial_mt.rake == collect(-90.0:5.0:90.0)
    @test partial_mt.iso == [-0.2, 0.0, 0.2]
    @test partial_mt.clvd == [-0.1, 0.0, 0.1]

    custom_mt = Config.resolve_mt_grid((
        strike = 0:15:345,
        dip = 30:15:60,
        rake = [-45.0, 0.0, 170.0],
        iso = [-0.2, 0.2],
        clvd = [-0.1, 0.1],
    ))
    @test custom_mt.strike == collect(0.0:15.0:345.0)
    @test custom_mt.dip == collect(30.0:15.0:60.0)
    @test custom_mt.rake == [-45.0, 0.0, 170.0]
    @test custom_mt.iso == [-0.2, 0.2]
    @test custom_mt.clvd == [-0.1, 0.1]

    @test_throws ArgumentError Config.resolve_mt_grid([0.0])
    @test_throws ArgumentError Config.resolve_mt_grid((unknown = [0.0],))
    @test_throws ArgumentError Config.resolve_mt_grid((strike = Float64[],))
    @test_throws ArgumentError Config.resolve_mt_grid((strike = [0.0, 0.0],))
    @test_throws ArgumentError Config.resolve_mt_grid((strike = [360.0],))
    @test_throws ArgumentError Config.resolve_mt_grid((dip = [95.0],))
    @test_throws ArgumentError Config.resolve_mt_grid((rake = [185.0],))
    @test_throws ArgumentError Config.resolve_mt_grid((iso = [1.1],))
    @test_throws ArgumentError Config.resolve_mt_grid((clvd = [0.6],))

    Config.load_event() = IO.EventInfo(120.5, 31.2, 10.0, 4.0, "2024-01-01T00:00:00")
    Config.depths() = [5.0, 10.0, 15.0]
    @test Config.locations() == [(31.2, 120.5, 5.0), (31.2, 120.5, 10.0), (31.2, 120.5, 15.0)]

    Config.locations() = [(31.2, 120.5, 10.0), (31.3, 120.6, 12.0)]
    @test Config.locations() == [(31.2, 120.5, 10.0), (31.3, 120.6, 12.0)]
    Config.mt_grid() = (iso = [-0.2, 0.0, 0.2], clvd = [-0.1, 0.0, 0.1])
    @test Config.resolve_mt_grid().iso == [-0.2, 0.0, 0.2]
    @test Config.resolve_mt_grid().clvd == [-0.1, 0.0, 0.1]
    Config.sample_rate() = 20.0
    @test Config.resolve_sample_rate() == 20.0
    Config.sample_rate() = nothing
    @test Config.resolve_sample_rate() === nothing
end

@testset "objective expression registration" begin
    p_observed = Misfit.observed(Misfit.P; band = (0.5, 2.0), window = (-2, 8))
    p_synthetic = Misfit.synthetic(Misfit.P; band = (0.5, 2.0), window = (-2, 8))
    s_observed = Misfit.observed(Misfit.S; band = (0.5, 2.0), window = (-2, 8))
    s_synthetic = Misfit.synthetic(Misfit.S; band = (0.5, 2.0), window = (-2, 8))
    expr = 1 - Misfit.maxCC(p_observed, p_synthetic; maxlag = 3)

    Config.@objective T_Objective = expr
    Config.@objective T_XcorrS = 1 - Misfit.maxCC(s_observed, s_synthetic; maxlag = 3)
    Config.@objective T_LagP = Misfit.lagCC(p_observed, p_synthetic; maxlag = 3)
    Config.@objective T_Psr = abs2(
        log(Misfit.rms(s_observed) / Misfit.rms(p_observed)) -
        log(Misfit.rms(s_synthetic) / Misfit.rms(p_synthetic)),
    )
    observed_polarity = Misfit.ampScale(p_observed) * Misfit.signScale(p_observed)
    synthetic_polarity = Misfit.ampScale(p_synthetic) * Misfit.signScale(p_synthetic)
    Config.@objective T_Polarity = abs(
        observed_polarity / Misfit.energy(observed_polarity)^0.5 -
        synthetic_polarity / Misfit.energy(synthetic_polarity)^0.5,
    )
    @test Config.objective(:T_Objective) === expr
    @test Config.objectives()[:T_Objective] === expr
    @test_throws ErrorException Config.objective!(:T_Objective, expr)
    @test_throws MethodError Config.objective!(:T_Invalid, 1.0)
end

@testset "objective compilation" begin
    Config.freq_bands() = [(0.5, 2.0)]
    Config.compile_objectives!()
    @test Config.phase_type(:T_Objective) == "P"
    @test Config.output_field(:T_Objective) == Misfit.Xcorr.CC_MAX
    @test Config.operator_module(:T_Objective) === Misfit.Xcorr
    instance = Config._instance_module(:T_Objective)
    @test instance.trim() == [-2.0, 8.0]
    @test instance.max_lag_periods() == 3.0
    @test instance.filter_order() == 4
    @test instance.band_low() == Int32[1]
    @test instance.band_high() == Int32[2]
    @test "T_Objective" in Config.misfit_modules()
    @test Config.output_field(:T_LagP) == Misfit.Xcorr.BEST_LAG
    @test Config.is_composed(:T_Psr)
    @test Config.bases_of(:T_Psr) == [:T_Objective, :T_XcorrS]
    @test Config.operator_module(:T_Psr) === Misfit.Expression
    @test :rms in Config.primitive_requirements(:T_Psr)
    @test Config.is_composed(:T_Polarity)
    @test Config.bases_of(:T_Polarity) == [:T_Objective]
    @test Config.output_field(:T_Polarity) == Misfit.Expression.VALUE
    @test all(
        primitive in Config.primitive_requirements(:T_Polarity) for
        primitive in (:amp_scale, :sign_scale, :energy)
    )
    @test isnothing(Config.compile_objectives!())

    p_observed = Misfit.observed(Misfit.P; band = (0.5, 2.0), window = (-2, 8))
    p_synthetic = Misfit.synthetic(Misfit.P; band = (0.5, 2.0), window = (-2, 8))
    combined =
        abs(1 - Misfit.maxCC(p_observed, p_synthetic; maxlag = 3)) +
        0.1 * abs(Misfit.lagCC(p_observed, p_synthetic; maxlag = 3))
    Config.objective!(:T_Combined, combined)
    Config.compile_objectives!()
    @test Config.operator_module(:T_Combined) === Misfit.Expression
    @test Config.bases_of(:T_Combined) == [:T_Objective]
    @test all(
        primitive in Config.primitive_requirements(:T_Combined) for primitive in (:max_cc, :lag_cc)
    )

    unsupported = Misfit.energy(Misfit.input(:waveform))
    @test_throws ArgumentError Config._compile_objective!(:T_Unsupported, unsupported)
end

@testset "use_misfit! base registration" begin
    Config.use_misfit!(
        :T2_XcorrP,
        operator = Misfit.Xcorr,
        phase = "P",
        output = Misfit.Xcorr.CC_MAX,
    )
    @test Config.phase_type(:T2_XcorrP) == "P"
    @test Config.output_field(:T2_XcorrP) == :cc_max
    @test Config.operator_module(:T2_XcorrP) === Misfit.Xcorr
    @test !Config.is_composed(:T2_XcorrP)
    @test Config.channel_of(:T2_XcorrP) === nothing
    @test "T2_XcorrP" in Config.misfit_modules()
    # instance module allows per-instance override
    Config.T2_XcorrP.trim() = [-2.0, 5.0]
    @test Config.T2_XcorrP.trim() == [-2.0, 5.0]
end

@testset "use_misfit! validation" begin
    @test_throws Exception Config.use_misfit!(
        :T2_Bad,
        operator = Misfit.Xcorr,
        phase = "P",
        output = :nonexistent,
    )
end

@testset "use_misfit! composed registration" begin
    Config.use_misfit!(
        :T2_Rel,
        operator = Misfit.Xcorr,  # placeholder; T4 swaps in StdDev
        bases = [:T2_XcorrP],
        output = Misfit.Xcorr.CC_MAX,
    )
    @test Config.is_composed(:T2_Rel)
    @test Config.bases_of(:T2_Rel) == [:T2_XcorrP]
    @test !isdefined(Config, :T2_Rel)  # Level 2 creates no instance module
end

@testset "channel filter" begin
    Config.use_misfit!(
        :T2_XcorrSH,
        operator = Misfit.Xcorr,
        phase = "S",
        channel = "H",
        output = Misfit.Xcorr.BEST_LAG,
    )
    @test Config.channel_of(:T2_XcorrSH) == "H"
end

@testset "multi-band objective compilation and intermediate keys" begin
    Config.freq_bands() = [(0.1, 0.5), (0.5, 2.0)]
    # freq_vals = [0.1, 0.5, 2.0] -> (0.1, 0.5) => (1, 2), (0.5, 2.0) => (2, 3)

    p_lo_o = Misfit.observed(Misfit.P; band = (0.1, 0.5), window = (-0.5, 2.5), filter_order = 4)
    p_lo_s = Misfit.synthetic(Misfit.P; band = (0.1, 0.5), window = (-0.5, 2.5), filter_order = 4)
    p_hi_o = Misfit.observed(Misfit.P; band = (0.5, 2.0), window = (-1.5, 6.0), filter_order = 4)
    p_hi_s = Misfit.synthetic(Misfit.P; band = (0.5, 2.0), window = (-1.5, 6.0), filter_order = 4)
    s_lo_o = Misfit.observed(Misfit.S; band = (0.1, 0.5), window = (-0.5, 2.5), filter_order = 4)
    s_lo_s = Misfit.synthetic(Misfit.S; band = (0.1, 0.5), window = (-0.5, 2.5), filter_order = 4)
    p_cand_o = Misfit.observed(
        Misfit.P;
        band = [(0.1, 0.5), (0.5, 2.0)],
        window = (-1.0, 3.0),
        filter_order = 4,
    )
    p_cand_s = Misfit.synthetic(
        Misfit.P;
        band = [(0.1, 0.5), (0.5, 2.0)],
        window = (-1.0, 3.0),
        filter_order = 4,
    )

    Config.@objective MB_XcorrP_lo = 1 - Misfit.maxCC(p_lo_o, p_lo_s; maxlag = 1.5)
    Config.@objective MB_LagP_lo = Misfit.lagCC(p_lo_o, p_lo_s; maxlag = 1.5)
    Config.@objective MB_XcorrP_hi = 1 - Misfit.maxCC(p_hi_o, p_hi_s; maxlag = 3.0)
    Config.@objective MB_XcorrS_lo = 1 - Misfit.maxCC(s_lo_o, s_lo_s; maxlag = 1.5)
    Config.@objective MB_XcorrP_cand = 1 - Misfit.maxCC(p_cand_o, p_cand_s; maxlag = 2.0)
    Config.@objective MB_Psr_cross = abs2(
        log(Misfit.rms(s_lo_o) / Misfit.rms(p_hi_o)) - log(Misfit.rms(s_lo_s) / Misfit.rms(p_hi_s)),
    )
    Config.compile_objectives!()

    @test Config.MB_XcorrP_lo.band_low() == Int32[1]
    @test Config.MB_XcorrP_lo.band_high() == Int32[2]
    @test Config.MB_XcorrP_hi.band_low() == Int32[2]
    @test Config.MB_XcorrP_hi.band_high() == Int32[3]
    @test Config.MB_XcorrS_lo.band_low() == Int32[1]
    @test Config.MB_XcorrS_lo.band_high() == Int32[2]
    @test Config.MB_XcorrP_cand.band_low() == Int32[1, 2]
    @test Config.MB_XcorrP_cand.band_high() == Int32[2, 3]
    @test Set(Config.bases_of(:MB_Psr_cross)) == Set([:MB_XcorrP_hi, :MB_XcorrS_lo])

    # Single signature on S keeps legacy key "XcorrS"; multiple signatures on P get distinct keys.
    kmap = Config.intermediate_key_map([
        "MB_XcorrP_lo",
        "MB_LagP_lo",
        "MB_XcorrP_hi",
        "MB_XcorrS_lo",
        "MB_XcorrP_cand",
    ])
    @test kmap["MB_XcorrS_lo"] == "XcorrS"
    @test kmap["MB_XcorrP_lo"] == "MB_XcorrP_lo"
    @test kmap["MB_LagP_lo"] == "MB_XcorrP_lo"
    @test kmap["MB_XcorrP_hi"] == "MB_XcorrP_hi"
    @test kmap["MB_XcorrP_cand"] == "MB_XcorrP_cand"

    # Unlisted band is rejected.
    p_bad_o = Misfit.observed(Misfit.P; band = (1.0, 4.0), window = (-2.0, 8.0))
    p_bad_s = Misfit.synthetic(Misfit.P; band = (1.0, 4.0), window = (-2.0, 8.0))
    @test_throws ArgumentError Config._compile_objective!(
        :MB_BadBand,
        1 - Misfit.maxCC(p_bad_o, p_bad_s; maxlag = 2.0),
    )
end
