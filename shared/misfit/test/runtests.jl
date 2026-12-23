using Misfit
using Test

@testset "Target-function operators" begin
    observed = [0.0, 1.0, 0.0, 0.0]
    synthetic = [0.0, 0.0, 1.0, 0.0]
    @test Misfit.maxCC(observed, synthetic; maxlag = 2) ≈ 1.0
    @test Misfit.lagCC(observed, synthetic; maxlag = 2) == -1
    @test Misfit.maxCC(observed, -observed; maxlag = 0) ≈ -1.0
    @test Misfit.maxCC(zeros(4), synthetic; maxlag = 2) == 0.0
    @test Misfit.lagCC(zeros(4), synthetic; maxlag = 2) == 0
    @test_throws ArgumentError Misfit.maxCC(observed, synthetic[1:3])
    @test_throws ArgumentError Misfit.lagCC(observed, synthetic; maxlag = -1)

    x = [-4.0, 0.0, 3.0]
    @test Misfit.energy(x) == 25.0
    @test Misfit.rms(x) ≈ sqrt(25 / 3)
    @test Misfit.ampScale(x) == 3.5
    @test Misfit.signScale(x) == -1.0
    @test Misfit.signScale([3.0, 0.0, -4.0]) == 1.0
    @test Misfit.signScale(fill(-2.0, 3)) == -1.0
    @test_throws ArgumentError Misfit.ampScale(Float64[])
    @test_throws ArgumentError Misfit.signScale(Float64[])
    @test_throws ArgumentError Misfit.rms(Float64[])
end

@testset "Target-function expression nodes" begin
    observed = Misfit.input(:observed)
    synthetic = Misfit.input(:synthetic)

    max_cc = Misfit.maxCC(observed, synthetic; maxlag = 3)
    @test max_cc isa Misfit.CallNode
    @test max_cc.op isa Misfit.MaxCCOp
    @test max_cc.args === (observed, synthetic)
    @test max_cc.kwargs == (maxlag = 3,)

    lag = Misfit.lagCC(observed, synthetic; maxlag = 3)
    @test lag.op isa Misfit.LagCCOp
    @test_throws ArgumentError Misfit.maxCC(observed, synthetic; maxlag = -1)

    @test Misfit.energy(synthetic).op isa Misfit.EnergyOp
    @test Misfit.ampScale(synthetic).op isa Misfit.AmpScaleOp
    @test Misfit.signScale(synthetic).op isa Misfit.SignScaleOp
    @test Misfit.rms(synthetic).op isa Misfit.RMSOp

    cc_misfit = 1 - max_cc
    @test cc_misfit.op isa Misfit.SubtractOp
    @test cc_misfit.args[1] isa Misfit.LiteralNode
    @test cc_misfit.args[1].value == 1
    @test cc_misfit.args[2] === max_cc
    @test (max_cc + 1).op isa Misfit.AddOp
    @test (2 * lag).op isa Misfit.MultiplyOp
    @test (lag / 2).op isa Misfit.DivideOp
    @test (max_cc^2).op isa Misfit.PowerOp
    @test (-lag).op isa Misfit.NegateOp
    @test abs(lag).op isa Misfit.AbsOp
    @test log(Misfit.rms(synthetic)).op isa Misfit.LogOp
    @test sign(lag).op isa Misfit.SignOp

    ratio = Misfit.input(:observed_ratio)
    psr = abs2(log10(Misfit.rms(observed) / Misfit.rms(synthetic)) - ratio)
    @test psr.op isa Misfit.Abs2Op
    @test psr.args[1].op isa Misfit.SubtractOp

    values =
        Dict(:observed => [0.0, 1.0, 0.0], :synthetic => [0.0, 1.0, 0.0], :observed_ratio => 0.0)
    @test Misfit.evaluate(max_cc, values) ≈ 1.0
    @test Misfit.evaluate(cc_misfit, values) ≈ 0.0
    @test Misfit.evaluate(psr, values) ≈ 0.0
    @test_throws KeyError Misfit.evaluate(Misfit.input(:missing), values)

    expressions = AbstractExpr[
        max_cc,
        lag,
        Misfit.energy(synthetic),
        Misfit.ampScale(synthetic),
        Misfit.signScale(synthetic),
        Misfit.rms(synthetic),
        max_cc + 1,
        max_cc - 1,
        max_cc * 2,
        max_cc / 2,
        max_cc ^ 2,
        -max_cc,
        abs(max_cc),
        abs2(max_cc),
        log(Misfit.rms(synthetic)),
        log10(Misfit.rms(synthetic)),
        sign(lag),
    ]
    for expr in expressions
        encoded = Misfit.encode_expression(expr)
        decoded = Misfit.decode_expression(encoded)
        @test Misfit.evaluate(decoded, values) ≈ Misfit.evaluate(expr, values)
    end
    @test_throws ArgumentError Misfit.decode_expression(Dict("kind" => "unknown"))
end

@testset "Pipeline expression evaluation" begin
    p_observed = Misfit.observed(Misfit.P; band = (0.5, 2.0), window = (-2, 8))
    p_synthetic = Misfit.synthetic(Misfit.P; band = (0.5, 2.0), window = (-2, 8))
    observed_signed = Misfit.ampScale(p_observed) * Misfit.signScale(p_observed)
    synthetic_signed = Misfit.ampScale(p_synthetic) * Misfit.signScale(p_synthetic)
    expr = abs(
        observed_signed / Misfit.energy(observed_signed)^0.5 -
        synthetic_signed / Misfit.energy(synthetic_signed)^0.5,
    )

    observed_amp = repeat([2.0, 1.0], 1, 3)
    observed_sign = repeat([1.0, -1.0], 1, 3)
    synthetic_amp = [2.0 1.0 2.0; 1.0 2.0 1.0]
    synthetic_sign = [1.0 1.0 -1.0; -1.0 -1.0 1.0]
    resolver = function (call)
        node = only(call.args)
        if call.op isa Misfit.AmpScaleOp
            return node.role == :observed ? observed_amp : synthetic_amp
        end
        return node.role == :observed ? observed_sign : synthetic_sign
    end

    result = Misfit.evaluate_pipeline(expr, resolver)
    @test size(result) == (2, 3)
    @test result[:, 1] ≈ zeros(2)
    @test all(isfinite, result)

    # CSE: round-tripped expression must resolve each duplicated primitive once.
    decoded_expr = Misfit.decode_expression(Misfit.encode_expression(expr))
    counts = Dict{Tuple{DataType, Symbol}, Int}()
    counting_resolver = function (call)
        node = only(call.args)
        key = (typeof(call.op), node.role)
        counts[key] = get(counts, key, 0) + 1
        return resolver(call)
    end
    decoded_result = Misfit.evaluate_pipeline(decoded_expr, counting_resolver)
    @test decoded_result ≈ result
    @test length(counts) == 4
    @test all(==(1), values(counts))
end

@testset "Waveform source nodes" begin
    observed = Misfit.observed(
        Misfit.P;
        band = (0.5, 2.0),
        window = (-2, 8),
        channel = "Z",
        filter_order = 4,
    )
    synthetic = Misfit.synthetic(
        Misfit.P;
        band = (0.5, 2.0),
        window = (-2, 8),
        channel = "Z",
        filter_order = 4,
    )
    @test observed isa Misfit.WaveformNode
    @test observed.role == :observed
    @test observed.phase == :P
    @test observed.band == (0.5, 2.0)
    @test observed.window == (-2.0, 8.0)
    @test observed.channel == "Z"
    @test observed.filter_order == 4

    decoded = Misfit.decode_expression(Misfit.encode_expression(observed))
    @test decoded == observed
    values = Dict(Misfit._waveform_key(decoded) => [1.0, 2.0])
    @test Misfit.evaluate(decoded, values) == [1.0, 2.0]

    expr = 1 - Misfit.maxCC(observed, synthetic; maxlag = 3.0)
    decoded_expr = Misfit.decode_expression(Misfit.encode_expression(expr))
    inputs = Dict(
        Misfit._waveform_key(observed) => [0.0, 1.0, 0.0],
        Misfit._waveform_key(synthetic) => [0.0, 1.0, 0.0],
    )
    @test Misfit.evaluate(decoded_expr, inputs) ≈ 0.0

    @test_throws ArgumentError Misfit.observed(Misfit.P; band = (2.0, 0.5), window = (-2, 8))
    @test_throws ArgumentError Misfit.observed(Misfit.P; band = (0.5,), window = (-2, 8))
    @test_throws ArgumentError Misfit.observed(Misfit.P; band = (0.5, 2.0), window = (2, -8))
    @test_throws ArgumentError Misfit.observed(
        Misfit.P;
        band = (0.5, 2.0),
        window = (-2, 8),
        filter_order = 0,
    )

    # Single-element band list normalizes to NTuple{2, Float64}.
    single_list = Misfit.observed(Misfit.P; band = [(0.5, 2.0)], window = (-2, 8))
    @test single_list.band == (0.5, 2.0)
    @test Misfit.waveform_bands(single_list) == [(0.5, 2.0)]

    # Multi-band candidate list round-trips through encode/decode as a (K, 2) matrix.
    multi = Misfit.observed(Misfit.P; band = [(0.1, 0.5), (0.5, 2.0)], window = (-1, 3))
    @test Misfit.waveform_bands(multi) == [(0.1, 0.5), (0.5, 2.0)]
    enc = Misfit.encode_expression(multi)
    @test enc["band"] isa Matrix{Float64}
    @test size(enc["band"]) == (2, 2)
    dec = Misfit.decode_expression(enc)
    @test dec == multi
    @test Misfit.waveform_bands(dec) == [(0.1, 0.5), (0.5, 2.0)]

    @test_throws ArgumentError Misfit.observed(Misfit.P; band = Tuple[], window = (-2, 8))
    @test_throws ArgumentError Misfit.observed(
        Misfit.P;
        band = [(0.5, 2.0), (0.5, 2.0)],
        window = (-2, 8),
    )
    @test_throws ArgumentError Misfit.observed(
        Misfit.P;
        band = [(0.1, 0.5), (2.0, 0.5)],
        window = (-2, 8),
    )
end

@testset "Xcorr outputs" begin
    @test :cc_max in Misfit.Xcorr.outputs()
    @test :best_lag in Misfit.Xcorr.outputs()
    @test Misfit.Xcorr.CC_MAX == :cc_max
    @test Misfit.Xcorr.BEST_LAG == :best_lag
    @test Misfit.Xcorr.is_freq_dependent() == true
end

@testset "Xcorr params" begin
    @test !isdefined(Misfit.Xcorr, :select_threshold)
    @test !isdefined(Misfit.Xcorr, :deselect_threshold)
    @test !isdefined(Misfit.Xcorr, :maxlag_factor)
    @test isdefined(Misfit.Xcorr, :max_lag_periods)
end

@testset "Xcorr process padded GF without duration duplication" begin
    dt = 0.05
    nt = 400
    t_begin = "2024-01-01T00:00:00"
    t_pick = "2024-01-01T00:00:10"
    st = Misfit.Xcorr._IO.StationInfo("NET.ST1", "NET", "ST1", "Z", 0.0, 0.0, 0.0, dt, t_begin)
    pk = Misfit.Xcorr._IO.PhasePick("NET.ST1", t_pick, t_pick, Int8(0))
    obs = Dict("NET.ST1.Z" => randn(nt))
    gf = Dict(1 => Dict("NET.ST1.Z" => randn(nt, 6)))
    mod_name = :_TestXcorrPadded
    mod = Module(mod_name)
    Base.include(mod, joinpath(@__DIR__, "..", "src", "Xcorr.jl"))
    @eval mod trim() = [-2.0, 8.0]
    @eval mod max_lag_periods() = 3.0
    @eval mod filter_order() = 4
    @eval mod band_low() = Int32[1]
    @eval mod band_high() = Int32[2]

    res = mod.process(
        [("NET.ST1.Z.P", 1)],
        "P",
        [st],
        [pk],
        Dict("NET.ST1" => 1),
        obs,
        gf,
        [1],
        2.0,
        1,
        Dict("P" => :P_time);
        max_sigma = 0.3,
    )
    pad = round(Int, 3.0 * 0.3 / dt)
    @test res["stf_pad"] == Int32(pad)
    @test !haskey(res, "synamp_lag")
    @test !haskey(res, "dot_obs_gf_lag")
    obs_mat = res["obs"][1]["obs"]
    @test size(obs_mat) == (1, 101)
    @test res["obs"][1]["obs_norm2"] ≈ [sum(abs2, obs_mat)]
    @test size(res["gf"][1][1]) == (1, 6, 101 + 2 * pad)
end

@testset "Polarity outputs" begin
    @test :syn_sign in Misfit.Polarity.outputs()
    @test :dot_value in Misfit.Polarity.outputs()
    @test Misfit.Polarity.SYN_SIGN == :syn_sign
    @test Misfit.Polarity.DOT_VALUE == :dot_value
    @test Misfit.Polarity.is_freq_dependent() == false
end

@testset "Polarity params" begin
    @test !isdefined(Misfit.Polarity, :trim)
    @test isdefined(Misfit.Polarity, :source_duration)
end

@testset "PSR outputs" begin
    @test :psr_value in Misfit.Psr.outputs()
    @test Misfit.Psr.PSR_VALUE == :psr_value
    @test Misfit.Psr.is_freq_dependent() == true
end

@testset "PSR params" begin
    @test isdefined(Misfit.Psr, :pre_P)
    @test isdefined(Misfit.Psr, :post_P)
    @test isdefined(Misfit.Psr, :pre_S)
    @test isdefined(Misfit.Psr, :post_S)
end
