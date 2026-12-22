using Test
using LinearAlgebra
using MT
using Random

println("Running MT tests...")

# ─── Test 1: Pure double-couple (strike=0, dip=90, rake=0) ───
@testset "Pure double-couple" begin
    mt = sdr_to_mt(0.0, 90.0, 0.0)
    expected = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    @test maximum(abs.(mt .- expected)) < 1e-12
    @test length(mt) == 6
end

# ─── Test 2: Batch vs single on 100 random SDRs ───
@testset "Batch matches single (100 random SDRs)" begin
    rng = MersenneTwister(42)
    N = 100
    strikes = [rand(rng) * 360.0 for _ in 1:N]
    dips = [rand(rng) * 90.0 for _ in 1:N]
    rakes = .-90.0 .+ rand(rng, N) .* 180.0

    batch = sdr_to_mt_batch(strikes, dips, rakes)
    @test size(batch) == (6, N)

    for i in 1:N
        single = sdr_to_mt(strikes[i], dips[i], rakes[i])
        @test maximum(abs.(batch[:, i] .- single)) < 1e-15
    end
end

# ─── Test 3: Boundary values ───
@testset "Boundary values" begin
    # strike=0 vs strike=360 should give same result
    mt0 = sdr_to_mt(0.0, 45.0, 30.0)
    mt360 = sdr_to_mt(360.0, 45.0, 30.0)
    @test maximum(abs.(mt0 .- mt360)) < 1e-12

    # dip=0
    mt = sdr_to_mt(45.0, 0.0, 30.0)
    @test length(mt) == 6

    # dip=90
    mt = sdr_to_mt(45.0, 90.0, 30.0)
    @test length(mt) == 6

    # rake=-90
    mt = sdr_to_mt(45.0, 45.0, -90.0)
    @test length(mt) == 6

    # rake=90
    mt = sdr_to_mt(45.0, 45.0, 90.0)
    @test length(mt) == 6

    # All combinations at extremes
    for s in (0.0, 90.0, 180.0, 270.0, 360.0)
        for d in (0.0, 45.0, 90.0)
            for r in (-90.0, 0.0, 90.0)
                mt = sdr_to_mt(s, d, r)
                @test length(mt) == 6
                @test all(isfinite, mt)
            end
        end
    end
end

@testset "Non-DC ISO and CLVD parameterization" begin
    frob_sq(m) = m[1]^2 + m[2]^2 + m[3]^2 + 2.0 * (m[4]^2 + m[5]^2 + m[6]^2)
    mt_mat(m) = [m[1] m[4] m[5]; m[4] m[2] m[6]; m[5] m[6] m[3]]

    # Exact match to 3-arg pure DC at (0, 0).
    for (s, d, r) in ((30.0, 60.0, 90.0), (125.0, 40.0, -35.0), (0.0, 90.0, 0.0))
        @test sdr_to_mt(s, d, r, 0.0, 0.0) == sdr_to_mt(s, d, r)
    end

    # Constant Frobenius norm squared == 2 and trace == sqrt(6) * iso.
    rng = MersenneTwister(123)
    for _ in 1:50
        s = rand(rng) * 360.0
        d = rand(rng) * 90.0
        r = -90.0 + rand(rng) * 180.0
        iso = -1.0 + 2.0 * rand(rng)
        clvd = -0.5 + rand(rng)
        m = sdr_to_mt(s, d, r, iso, clvd)
        @test frob_sq(m) ≈ 2.0 atol = 1e-12
        @test (m[1] + m[2] + m[3]) ≈ sqrt(6.0) * iso atol = 1e-12
    end

    # Pure explosion and implosion (iso = ±1).
    exp_mt = sdr_to_mt(30.0, 60.0, 90.0, 1.0, 0.3)
    @test exp_mt ≈ [sqrt(2.0 / 3.0), sqrt(2.0 / 3.0), sqrt(2.0 / 3.0), 0.0, 0.0, 0.0] atol = 1e-12
    imp_mt = sdr_to_mt(30.0, 60.0, 90.0, -1.0, -0.3)
    @test imp_mt ≈ [-sqrt(2.0 / 3.0), -sqrt(2.0 / 3.0), -sqrt(2.0 / 3.0), 0.0, 0.0, 0.0] atol =
        1e-12

    # Pure CLVD eigenvalues via unit basis check (b = null axis).
    s, d, r = 30.0, 60.0, 90.0
    m_dc = sdr_to_mt(s, d, r, 0.0, 0.0)
    m_pos = sdr_to_mt(s, d, r, 0.0, 0.5)
    m_neg = sdr_to_mt(s, d, r, 0.0, -0.5)
    # Extract pure CLVD basis from m_pos - sqrt(1-0.25)*m_dc = 0.5 * clvd
    c_pos = (m_pos .- sqrt(0.75) .* m_dc) ./ 0.5
    c_neg = (m_neg .- sqrt(0.75) .* m_dc) ./ (-0.5)
    @test c_pos ≈ c_neg atol = 1e-12
    @test sort(eigvals(Symmetric(mt_mat(c_pos)))) ≈ sort([1.0, 1.0, -2.0] ./ sqrt(3.0)) atol = 1e-12
    @test sort(eigvals(Symmetric(mt_mat(-c_pos)))) ≈ sort([2.0, -1.0, -1.0] ./ sqrt(3.0)) atol =
        1e-12

    # Mutual orthogonality of DC, CLVD, ISO bases (Frobenius inner product).
    frob_dot(a, b) =
        a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + 2.0 * (a[4] * b[4] + a[5] * b[5] + a[6] * b[6])
    @test frob_dot(m_dc, c_pos) ≈ 0.0 atol = 1e-12
    @test frob_dot(m_dc, exp_mt) ≈ 0.0 atol = 1e-12
    @test frob_dot(c_pos, exp_mt) ≈ 0.0 atol = 1e-12

    # 5-arg batch matches single.
    ss = [30.0, 125.0]
    ds = [60.0, 40.0]
    rs = [90.0, -35.0]
    is = [0.2, -0.4]
    cs = [-0.2, 0.35]
    batch = sdr_to_mt_batch(ss, ds, rs, is, cs)
    @test size(batch) == (6, 2)
    @test batch[:, 1] ≈ sdr_to_mt(ss[1], ds[1], rs[1], is[1], cs[1]) atol = 1e-15
    @test batch[:, 2] ≈ sdr_to_mt(ss[2], ds[2], rs[2], is[2], cs[2]) atol = 1e-15

    # Out-of-range and non-finite validation.
    @test_throws ArgumentError sdr_to_mt(30.0, 60.0, 90.0, 1.01, 0.0)
    @test_throws ArgumentError sdr_to_mt(30.0, 60.0, 90.0, -1.01, 0.0)
    @test_throws ArgumentError sdr_to_mt(30.0, 60.0, 90.0, NaN, 0.0)
    @test_throws ArgumentError sdr_to_mt(30.0, 60.0, 90.0, 0.0, 0.51)
    @test_throws ArgumentError sdr_to_mt(30.0, 60.0, 90.0, 0.0, -0.51)
    @test_throws ArgumentError sdr_to_mt(30.0, 60.0, 90.0, 0.0, Inf)
end

@testset "Scalar moment, Mw conversion, and magnitude estimation" begin
    @test MAGNITUDE_METHODS == ("rms_median", "rms_mean", "lsq_median", "lsq_global")

    # Silver & Jordan (1982): unit DC/ISO/CLVD tensors have scalar moment 1.0.
    @test scalar_moment(sdr_to_mt(0.0, 90.0, 0.0)) ≈ 1.0 atol = 1e-12
    @test scalar_moment(sdr_to_mt(30.0, 60.0, 90.0, 0.2, -0.3)) ≈ 1.0 atol = 1e-12
    @test scalar_moment(sdr_to_mt(30.0, 60.0, 90.0) .* 1.0e15) ≈ 1.0e15 rtol = 1e-12
    @test_throws ArgumentError scalar_moment([1.0, 2.0, 3.0])

    # Hanks & Kanamori (1979): Mw = 6.0 <-> 10^18.1 N·m.
    @test mw_to_moment(6.0) ≈ 10.0^18.1 rtol = 1e-12
    @test moment_to_mw(10.0^18.1) ≈ 6.0 atol = 1e-12
    for mw in (-1.0, 0.0, 3.2, 4.5, 6.8, 9.0)
        @test moment_to_mw(mw_to_moment(mw)) ≈ mw atol = 1e-12
    end
    @test_throws ArgumentError moment_to_mw(0.0)
    @test_throws ArgumentError moment_to_mw(-1.0)
    @test_throws ArgumentError moment_to_mw(NaN)
    @test_throws ArgumentError mw_to_moment(Inf)

    # Method normalization.
    @test normalize_magnitude_method("  RMS_Median ") == "rms_median"
    @test normalize_magnitude_method(:LSQ_Global) == "lsq_global"
    @test_throws ArgumentError normalize_magnitude_method("bogus")

    # Exact recovery across all 4 methods with gf_moment scaling.
    ref = 1.0e13
    scale = 10.0^2.5
    syn_e = [1.0, 4.0, 9.0, 16.0]
    obs_e = syn_e .* scale^2
    dot_os = syn_e .* scale
    expected_m0 = ref * scale
    expected_mw = moment_to_mw(expected_m0)
    for m in MAGNITUDE_METHODS
        res = estimate_magnitude(obs_e, syn_e, dot_os; method = m, gf_moment = ref)
        @test res.method == m
        @test res.n_used == 4
        @test res.scalar_moment ≈ expected_m0 rtol = 1e-12
        @test res.magnitude ≈ expected_mw atol = 1e-12
        @test res.magnitude_std ≈ 0.0 atol = 1e-12
    end

    # Outlier resistance: rms_median ignores a huge near-nodal amplitude ratio while rms_mean shifts.
    syn_out = [1.0, 1.0, 1.0, 1.0, 1.0]
    obs_out = [4.0, 4.0, 4.0, 4.0, 4.0 * 100.0^2]
    dot_out = [2.0, 2.0, 2.0, 2.0, 2.0 * 100.0]
    r_med = estimate_magnitude(obs_out, syn_out, dot_out; method = "rms_median")
    r_mean = estimate_magnitude(obs_out, syn_out, dot_out; method = "rms_mean")
    @test r_med.scalar_moment ≈ 2.0 rtol = 1e-12
    @test r_mean.scalar_moment > 4.0
    @test r_med.magnitude_std > 0.0

    # Negative-CC filtering in lsq_median vs cancellation in lsq_global.
    syn_neg = [1.0, 2.0, 4.0]
    obs_neg = [4.0, 8.0, 16.0]
    dot_neg = [2.0, -4.0, 12.0]
    r_lmed = estimate_magnitude(obs_neg, syn_neg, dot_neg; method = "lsq_median")
    @test r_lmed.n_used == 2
    @test r_lmed.scalar_moment ≈ sqrt(2.0 * 3.0) rtol = 1e-12
    r_lglob = estimate_magnitude(obs_neg, syn_neg, dot_neg; method = "lsq_global")
    @test r_lglob.n_used == 3
    @test r_lglob.scalar_moment ≈ (2.0 - 4.0 + 12.0) / (1.0 + 2.0 + 4.0) rtol = 1e-12

    # All-invalid / non-positive entries return NaN cleanly.
    r_empty = estimate_magnitude([0.0, NaN], [1.0, 1.0], [0.0, 0.0]; method = "rms_median")
    @test isnan(r_empty.scalar_moment) && isnan(r_empty.magnitude) && isnan(r_empty.magnitude_std)
    @test r_empty.n_used == 0
    r_neg_glob = estimate_magnitude([1.0], [1.0], [-1.0]; method = "lsq_global")
    @test isnan(r_neg_glob.scalar_moment) && isnan(r_neg_glob.magnitude) && r_neg_glob.n_used == 1
    r_neg_med = estimate_magnitude([1.0], [1.0], [-1.0]; method = "lsq_median")
    @test isnan(r_neg_med.scalar_moment) && isnan(r_neg_med.magnitude) && r_neg_med.n_used == 0

    # Argument validation.
    @test_throws ArgumentError estimate_magnitude([1.0], [1.0, 2.0], [1.0])
    @test_throws ArgumentError estimate_magnitude([1.0], [1.0], [1.0]; gf_moment = 0.0)
    @test_throws ArgumentError estimate_magnitude([1.0], [1.0], [1.0]; method = "invalid")
end

println("All tests passed!")
