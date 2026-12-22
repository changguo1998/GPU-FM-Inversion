using Signal
using Test

@testset "demean/detrend/taper" begin
    wf = [1.0, 2.0, 3.0, 4.0, 5.0]
    Signal.demean!(wf)
    @test abs(sum(wf)) < 1e-9                        # mean ≈ 0 after demean
    wf2 = [1.0, 3.0, 5.0, 7.0, 9.0]                  # linear trend
    Signal.detrend!(wf2)
    @test maximum(abs.(wf2)) < 1e-9                  # detrended ≈ 0
    wf3 = ones(100)
    Signal.taper!(wf3; frac = 0.1)
    @test wf3[1] < 1.0 && wf3[50] ≈ 1.0 && wf3[end] < 1.0
end

@testset "preprocess_waveform!" begin
    dt = 0.1
    wf = randn(500)
    low_cut, high_cut = 0.1, 0.5
    out = Signal.preprocess_waveform!(copy(wf), dt, low_cut, high_cut)
    @test length(out) == length(wf)                  # full waveform, no trim
    @test all(!isnan, out)
    # do_bandpass=false: clean only, no filter
    out2 = Signal.preprocess_waveform!(copy(wf), dt, low_cut, high_cut; do_bandpass = false)
    @test length(out2) == length(wf)
end

@testset "Gaussian STF convolution" begin
    impulse = zeros(201)
    impulse[101] = 1.0
    out = Signal.convolve_gaussian_stf(impulse, 0.2, 0.01)
    @test sum(out) ≈ 1.0 atol = 1.0e-12
    @test out[(101 - 60):(101 + 60)] ≈ reverse(out[(101 - 60):(101 + 60)])
    @test count(!iszero, out) == 121
    @test Signal.convolve_gaussian_stf(impulse, 0.0, 0.01) == impulse
end

@testset "trim_time_window! non-symmetric" begin
    dt = 0.1
    obs = collect(1.0:200.0)                          # long enough, no clamp
    gf = reshape(collect(1.0:1200.0), 200, 6)
    arrival = 50
    # pre_periods=2, post_periods=5, band_high=0.5 -> pre_sec=4 (40 samples), post_sec=10 (100)
    ot, gt = Signal.trim_time_window!(obs, gf, dt, arrival, 2.0, 5.0, 0.5)
    pre_n = round(Int, 2.0 / 0.5 / dt)               # 40
    post_n = round(Int, 5.0 / 0.5 / dt)              # 100
    @test size(ot, 1) == pre_n + post_n + 1
    @test ot[1] ≈ obs[arrival - pre_n]
    @test ot[end] ≈ obs[arrival + post_n]
    @test size(gt, 2) == 6
end

@testset "resample_waveform" begin
    # Identity fast-path (exact and SAC Float32 delta truncation).
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    @test Signal.resample_waveform(x, 0.01, 0.01) == x
    @test Signal.resample_waveform(x, Float64(Float32(0.01)), 0.01) == x

    # Empty and single-element inputs.
    @test isempty(Signal.resample_waveform(Float64[], 0.01, 0.05))
    @test size(Signal.resample_waveform(zeros(Float64, 0, 6), 0.01, 0.05)) == (0, 6)
    @test size(Signal.resample_waveform(zeros(Float64, 100, 0), 0.01, 0.05)) == (20, 0)
    @test Signal.resample_waveform([3.5], 0.01, 0.05) == [3.5]

    # Invalid dt arguments.
    @test_throws ArgumentError Signal.resample_waveform(x, 0.0, 0.05)
    @test_throws ArgumentError Signal.resample_waveform(x, -0.01, 0.05)
    @test_throws ArgumentError Signal.resample_waveform(x, NaN, 0.05)
    @test_throws ArgumentError Signal.resample_waveform(x, 0.01, Inf)

    # Downsampling (100 -> 20 Hz) and upsampling (20 -> 100 Hz) on Gaussian pulse and 1 Hz sine.
    dt1 = 0.01
    dt2 = 0.05
    t1 = (0:1999) .* dt1
    g1 = exp.(-((t1 .- 10.0) .^ 2) ./ (2.0 * 0.2^2))
    g_down = Signal.resample_waveform(g1, dt1, dt2)
    t2 = (0:(length(g_down) - 1)) .* dt2
    ref_g2 = exp.(-((t2 .- 10.0) .^ 2) ./ (2.0 * 0.2^2))
    @test length(g_down) == 400
    @test t2[argmax(g_down)] ≈ 10.0 atol = 1.0e-12
    @test maximum(abs.(g_down[20:(end - 20)] .- ref_g2[20:(end - 20)])) < 1.0e-3

    g_up = Signal.resample_waveform(ref_g2, dt2, dt1)
    t_up = (0:(length(g_up) - 1)) .* dt1
    ref_g1 = exp.(-((t_up .- 10.0) .^ 2) ./ (2.0 * 0.2^2))
    @test length(g_up) == 2000
    @test t_up[argmax(g_up)] ≈ 10.0 atol = 1.0e-12
    @test maximum(abs.(g_up[100:(end - 100)] .- ref_g1[100:(end - 100)])) < 1.0e-3

    s1 = sin.(2.0 * pi .* 1.0 .* t1)
    s_down = Signal.resample_waveform(s1, dt1, dt2)
    @test length(s_down) == 400
    @test maximum(abs.(s_down[20:(end - 20)] .- sin.(2.0 * pi .* 1.0 .* t2[20:(end - 20)]))) <
          1.0e-3

    # Anti-aliasing rejection: 30 Hz sine downsampled to 20 Hz (Nyquist 10 Hz).
    hf = sin.(2.0 * pi .* 30.0 .* t1)
    hf_down = Signal.resample_waveform(hf, dt1, dt2)
    @test maximum(abs.(hf_down[20:(end - 20)])) < 1.0e-6

    # Constant, linear ramp, and large DC + ramp + sine preserve values without edge blowup.
    c = fill(42.5, 1000)
    @test Signal.resample_waveform(c, dt1, dt2) ≈ fill(42.5, 200) atol = 1.0e-12
    tr1 = (0:999) .* dt1
    tr2 = (0:199) .* dt2
    ramp = 1.0e5 .+ 3.7 .* tr1
    @test Signal.resample_waveform(ramp, dt1, dt2) ≈ (1.0e5 .+ 3.7 .* tr2) atol = 1.0e-9
    combo = 1.0e6 .+ 50.0 .* tr1 .+ sin.(2.0 * pi .* 1.0 .* tr1)
    combo_down = Signal.resample_waveform(combo, dt1, dt2)
    combo_ref = 1.0e6 .+ 50.0 .* tr2 .+ sin.(2.0 * pi .* 1.0 .* tr2)
    @test maximum(abs.(combo_down[1:20] .- combo_ref[1:20])) < 0.1
    @test maximum(abs.(combo_down[20:(end - 20)] .- combo_ref[20:(end - 20)])) < 1.0e-3

    # Non-integer rational (40 Hz, 30 Hz) and irrational float (100/pi Hz) rates.
    for fs_out in (40.0, 30.0, 100.0 / pi)
        dt_out = 1.0 / fs_out
        y = Signal.resample_waveform(g1, dt1, dt_out)
        ty = (0:(length(y) - 1)) .* dt_out
        ref_y = exp.(-((ty .- 10.0) .^ 2) ./ (2.0 * 0.2^2))
        @test maximum(abs.(y[30:(end - 30)] .- ref_y[30:(end - 30)])) < 1.0e-3
    end

    # Matrix overload matches column-wise vector resampling.
    mat = hcat([sin.(2.0 * pi .* (0.5 * c) .* t1) for c in 1:6]...)
    mat_down = Signal.resample_waveform(mat, dt1, dt2)
    @test size(mat_down) == (400, 6)
    for col in 1:6
        @test mat_down[:, col] == Signal.resample_waveform(@view(mat[:, col]), dt1, dt2)
    end
end
