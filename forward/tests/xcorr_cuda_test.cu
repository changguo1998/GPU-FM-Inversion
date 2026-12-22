#include "backends/cuda_runtime.h"
#include "kernels/fp32_norm.h"
#include "kernels/waveform_kernel.h"
#include "kernels/xcorr_kernel.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}

std::vector<double> moment_tensors(size_t n_trials) {
    std::vector<double> mt(n_trials * 6, 0.0);
    for (size_t trial = 0; trial < n_trials; ++trial)
        mt[trial * 6] = 1.0;
    return mt;
}

void evaluate_case(fm::CudaXcorrExecutor &executor, const std::vector<double> &cc_values,
                   const std::vector<double> &syn_norm2, double obs_norm2, size_t n_trials,
                   double expected_cc, int32_t expected_lag, const std::string &context) {
    const size_t cc_rows = cc_values.size();
    require(cc_rows == syn_norm2.size(), context + ": invalid test fixture");

    std::vector<double> cc(cc_rows * 6, 0.0);
    std::vector<double> synamp(cc_rows * fm::XCORR_GRAM_SIZE, 0.0);
    for (size_t lag = 0; lag < cc_rows; ++lag) {
        cc[lag * 6] = cc_values[lag];
        synamp[lag * fm::XCORR_GRAM_SIZE] = syn_norm2[lag];
    }

    const std::vector<double> mt = moment_tensors(n_trials);
    const std::vector<double> gf = {-4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0,  0.0, 0.0, 0.0, 0.0, 0.0,
                                    3.0,  0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::vector<double> output(n_trials, 123.0);
    std::vector<int32_t> lag(n_trials, 123);
    std::vector<double> energy(n_trials, -1.0);
    std::vector<double> amplitude(n_trials, -1.0);
    std::vector<int8_t> sign(n_trials, 9);
    executor.evaluate(mt.data(), cc.data(), synamp.data(), &obs_norm2, gf.data(), output.data(),
                      lag.data(), energy.data(), amplitude.data(), sign.data(), n_trials, cc_rows,
                      4, static_cast<int>(cc_rows / 2), context);
    for (size_t trial = 0; trial < n_trials; ++trial) {
        require(output[trial] == expected_cc, context + ": wrong CC");
        require(lag[trial] == expected_lag, context + ": wrong lag");
        require(energy[trial] == syn_norm2[cc_rows / 2], context + ": wrong energy");
        require(amplitude[trial] == 3.5, context + ": wrong amplitude");
        require(sign[trial] == -1, context + ": wrong sign");
    }
}

void test_multiphase_pitch_and_shared_mt() {
    constexpr size_t n_phases = 2;
    constexpr size_t cc_rows = 3;
    constexpr size_t n_samples = 4;
    constexpr size_t n_trials = 5;

    std::vector<double> cc(n_phases * cc_rows * 6, 0.0);
    std::vector<double> synamp(n_phases * cc_rows * fm::XCORR_GRAM_SIZE, 0.0);
    const double obs_norm2[n_phases] = {1.0, 1.0};

    // phase 0 best cc=0.5 at lag=-1; phase 1 best cc=-0.2 at lag=0
    cc[(0 * cc_rows + 0) * 6] = 0.5;
    cc[(0 * cc_rows + 1) * 6] = 0.4;
    cc[(0 * cc_rows + 2) * 6] = 0.3;
    cc[(1 * cc_rows + 0) * 6] = -0.5;
    cc[(1 * cc_rows + 1) * 6] = -0.2;
    cc[(1 * cc_rows + 2) * 6] = -0.3;
    for (size_t p = 0; p < n_phases; ++p)
        for (size_t k = 0; k < cc_rows; ++k)
            synamp[(p * cc_rows + k) * fm::XCORR_GRAM_SIZE] = 1.0;

    std::vector<double> gf(n_phases * n_samples * 6, 0.0);
    const double phase0[] = {-4.0, 2.0, 3.0, -1.0};
    const double phase1[] = {0.0, -2.0, 2.0, 0.0};
    for (size_t s = 0; s < n_samples; ++s) {
        gf[(0 * n_samples + s) * 6] = phase0[s];
        gf[(1 * n_samples + s) * 6] = phase1[s];
    }

    const std::vector<double> mt = moment_tensors(n_trials);
    std::vector<double> output(n_phases * n_trials, 123.0);
    std::vector<int32_t> lag(n_phases * n_trials, 123);
    std::vector<double> energy(n_phases * n_trials, -1.0);
    std::vector<double> amplitude(n_phases * n_trials, -1.0);
    std::vector<int8_t> sign(n_phases * n_trials, 9);

    // Exercise cudaMemcpy2D pitch across residual batches (batch_limit=2).
    fm::CudaXcorrExecutor batched(n_phases, cc_rows, n_samples, n_trials, 2, true, true);
    batched.evaluate(mt.data(), cc.data(), synamp.data(), obs_norm2, gf.data(), output.data(),
                     lag.data(), energy.data(), amplitude.data(), sign.data(), n_trials, cc_rows,
                     n_samples, 1, "multiphase pitched D2H");
    for (size_t t = 0; t < n_trials; ++t) {
        require(output[0 * n_trials + t] == 0.5 && lag[0 * n_trials + t] == -1,
                "phase 0 pitched mismatch");
        require(output[1 * n_trials + t] == -0.2 && lag[1 * n_trials + t] == 0,
                "phase 1 pitched mismatch");
        require(energy[0 * n_trials + t] == 1.0 && energy[1 * n_trials + t] == 1.0,
                "energy pitched mismatch");
        require(amplitude[0 * n_trials + t] == 3.5 && sign[0 * n_trials + t] == -1,
                "phase 0 waveform pitched mismatch");
        require(amplitude[1 * n_trials + t] == 2.0 && sign[1 * n_trials + t] == -1,
                "phase 1 waveform pitched mismatch");
    }

    // Exercise shared MT H2D reuse across consecutive calls.
    fm::CudaXcorrExecutor shared(n_phases, cc_rows, n_samples, n_trials, n_trials, true, true);
    for (int call = 0; call < 2; ++call) {
        std::fill(output.begin(), output.end(), 123.0);
        std::fill(lag.begin(), lag.end(), 123);
        shared.evaluate(mt.data(), cc.data(), synamp.data(), obs_norm2, gf.data(), output.data(),
                        lag.data(), energy.data(), amplitude.data(), sign.data(), n_trials, cc_rows,
                        n_samples, 1, "shared MT reuse", true);
        for (size_t t = 0; t < n_trials; ++t) {
            require(output[0 * n_trials + t] == 0.5 && lag[0 * n_trials + t] == -1,
                    "shared MT phase 0 mismatch");
            require(output[1 * n_trials + t] == -0.2 && lag[1 * n_trials + t] == 0,
                    "shared MT phase 1 mismatch");
        }
    }
}

void test_fp32_cuda() {
    // Multi-phase pitched D2H (batch_limit=2, n_trials=5).
    {
        constexpr size_t n_phases = 2;
        constexpr size_t cc_rows = 3;
        constexpr size_t n_samples = 4;
        constexpr size_t n_trials = 5;

        std::vector<double> cc(n_phases * cc_rows * 6, 0.0);
        std::vector<double> synamp(n_phases * cc_rows * fm::XCORR_GRAM_SIZE, 0.0);
        const double obs_norm2[n_phases] = {1.0, 1.0};
        cc[(0 * cc_rows + 0) * 6] = 0.5;
        cc[(0 * cc_rows + 1) * 6] = 0.4;
        cc[(0 * cc_rows + 2) * 6] = 0.3;
        cc[(1 * cc_rows + 0) * 6] = -0.5;
        cc[(1 * cc_rows + 1) * 6] = -0.2;
        cc[(1 * cc_rows + 2) * 6] = -0.3;
        for (size_t p = 0; p < n_phases; ++p)
            for (size_t k = 0; k < cc_rows; ++k)
                synamp[(p * cc_rows + k) * fm::XCORR_GRAM_SIZE] = 1.0;

        std::vector<double> gf(n_phases * n_samples * 6, 0.0);
        const double phase0[] = {-4.0, 2.0, 3.0, -1.0};
        const double phase1[] = {0.0, -2.0, 2.0, 0.0};
        for (size_t s = 0; s < n_samples; ++s) {
            gf[(0 * n_samples + s) * 6] = phase0[s];
            gf[(1 * n_samples + s) * 6] = phase1[s];
        }
        const std::vector<double> mt = moment_tensors(n_trials);
        std::vector<double> output(n_phases * n_trials, 123.0);
        std::vector<int32_t> lag(n_phases * n_trials, 123);
        std::vector<double> energy(n_phases * n_trials, -1.0);
        std::vector<double> amplitude(n_phases * n_trials, -1.0);
        std::vector<int8_t> sign(n_phases * n_trials, 9);

        fm::CudaXcorrExecutor exec(n_phases, cc_rows, n_samples, n_trials, 2, true, true,
                                   fm::ComputePrecision::FP32);
        exec.evaluate(mt.data(), cc.data(), synamp.data(), obs_norm2, gf.data(), output.data(),
                      lag.data(), energy.data(), amplitude.data(), sign.data(), n_trials, cc_rows,
                      n_samples, 1, "FP32 pitched D2H");
        for (size_t t = 0; t < n_trials; ++t) {
            require(std::fabs(output[0 * n_trials + t] - 0.5) <= 1e-6 &&
                        lag[0 * n_trials + t] == -1,
                    "FP32 phase 0 pitched mismatch");
            require(std::fabs(output[1 * n_trials + t] - (-0.2)) <= 1e-6 &&
                        lag[1 * n_trials + t] == 0,
                    "FP32 phase 1 pitched mismatch");
            require(std::fabs(energy[0 * n_trials + t] - 1.0) <= 1e-6 &&
                        std::fabs(energy[1 * n_trials + t] - 1.0) <= 1e-6,
                    "FP32 energy pitched mismatch");
            require(std::fabs(amplitude[0 * n_trials + t] - 3.5) <= 1e-5 &&
                        sign[0 * n_trials + t] == -1,
                    "FP32 phase 0 waveform pitched mismatch");
            require(std::fabs(amplitude[1 * n_trials + t] - 2.0) <= 1e-5 &&
                        sign[1 * n_trials + t] == -1,
                    "FP32 phase 1 waveform pitched mismatch");
        }
    }

    // Multi-block + tail threads (300 trials), multi-tile lags/samples (75/150),
    // extreme dynamic range (1e50 / 1e-50 synamp, 1e25 / 1e-25 GF), zero-obs & zero-synamp,
    // shared MT reuse, and parity vs FP64 CUDA.
    {
        constexpr size_t n_phases = 4;
        constexpr size_t maxlag = 37;
        constexpr size_t cc_rows = 2 * maxlag + 1; // 75 -> 3 tiles of 32
        constexpr size_t n_samples = 150;          // 3 tiles of 64
        constexpr size_t n_trials = 300;           // 3 blocks of 128 (tail=44)

        std::vector<double> mt(n_trials * 6, 0.0);
        for (size_t t = 0; t < n_trials; ++t) {
            const double a = static_cast<double>(t + 1) * 0.17;
            mt[t * 6 + 0] = std::sin(a);
            mt[t * 6 + 1] = std::cos(a * 1.1);
            mt[t * 6 + 2] = std::sin(a * 0.6) - 0.1;
            mt[t * 6 + 3] = 0.4 * std::cos(a * 0.8);
            mt[t * 6 + 4] = -0.3 * std::sin(a * 1.3);
            mt[t * 6 + 5] = 0.25 * std::cos(a * 1.7);
        }

        const double obs_scales[n_phases] = {1e20, 1e-20, 0.0, 1.0};
        const double gf_scales[n_phases] = {1e25, 1e-25, 1.0, 0.0};
        std::vector<double> cc(n_phases * cc_rows * 6, 0.0);
        std::vector<double> synamp(n_phases * cc_rows * fm::XCORR_GRAM_SIZE, 0.0);
        std::vector<double> gf(n_phases * n_samples * 6, 0.0);
        double obs_norm2[n_phases] = {};

        for (size_t p = 0; p < n_phases; ++p) {
            const double os = obs_scales[p];
            const double gs = gf_scales[p];
            obs_norm2[p] = 15.0 * os * os;
            for (size_t k = 0; k < cc_rows; ++k) {
                const size_t base_cc = (p * cc_rows + k) * 6;
                const size_t base_syn = (p * cc_rows + k) * fm::XCORR_GRAM_SIZE;
                for (size_t c = 0; c < 6; ++c)
                    cc[base_cc + c] =
                        0.25 * std::sin(static_cast<double>(p * 13 + k * 5 + c + 1)) * os * gs;
                for (size_t s = 0; s < 8; ++s) {
                    double v[6];
                    for (size_t c = 0; c < 6; ++c)
                        v[c] = std::cos(static_cast<double>(p * 7 + k * 11 + s * 3 + c + 1)) * gs;
                    int coeff = 0;
                    for (int a = 0; a < 6; ++a)
                        for (int b = a; b < 6; ++b)
                            synamp[base_syn + coeff++] += v[a] * v[b];
                }
            }
            for (size_t s = 0; s < n_samples; ++s)
                for (size_t c = 0; c < 6; ++c)
                    gf[(p * n_samples + s) * 6 + c] =
                        std::sin(static_cast<double>(p * 23 + s * 7 + c * 3 + 1)) * gs;
        }

        const size_t out_count = n_phases * n_trials;
        std::vector<double> cc64(out_count), e64(out_count), a64(out_count);
        std::vector<int32_t> l64(out_count);
        std::vector<int8_t> s64(out_count);
        fm::CudaXcorrExecutor exec64(n_phases, cc_rows, n_samples, n_trials, n_trials, true, true,
                                     fm::ComputePrecision::FP64);
        exec64.evaluate(mt.data(), cc.data(), synamp.data(), obs_norm2, gf.data(), cc64.data(),
                        l64.data(), e64.data(), a64.data(), s64.data(), n_trials, cc_rows,
                        n_samples, static_cast<int>(maxlag), "FP64 ref");

        // Per-phase Gram scale bounds FP32 quadratic-form cancellation error.
        std::vector<double> syn_max(n_phases, 0.0);
        for (size_t p = 0; p < n_phases; ++p)
            for (size_t k = 0; k < cc_rows; ++k)
                for (int c = 0; c < fm::XCORR_GRAM_SIZE; ++c)
                    syn_max[p] = std::max(
                        syn_max[p], std::fabs(synamp[(p * cc_rows + k) * fm::XCORR_GRAM_SIZE + c]));

        std::vector<double> cc32(out_count), e32(out_count), a32(out_count);
        std::vector<int32_t> l32(out_count);
        std::vector<int8_t> s32(out_count);
        fm::CudaXcorrExecutor exec32(n_phases, cc_rows, n_samples, n_trials, n_trials, true, true,
                                     fm::ComputePrecision::FP32);
        for (int call = 0; call < 2; ++call) {
            std::fill(cc32.begin(), cc32.end(), 123.0);
            std::fill(l32.begin(), l32.end(), 123);
            exec32.evaluate(mt.data(), cc.data(), synamp.data(), obs_norm2, gf.data(), cc32.data(),
                            l32.data(), e32.data(), a32.data(), s32.data(), n_trials, cc_rows,
                            n_samples, static_cast<int>(maxlag), "FP32 tiled + shared MT", true);
            for (size_t i = 0; i < out_count; ++i) {
                const size_t p = i / n_trials;
                const size_t t = i % n_trials;
                double m_norm2 = 0.0;
                for (size_t c = 0; c < 6; ++c)
                    m_norm2 += mt[t * 6 + c] * mt[t * 6 + c];
                require(std::isfinite(cc32[i]) && cc32[i] >= -1.0 && cc32[i] <= 1.0,
                        "FP32 CUDA cc_max out of bounds");
                require(std::fabs(cc32[i] - cc64[i]) <= 1e-5, "FP32 CUDA cc_max drifted from FP64");
                require(l32[i] == l64[i], "FP32 CUDA best_lag mismatch");
                const double e_denom = std::max({1e-300, std::fabs(e64[i]), syn_max[p] * m_norm2});
                const double erel = std::fabs(e32[i] - e64[i]) / e_denom;
                const double arel =
                    std::fabs(a32[i] - a64[i]) / std::max(1e-300, std::fabs(a64[i]));
                if (erel > 1e-5)
                    throw std::runtime_error(
                        "FP32 CUDA energy drifted from FP64: i=" + std::to_string(i) +
                        " e32=" + std::to_string(e32[i]) + " e64=" + std::to_string(e64[i]) +
                        " erel=" + std::to_string(erel));
                if (arel > 1e-5)
                    throw std::runtime_error(
                        "FP32 CUDA amp_scale drifted from FP64: i=" + std::to_string(i) +
                        " a32=" + std::to_string(a32[i]) + " a64=" + std::to_string(a64[i]) +
                        " arel=" + std::to_string(arel));
                require(s32[i] == s64[i], "FP32 CUDA sign_scale mismatch");
            }
        }

        // Direct CPU FP32 vs GPU FP32 parity on the same normalized fixture.
        std::vector<float> mt_f32;
        fm::pack_mt_fp32(mt.data(), n_trials, mt_f32);
        fm::NormalizedComboFP32 norm;
        fm::normalize_combo_fp32(cc.data(), synamp.data(), obs_norm2, gf.data(), n_phases, cc_rows,
                                 n_samples, norm);
        std::vector<double> cc_cpu32(out_count), e_cpu32(out_count), a_cpu32(out_count);
        std::vector<int32_t> l_cpu32(out_count);
        std::vector<int8_t> s_cpu32(out_count);
        fm::launch_xcorr_openmp_f32(mt_f32.data(), norm.cc.data(), norm.synamp.data(),
                                    norm.syn_scale.data(), norm.obs_valid.data(), cc_cpu32.data(),
                                    l_cpu32.data(), e_cpu32.data(), static_cast<int>(n_phases),
                                    static_cast<int>(n_trials), static_cast<int>(cc_rows),
                                    static_cast<int>(maxlag));
        fm::launch_waveform_openmp_f32(mt_f32.data(), norm.gf.data(), norm.gf_scale.data(),
                                       a_cpu32.data(), s_cpu32.data(), static_cast<int>(n_phases),
                                       static_cast<int>(n_trials), static_cast<int>(n_samples));
        for (size_t i = 0; i < out_count; ++i) {
            const size_t p = i / n_trials;
            const size_t t = i % n_trials;
            double m_norm2 = 0.0;
            for (size_t c = 0; c < 6; ++c)
                m_norm2 += mt[t * 6 + c] * mt[t * 6 + c];
            require(std::fabs(cc_cpu32[i] - cc32[i]) <= 1e-5,
                    "CPU FP32 vs GPU FP32 cc_max mismatch");
            require(l_cpu32[i] == l32[i], "CPU FP32 vs GPU FP32 best_lag mismatch");
            const double e_denom = std::max({1e-300, std::fabs(e32[i]), syn_max[p] * m_norm2});
            const double erel = std::fabs(e_cpu32[i] - e32[i]) / e_denom;
            require(erel <= 1e-5, "CPU FP32 vs GPU FP32 energy mismatch");
            const double arel =
                std::fabs(a_cpu32[i] - a32[i]) / std::max(1e-300, std::fabs(a32[i]));
            require(arel <= 1e-5, "CPU FP32 vs GPU FP32 amp_scale mismatch");
            require(s_cpu32[i] == s32[i], "CPU FP32 vs GPU FP32 sign_scale mismatch");
        }
    }
}

} // namespace

int main() {
    const fm::CudaProbeResult probe = fm::probe_cuda_device();
    require(probe.status == fm::CudaProbeStatus::Available,
            "CUDA device unavailable: " + probe.error);

    fm::CudaXcorrExecutor executor(1, 3, 4, 5, 2, true, true);
    evaluate_case(executor, {0.5, 0.5, 0.4}, {1.0, 1.0, 1.0}, 1.0, 5, 0.5, -1,
                  "exact tie residual batch");

    const double above_half = std::nextafter(0.5, 1.0);
    evaluate_case(executor, {0.5, above_half, 0.4}, {1.0, 1.0, 1.0}, 1.0, 1, above_half, 0,
                  "near tie smaller combo");
    evaluate_case(executor, {-0.5, -0.2, -0.3}, {1.0, 1.0, 1.0}, 1.0, 3, -0.2, 0,
                  "signed negative correlation");
    evaluate_case(executor, {-0.75}, {1.0}, 1.0, 2, -0.75, 0, "single-row overwrite");
    evaluate_case(executor, {0.5, 0.6, 0.7}, {1.0, 1.0, 1.0}, 0.0, 2, 0.0, 0,
                  "zero observation norm");
    evaluate_case(executor, {0.5, 0.6, 0.7}, {0.0, 0.0, 0.0}, 1.0, 2, 0.0, 0,
                  "degenerate synthetic norm");

    test_multiphase_pitch_and_shared_mt();
    test_fp32_cuda();

    // Verify 16-arg overload with smaller n_phases < max_phases matches full-size evaluation.
    {
        fm::CudaXcorrExecutor wide_exec(4, 3, 4, 3, 2, true, true);
        const std::vector<double> mt = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                                        0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0};
        const std::vector<double> cc(2 * 3 * 6, 0.25);
        std::vector<double> synamp(2 * 3 * fm::XCORR_GRAM_SIZE, 0.0);
        for (size_t i = 0; i < 2 * 3; ++i) {
            synamp[i * fm::XCORR_GRAM_SIZE + 0] = 1.0;
            synamp[i * fm::XCORR_GRAM_SIZE + 6] = 1.0;
            synamp[i * fm::XCORR_GRAM_SIZE + 11] = 1.0;
        }
        const double obs_n2[2] = {1.0, 2.0};
        const std::vector<double> gf(2 * 4 * 6, 0.5);
        std::vector<double> cc_out(2 * 3), en_out(2 * 3), amp_out(2 * 3);
        std::vector<int32_t> lag_out(2 * 3);
        std::vector<int8_t> sgn_out(2 * 3);
        wide_exec.evaluate(mt.data(), cc.data(), synamp.data(), obs_n2, gf.data(), cc_out.data(),
                           lag_out.data(), en_out.data(), amp_out.data(), sgn_out.data(), 2, 3, 3,
                           4, 1, "sub-phase overload");
        std::vector<double> cc_ref(2 * 3), en_ref(2 * 3), amp_ref(2 * 3);
        std::vector<int32_t> lag_ref(2 * 3);
        std::vector<int8_t> sgn_ref(2 * 3);
        fm::launch_xcorr_openmp(mt.data(), cc.data(), synamp.data(), obs_n2, cc_ref.data(),
                                lag_ref.data(), en_ref.data(), 2, 3, 3, 1);
        fm::launch_waveform_openmp(mt.data(), gf.data(), amp_ref.data(), sgn_ref.data(), 2, 3, 4);
        for (size_t i = 0; i < 2 * 3; ++i) {
            require(std::fabs(cc_out[i] - cc_ref[i]) <= 1e-12, "sub-phase CUDA cc mismatch");
            require(lag_out[i] == lag_ref[i], "sub-phase CUDA lag mismatch");
            require(std::fabs(en_out[i] - en_ref[i]) <= 1e-12, "sub-phase CUDA energy mismatch");
            require(std::fabs(amp_out[i] - amp_ref[i]) <= 1e-12, "sub-phase CUDA amp mismatch");
            require(sgn_out[i] == sgn_ref[i], "sub-phase CUDA sign mismatch");
        }
    }

    std::cout << "xcorr_cuda_test: PASS" << std::endl;
    return 0;
}
