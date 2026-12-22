#include "kernels/fp32_norm.h"
#include "kernels/waveform_kernel.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

void test_simd_block_parity() {
    constexpr int n_phases = 2;
    constexpr int n_trials = 11; // 8-trial SIMD block + 3-trial tail
    constexpr int n_samples = 17;

    std::vector<double> gf(n_phases * n_samples * 6, 0.0);
    for (int p = 0; p < n_phases; ++p)
        for (int s = 0; s < n_samples; ++s)
            for (int c = 0; c < 6; ++c)
                gf[(static_cast<size_t>(p) * n_samples + s) * 6 + c] =
                    std::sin(static_cast<double>(p * 19 + s * 7 + c * 3 + 1));

    std::vector<double> mt(n_trials * 6, 0.0);
    for (int t = 0; t < n_trials; ++t)
        for (int c = 0; c < 6; ++c)
            mt[static_cast<size_t>(t) * 6 + c] = std::cos(static_cast<double>(t * 11 + c * 5 + 1));

    const size_t out_count = static_cast<size_t>(n_phases) * n_trials;
    std::vector<double> amp_ref(out_count, -1.0);
    std::vector<int8_t> sign_ref(out_count, 9);
    for (int idx = 0; idx < static_cast<int>(out_count); ++idx) {
        fm::waveform_scale_work_item(mt.data(), gf.data(), amp_ref.data(), sign_ref.data(),
                                     n_phases, n_trials, n_samples, idx);
    }

    std::vector<double> amp_omp(out_count, -1.0);
    std::vector<int8_t> sign_omp(out_count, 9);
    fm::launch_waveform_openmp(mt.data(), gf.data(), amp_omp.data(), sign_omp.data(), n_phases,
                               n_trials, n_samples);

    for (size_t i = 0; i < out_count; ++i) {
        require(amp_omp[i] == amp_ref[i], "OpenMP SIMD block amp_scale mismatch");
        require(sign_omp[i] == sign_ref[i], "OpenMP SIMD block sign_scale mismatch");
    }
}

void test_fp32_normalized_parity_and_range() {
    constexpr int n_phases = 2;
    constexpr int n_trials = 21; // 16-trial SIMD block + 5-trial tail
    constexpr int n_samples = 17;
    const double scales[n_phases] = {1e25, 1e-25};

    std::vector<double> gf(n_phases * n_samples * 6, 0.0);
    for (int p = 0; p < n_phases; ++p)
        for (int s = 0; s < n_samples; ++s)
            for (int c = 0; c < 6; ++c)
                gf[(static_cast<size_t>(p) * n_samples + s) * 6 + c] =
                    std::sin(static_cast<double>(p * 19 + s * 7 + c * 3 + 1)) * scales[p];

    std::vector<double> mt(n_trials * 6, 0.0);
    for (int t = 0; t < n_trials; ++t)
        for (int c = 0; c < 6; ++c)
            mt[static_cast<size_t>(t) * 6 + c] = std::cos(static_cast<double>(t * 11 + c * 5 + 1));

    const size_t out_count = static_cast<size_t>(n_phases) * n_trials;
    std::vector<double> amp_f64(out_count, -1.0);
    std::vector<int8_t> sign_f64(out_count, 9);
    fm::launch_waveform_openmp(mt.data(), gf.data(), amp_f64.data(), sign_f64.data(), n_phases,
                               n_trials, n_samples);

    std::vector<float> mt_f32;
    fm::pack_mt_fp32(mt.data(), n_trials, mt_f32);
    const std::vector<double> dummy_cc(n_phases * 6, 0.0);
    const std::vector<double> dummy_syn(n_phases * fm::XCORR_GRAM_SIZE, 1.0);
    const double dummy_obs[n_phases] = {1.0, 1.0};
    fm::NormalizedComboFP32 norm;
    fm::normalize_combo_fp32(dummy_cc.data(), dummy_syn.data(), dummy_obs, gf.data(), n_phases, 1,
                             n_samples, norm);

    std::vector<double> amp_ref(out_count, -1.0);
    std::vector<int8_t> sign_ref(out_count, 9);
    for (int idx = 0; idx < static_cast<int>(out_count); ++idx) {
        fm::waveform_scale_work_item_f32(mt_f32.data(), norm.gf.data(), norm.gf_scale.data(),
                                         amp_ref.data(), sign_ref.data(), n_phases, n_trials,
                                         n_samples, idx);
    }

    std::vector<double> amp_omp(out_count, -1.0);
    std::vector<int8_t> sign_omp(out_count, 9);
    fm::launch_waveform_openmp_f32(mt_f32.data(), norm.gf.data(), norm.gf_scale.data(),
                                   amp_omp.data(), sign_omp.data(), n_phases, n_trials, n_samples);

    for (size_t i = 0; i < out_count; ++i) {
        require(amp_omp[i] == amp_ref[i], "OpenMP FP32 waveform SIMD block amp mismatch");
        require(sign_omp[i] == sign_ref[i], "OpenMP FP32 waveform SIMD block sign mismatch");
        const double rerr =
            std::fabs(amp_omp[i] - amp_f64[i]) / std::max(1e-300, std::fabs(amp_f64[i]));
        require(std::isfinite(amp_omp[i]) && rerr <= 1e-5,
                "FP32 normalized amp_scale drifted from FP64");
        require(sign_omp[i] == sign_f64[i], "FP32 normalized sign_scale mismatch");
    }
}

void test_fp32_simd_edge_cases() {
    constexpr int n_phases = 2;
    constexpr int n_trials = 17; // 16-trial SIMD block + 1-trial tail
    constexpr int n_samples = 6;

    // Repeated min/max extrema verify strict < / > selects the earlier sample.
    const float phase0[n_samples] = {0.0f, -2.0f, 2.0f, -2.0f, 2.0f, 0.0f};
    const float phase1[n_samples] = {0.0f, 3.0f, -3.0f, 3.0f, -3.0f, 0.0f};
    std::vector<float> gf(n_phases * n_samples * 6, 0.0f);
    for (int s = 0; s < n_samples; ++s) {
        gf[(static_cast<size_t>(0) * n_samples + s) * 6] = phase0[s];
        gf[(static_cast<size_t>(1) * n_samples + s) * 6] = phase1[s];
    }

    std::vector<float> mt(n_trials * 6, 0.0f);
    for (int t = 0; t < n_trials; ++t)
        mt[static_cast<size_t>(t) * 6] = (t % 2 == 0) ? 1.0f : -1.0f;

    const double gf_scale[n_phases] = {1.0, 1.0};
    const size_t out_count = static_cast<size_t>(n_phases) * n_trials;
    std::vector<double> amp_ref(out_count, -1.0);
    std::vector<int8_t> sign_ref(out_count, 9);
    for (int idx = 0; idx < static_cast<int>(out_count); ++idx) {
        fm::waveform_scale_work_item_f32(mt.data(), gf.data(), gf_scale, amp_ref.data(),
                                         sign_ref.data(), n_phases, n_trials, n_samples, idx);
    }

    std::vector<double> amp_omp(out_count, -1.0);
    std::vector<int8_t> sign_omp(out_count, 9);
    fm::launch_waveform_openmp_f32(mt.data(), gf.data(), gf_scale, amp_omp.data(), sign_omp.data(),
                                   n_phases, n_trials, n_samples);

    for (int p = 0; p < n_phases; ++p) {
        const double expected_amp = (p == 0) ? 2.0 : 3.0;
        const int8_t base_sign = (p == 0) ? int8_t {-1} : int8_t {1};
        for (int t = 0; t < n_trials; ++t) {
            const size_t i = static_cast<size_t>(p) * n_trials + t;
            require(amp_omp[i] == amp_ref[i], "FP32 waveform SIMD tie amp != work item");
            require(sign_omp[i] == sign_ref[i], "FP32 waveform SIMD tie sign != work item");
            const int8_t expected_sign = (t % 2 == 0) ? base_sign : static_cast<int8_t>(-base_sign);
            require(amp_omp[i] == expected_amp && sign_omp[i] == expected_sign,
                    "FP32 waveform SIMD tie unexpected result");
        }
    }
}

} // namespace

int main() {
    constexpr int n_phases = 2;
    constexpr int n_trials = 2;
    constexpr int n_samples = 4;

    std::vector<double> gf(n_phases * n_samples * 6, 0.0);
    const double phase0[] = {-4.0, 2.0, 3.0, -1.0};
    const double phase1[] = {0.0, -2.0, 2.0, 0.0};
    for (int sample = 0; sample < n_samples; ++sample) {
        gf[(static_cast<size_t>(0) * n_samples + sample) * 6] = phase0[sample];
        gf[(static_cast<size_t>(1) * n_samples + sample) * 6] = phase1[sample];
    }

    const double mt[] = {
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    };
    std::vector<double> amplitude(n_phases * n_trials, -1.0);
    std::vector<int8_t> sign(n_phases * n_trials, 9);
    fm::launch_waveform_openmp(mt, gf.data(), amplitude.data(), sign.data(), n_phases, n_trials,
                               n_samples);

    // Row-major [n_phases × n_trials]: phase * n_trials + trial
    require(amplitude[0 * n_trials + 0] == 3.5 && sign[0 * n_trials + 0] == -1,
            "phase 0 trial 0 mismatch");
    require(amplitude[0 * n_trials + 1] == 7.0 && sign[0 * n_trials + 1] == 1,
            "phase 0 trial 1 mismatch");
    require(amplitude[1 * n_trials + 0] == 2.0 && sign[1 * n_trials + 0] == -1,
            "equal extrema must use the earlier sample");
    require(amplitude[1 * n_trials + 1] == 4.0 && sign[1 * n_trials + 1] == 1,
            "phase 1 trial 1 mismatch");

    double zero_amplitude = -1.0;
    int8_t zero_sign = 9;
    fm::waveform_scale_work_item(mt, gf.data(), &zero_amplitude, &zero_sign, 1, 1, 0, 0);
    require(zero_amplitude == 0.0 && zero_sign == 0, "empty waveform must be neutral");

    test_simd_block_parity();
    test_fp32_normalized_parity_and_range();
    test_fp32_simd_edge_cases();
    return 0;
}
