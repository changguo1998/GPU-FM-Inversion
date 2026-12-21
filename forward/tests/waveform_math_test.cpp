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
    return 0;
}
