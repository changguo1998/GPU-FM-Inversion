#include "kernels/xcorr_kernel.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {

struct Result {
    double cc;
    int32_t lag;
    double energy;
};

Result evaluate(const std::vector<double> &cc_values, double obs_norm2,
                const std::vector<double> &syn_norm2) {
    const int cc_rows = static_cast<int>(cc_values.size());
    std::vector<double> cc(static_cast<size_t>(cc_rows) * 6, 0.0);
    std::vector<double> synamp(static_cast<size_t>(cc_rows) * fm::XCORR_GRAM_SIZE, 0.0);
    for (int lag = 0; lag < cc_rows; ++lag) {
        cc[static_cast<size_t>(lag) * 6] = cc_values[static_cast<size_t>(lag)];
        synamp[static_cast<size_t>(lag) * fm::XCORR_GRAM_SIZE] =
            syn_norm2[static_cast<size_t>(lag)];
    }
    const double mt[6] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double output = 0.0;
    double energy = -1.0;
    int32_t lag = 0;
    fm::xcorr_work_item(mt, cc.data(), synamp.data(), &obs_norm2, &output, &lag, &energy, 1, 1,
                        cc_rows, cc_rows / 2, 0);
    return {output, lag, energy};
}

void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

void test_simd_block_parity() {
    constexpr int n_phases = 2;
    constexpr int n_trials = 11; // 8-trial SIMD block + 3-trial tail
    constexpr int maxlag = 2;
    constexpr int cc_rows = 2 * maxlag + 1;

    std::vector<double> mt(n_trials * 6, 0.0);
    for (int t = 0; t < n_trials; ++t) {
        const double phase = static_cast<double>(t + 1) * 0.37;
        mt[static_cast<size_t>(t) * 6 + 0] = std::sin(phase);
        mt[static_cast<size_t>(t) * 6 + 1] = std::cos(phase * 1.3);
        mt[static_cast<size_t>(t) * 6 + 2] = std::sin(phase * 0.5) - 0.2;
        mt[static_cast<size_t>(t) * 6 + 3] = 0.4 * std::cos(phase * 0.9);
        mt[static_cast<size_t>(t) * 6 + 4] = -0.3 * std::sin(phase * 1.7);
        mt[static_cast<size_t>(t) * 6 + 5] = 0.25 * std::cos(phase * 2.1);
    }

    // Construct positive-definite Gram matrices per (phase, lag) from synthetic vectors.
    std::vector<double> cc(n_phases * cc_rows * 6, 0.0);
    std::vector<double> synamp(n_phases * cc_rows * fm::XCORR_GRAM_SIZE, 0.0);
    for (int p = 0; p < n_phases; ++p) {
        for (int k = 0; k < cc_rows; ++k) {
            const size_t base_cc = (static_cast<size_t>(p) * cc_rows + k) * 6;
            const size_t base_syn = (static_cast<size_t>(p) * cc_rows + k) * fm::XCORR_GRAM_SIZE;
            for (int c = 0; c < 6; ++c)
                cc[base_cc + c] = std::sin(static_cast<double>(p * 13 + k * 5 + c + 1));

            for (int s = 0; s < 8; ++s) {
                double g[6];
                for (int c = 0; c < 6; ++c)
                    g[c] = std::cos(static_cast<double>(p * 7 + k * 11 + s * 3 + c + 1));
                int coeff = 0;
                for (int a = 0; a < 6; ++a)
                    for (int b = a; b < 6; ++b)
                        synamp[base_syn + coeff++] += g[a] * g[b];
            }
        }
    }
    const double obs_norm2[n_phases] = {12.5, 0.0}; // exercises active and zero-obs paths

    const size_t out_count = static_cast<size_t>(n_phases) * n_trials;
    std::vector<double> cc_ref(out_count, -9.0);
    std::vector<int32_t> lag_ref(out_count, -99);
    std::vector<double> energy_ref(out_count, -9.0);
    for (int idx = 0; idx < static_cast<int>(out_count); ++idx) {
        fm::xcorr_work_item(mt.data(), cc.data(), synamp.data(), obs_norm2, cc_ref.data(),
                            lag_ref.data(), energy_ref.data(), n_phases, n_trials, cc_rows, maxlag,
                            idx);
    }

    std::vector<double> cc_omp(out_count, -9.0);
    std::vector<int32_t> lag_omp(out_count, -99);
    std::vector<double> energy_omp(out_count, -9.0);
    fm::launch_xcorr_openmp(mt.data(), cc.data(), synamp.data(), obs_norm2, cc_omp.data(),
                            lag_omp.data(), energy_omp.data(), n_phases, n_trials, cc_rows, maxlag);

    for (size_t i = 0; i < out_count; ++i) {
        require(cc_omp[i] == cc_ref[i], "OpenMP SIMD block cc_max mismatch");
        require(lag_omp[i] == lag_ref[i], "OpenMP SIMD block best_lag mismatch");
        require(energy_omp[i] == energy_ref[i], "OpenMP SIMD block energy mismatch");
    }
}

} // namespace

int main() {
    const Result tie = evaluate({0.5, 0.5, 0.4}, 1.0, {1.0, 1.0, 1.0});
    require(tie.cc == 0.5 && tie.lag == -1, "exact tie must select first valid lag");

    const double above_half = std::nextafter(0.5, 1.0);
    const Result near_tie = evaluate({0.5, above_half, 0.4}, 1.0, {1.0, 1.0, 1.0});
    require(near_tie.cc == above_half && near_tie.lag == 0,
            "near tie must select larger signed CC");

    const Result negative = evaluate({-0.5, -0.2, -0.3}, 1.0, {1.0, 1.0, 1.0});
    require(negative.cc == -0.2 && negative.lag == 0, "negative CC must not use absolute value");

    const Result zero_observation = evaluate({0.5, 0.6, 0.7}, 0.0, {1.0, 2.0, 3.0});
    require(zero_observation.cc == 0.0 && zero_observation.lag == 0,
            "zero observation norm must be neutral");
    require(zero_observation.energy == 2.0,
            "synthetic energy must be written when observation norm is zero");

    const Result degenerate = evaluate({0.5, 0.6, 0.7}, 1.0, {0.0, 0.0, 0.0});
    require(degenerate.cc == 0.0 && degenerate.lag == 0,
            "degenerate synthetic norm must be neutral");

    test_simd_block_parity();
    return 0;
}
