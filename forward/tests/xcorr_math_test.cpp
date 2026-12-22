#include "kernels/fp32_norm.h"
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

void test_fp32_normalized_parity_and_range() {
    constexpr int n_phases = 2;
    constexpr int n_trials = 21; // 16-trial SIMD block + 5-trial tail
    constexpr int maxlag = 2;
    constexpr int cc_rows = 2 * maxlag + 1;

    std::vector<double> mt(n_trials * 6, 0.0);
    for (int t = 0; t < n_trials; ++t) {
        const double phase = static_cast<double>(t + 1) * 0.29;
        mt[static_cast<size_t>(t) * 6 + 0] = std::sin(phase);
        mt[static_cast<size_t>(t) * 6 + 1] = std::cos(phase * 1.1);
        mt[static_cast<size_t>(t) * 6 + 2] = std::sin(phase * 0.7) - 0.15;
        mt[static_cast<size_t>(t) * 6 + 3] = 0.4 * std::cos(phase * 0.8);
        mt[static_cast<size_t>(t) * 6 + 4] = -0.3 * std::sin(phase * 1.5);
        mt[static_cast<size_t>(t) * 6 + 5] = 0.25 * std::cos(phase * 1.9);
    }

    std::vector<double> cc(n_phases * cc_rows * 6, 0.0);
    std::vector<double> synamp(n_phases * cc_rows * fm::XCORR_GRAM_SIZE, 0.0);
    const double obs_scales[n_phases] = {1e20, 1e-20};
    const double gf_scales[n_phases] = {1e25, 1e-25};
    double obs_norm2[n_phases] = {0.0, 0.0};

    for (int p = 0; p < n_phases; ++p) {
        const double os = obs_scales[p];
        const double gs = gf_scales[p];
        obs_norm2[p] = 12.5 * os * os;
        for (int k = 0; k < cc_rows; ++k) {
            const size_t base_cc = (static_cast<size_t>(p) * cc_rows + k) * 6;
            const size_t base_syn = (static_cast<size_t>(p) * cc_rows + k) * fm::XCORR_GRAM_SIZE;
            for (int c = 0; c < 6; ++c)
                cc[base_cc + c] =
                    0.3 * std::sin(static_cast<double>(p * 13 + k * 5 + c + 1)) * os * gs;

            for (int s = 0; s < 8; ++s) {
                double g[6];
                for (int c = 0; c < 6; ++c)
                    g[c] = std::cos(static_cast<double>(p * 7 + k * 11 + s * 3 + c + 1)) * gs;
                int coeff = 0;
                for (int a = 0; a < 6; ++a)
                    for (int b = a; b < 6; ++b)
                        synamp[base_syn + coeff++] += g[a] * g[b];
            }
        }
    }

    const size_t out_count = static_cast<size_t>(n_phases) * n_trials;
    std::vector<double> cc_f64(out_count, 0.0);
    std::vector<int32_t> lag_f64(out_count, 0);
    std::vector<double> energy_f64(out_count, 0.0);
    fm::launch_xcorr_openmp(mt.data(), cc.data(), synamp.data(), obs_norm2, cc_f64.data(),
                            lag_f64.data(), energy_f64.data(), n_phases, n_trials, cc_rows, maxlag);

    std::vector<float> mt_f32;
    fm::pack_mt_fp32(mt.data(), n_trials, mt_f32);
    fm::NormalizedComboFP32 norm;
    fm::normalize_combo_fp32(cc.data(), synamp.data(), obs_norm2, nullptr, n_phases, cc_rows, 0,
                             norm);

    std::vector<double> cc_ref(out_count, -9.0);
    std::vector<int32_t> lag_ref(out_count, -99);
    std::vector<double> energy_ref(out_count, -9.0);
    for (int idx = 0; idx < static_cast<int>(out_count); ++idx) {
        fm::xcorr_work_item_f32(mt_f32.data(), norm.cc.data(), norm.synamp.data(),
                                norm.syn_scale.data(), norm.obs_valid.data(), cc_ref.data(),
                                lag_ref.data(), energy_ref.data(), n_phases, n_trials, cc_rows,
                                maxlag, idx);
    }

    std::vector<double> cc_omp(out_count, -9.0);
    std::vector<int32_t> lag_omp(out_count, -99);
    std::vector<double> energy_omp(out_count, -9.0);
    fm::launch_xcorr_openmp_f32(mt_f32.data(), norm.cc.data(), norm.synamp.data(),
                                norm.syn_scale.data(), norm.obs_valid.data(), cc_omp.data(),
                                lag_omp.data(), energy_omp.data(), n_phases, n_trials, cc_rows,
                                maxlag);

    for (size_t i = 0; i < out_count; ++i) {
        require(cc_omp[i] == cc_ref[i], "OpenMP FP32 SIMD block cc_max mismatch");
        require(lag_omp[i] == lag_ref[i], "OpenMP FP32 SIMD block best_lag mismatch");
        require(energy_omp[i] == energy_ref[i], "OpenMP FP32 SIMD block energy mismatch");
        require(std::isfinite(cc_omp[i]) && cc_omp[i] >= -1.0 && cc_omp[i] <= 1.0,
                "FP32 cc_max out of bounds");
        require(std::fabs(cc_omp[i] - cc_f64[i]) <= 1e-5,
                "FP32 normalized cc_max drifted from FP64");
        require(lag_omp[i] == lag_f64[i], "FP32 normalized best_lag mismatch");
        const double erel =
            std::fabs(energy_omp[i] - energy_f64[i]) / std::max(1e-300, std::fabs(energy_f64[i]));
        require(erel <= 1e-5, "FP32 normalized energy drifted from FP64");
    }

    // Zero observation norm keeps valid synthetic energy.
    obs_norm2[0] = 0.0;
    fm::normalize_combo_fp32(cc.data(), synamp.data(), obs_norm2, nullptr, n_phases, cc_rows, 0,
                             norm);
    fm::launch_xcorr_openmp_f32(mt_f32.data(), norm.cc.data(), norm.synamp.data(),
                                norm.syn_scale.data(), norm.obs_valid.data(), cc_omp.data(),
                                lag_omp.data(), energy_omp.data(), n_phases, n_trials, cc_rows,
                                maxlag);
    for (int t = 0; t < n_trials; ++t) {
        require(cc_omp[t] == 0.0 && lag_omp[t] == 0, "FP32 zero-obs must stay neutral");
        const double erel =
            std::fabs(energy_omp[t] - energy_f64[t]) / std::max(1e-300, std::fabs(energy_f64[t]));
        require(erel <= 1e-5, "FP32 zero-obs energy must remain valid");
    }
}

void test_fp32_simd_edge_cases() {
    constexpr int n_phases = 4;
    constexpr int n_trials = 17; // 16-trial SIMD block + 1-trial tail
    constexpr int maxlag = 1;
    constexpr int cc_rows = 2 * maxlag + 1;

    std::vector<float> mt(n_trials * 6, 0.0f);
    // Trial 0 is zero MT -> degenerate syn_norm2 <= 1e-12f inside the first SIMD block.
    for (int t = 1; t < n_trials; ++t)
        mt[static_cast<size_t>(t) * 6] = 1.0f;

    const float cc_vals[n_phases][cc_rows] = {
        {-0.9f, -0.5f, -0.7f}, // phase 0: all negative -> -0.5 at lag 0
        {0.5f, 0.5f, 0.4f},    // phase 1: exact tie -> 0.5 at lag -1
        {1.05f, 0.5f, 0.2f},   // phase 2: exceeds +1 -> clamp to +1.0 at lag -1
        {-1.05f, -1.2f, -1.1f} // phase 3: exceeds -1 -> clamp to -1.0 at lag -1
    };

    std::vector<float> cc(n_phases * cc_rows * 6, 0.0f);
    std::vector<float> synamp(n_phases * cc_rows * fm::XCORR_GRAM_SIZE, 0.0f);
    const double syn_scale[n_phases] = {1.0, 1.0, 1.0, 1.0};
    const uint8_t obs_valid[n_phases] = {1, 1, 1, 1};
    for (int p = 0; p < n_phases; ++p) {
        for (int k = 0; k < cc_rows; ++k) {
            cc[(static_cast<size_t>(p) * cc_rows + k) * 6] = cc_vals[p][k];
            synamp[(static_cast<size_t>(p) * cc_rows + k) * fm::XCORR_GRAM_SIZE] = 1.0f;
        }
    }

    const size_t out_count = static_cast<size_t>(n_phases) * n_trials;
    std::vector<double> cc_ref(out_count, -9.0);
    std::vector<int32_t> lag_ref(out_count, -99);
    std::vector<double> energy_ref(out_count, -9.0);
    for (int idx = 0; idx < static_cast<int>(out_count); ++idx) {
        fm::xcorr_work_item_f32(mt.data(), cc.data(), synamp.data(), syn_scale, obs_valid,
                                cc_ref.data(), lag_ref.data(), energy_ref.data(), n_phases,
                                n_trials, cc_rows, maxlag, idx);
    }

    std::vector<double> cc_omp(out_count, -9.0);
    std::vector<int32_t> lag_omp(out_count, -99);
    std::vector<double> energy_omp(out_count, -9.0);
    fm::launch_xcorr_openmp_f32(mt.data(), cc.data(), synamp.data(), syn_scale, obs_valid,
                                cc_omp.data(), lag_omp.data(), energy_omp.data(), n_phases,
                                n_trials, cc_rows, maxlag);

    const double expected_cc[n_phases] = {-0.5, 0.5, 1.0, -1.0};
    const int32_t expected_lag[n_phases] = {0, -1, -1, -1};
    for (int p = 0; p < n_phases; ++p) {
        for (int t = 0; t < n_trials; ++t) {
            const size_t i = static_cast<size_t>(p) * n_trials + t;
            require(cc_omp[i] == cc_ref[i], "FP32 SIMD edge cc_max != work item");
            require(lag_omp[i] == lag_ref[i], "FP32 SIMD edge best_lag != work item");
            require(energy_omp[i] == energy_ref[i], "FP32 SIMD edge energy != work item");
            if (t == 0) {
                require(cc_omp[i] == 0.0 && lag_omp[i] == 0,
                        "FP32 SIMD degenerate syn_norm2 must return neutral");
            } else {
                require(cc_omp[i] == expected_cc[p] && lag_omp[i] == expected_lag[p],
                        "FP32 SIMD edge case unexpected result");
            }
        }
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
    test_fp32_normalized_parity_and_range();
    test_fp32_simd_edge_cases();
    return 0;
}
