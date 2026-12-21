#include "backends/cuda_runtime.h"
#include "kernels/xcorr_kernel.h"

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

    std::cout << "xcorr_cuda_test: PASS" << std::endl;
    return 0;
}
