#ifndef XCORR_KERNEL_H
#define XCORR_KERNEL_H

/// XCorr misfit kernel - time-domain cross-correlation.
///
/// Operates on precomputed CC(obs, GF[:,i]) and synamp data.
/// One parallel work-item per (phase × trial) combination.
///
/// Outputs (intermediate products, NOT final misfit):
///   cc_max[phase,trial]   = max_k cc_norm[k]               (Float64)
///   best_lag[phase,trial] = argmax_k cc_norm[k] - maxlag   (Int32, samples)
///   energy[phase,trial]   = mᵀ Gram[k=0] m                 (Float64, optional)
///
/// Misfit (cc_misfit) is derived in Julia assess: 1.0 - cc_max.
/// AbsShift is derived in Julia assess: best_lag * dt.
///
/// Data layout (all row-major C-order):
///   mt           [N_trials × 6]           mt[trial * 6 + comp]
///   cc_data      [N_phases × cc_pp × 6]   cc_data[(phase * cc_pp + lag) * 6 + comp]
///   synamp_data  [N_phases × cc_pp × 21]  synamp_data[(phase * cc_pp + lag) * 21 + coeff]
///   obs_norm2    [N_phases]               obs_norm2[phase]
///   cc_max_out   [N_phases × N_trials]    cc_max_out[phase * N_trials + trial]
///   best_lag_out [N_phases × N_trials]    best_lag_out[phase * N_trials + trial]
///   energy_out   [N_phases × N_trials]    optional center-lag synthetic energy
///
/// Verification invariant: mᵀ·synamp·m = ‖GF·m‖²  (Gram matrix identity)

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define FM_XCORR_HOST_DEVICE __host__ __device__
#else
#define FM_XCORR_HOST_DEVICE
#endif

namespace fm {

/// Number of unique upper-triangular entries in a symmetric 6×6 Gram matrix.
constexpr int XCORR_GRAM_SIZE = 21;

/// Evaluate one (phase, trial) XCorr work item on either host or device.
FM_XCORR_HOST_DEVICE inline void
xcorr_work_item(const double *mt,          // [N_trials × 6] row-major
                const double *cc_data,     // [N_phases × cc_pp × 6] row-major
                const double *synamp_data, // [N_phases × cc_pp × 21] row-major (upper triangle)
                const double *obs_norm2,   // [N_phases]
                double *cc_max_out,        // [N_phases × N_trials] row-major
                int32_t *best_lag_out,     // [N_phases × N_trials] row-major
                double *energy_out,        // optional [N_phases × N_trials] row-major
                int N_phases, int N_trials, int cc_pp, int maxlag, int idx) {
    (void)N_phases;
    const int phase = idx / N_trials;
    const int trial = idx % N_trials;

    // ── Load moment tensor (6-comp) for this trial ──
    double m[6];
    for (int c = 0; c < 6; ++c)
        m[c] = mt[static_cast<size_t>(trial) * 6 + c];

    // Precompute the 21 unique coefficients of mᵀAm once per work item.
    double quadratic_coeffs[XCORR_GRAM_SIZE];
    int coeff = 0;
    for (int i = 0; i < 6; ++i)
        for (int j = i; j < 6; ++j)
            quadratic_coeffs[coeff++] = (i == j ? 1.0 : 2.0) * m[i] * m[j];

    // ── cc_syn[k] = Σᵢ m[i] · CC[phase][k][i], track max + argmax ──
    const double *cc_phase = cc_data + static_cast<size_t>(phase) * static_cast<size_t>(cc_pp) * 6;
    const double *syn_phase =
        synamp_data + static_cast<size_t>(phase) * static_cast<size_t>(cc_pp) * XCORR_GRAM_SIZE;
    const size_t output_index =
        static_cast<size_t>(phase) * static_cast<size_t>(N_trials) + static_cast<size_t>(trial);

    if (energy_out != nullptr) {
        double energy = 0.0;
        const double *syn_zero = syn_phase + static_cast<size_t>(maxlag) * XCORR_GRAM_SIZE;
        for (int c = 0; c < XCORR_GRAM_SIZE; ++c)
            energy += quadratic_coeffs[c] * syn_zero[c];
        energy_out[output_index] = energy > 0.0 ? energy : 0.0;
    }

    // Guard: zero obs norm -> no correlation information, but energy remains valid.
    const double obs_n2 = obs_norm2[phase];
    if (obs_n2 <= 0.0) {
        cc_max_out[output_index] = 0.0;
        best_lag_out[output_index] = 0;
        return;
    }

    // Compare signed squared score inside lag scan to avoid per-lag sqrt.
    const double inv_obs_norm = 1.0 / ::sqrt(obs_n2);
    double best_score = 0.0;
    double best_cc_syn = 0.0;
    double best_syn_norm2 = 0.0;
    bool found_cc = false;
    int best_k = maxlag; // default zero-shift
    for (int k = 0; k < cc_pp; ++k) {
        const double *syn_k = syn_phase + static_cast<size_t>(k) * XCORR_GRAM_SIZE;
        double syn_norm2 = 0.0;
        for (int c = 0; c < XCORR_GRAM_SIZE; ++c)
            syn_norm2 += quadratic_coeffs[c] * syn_k[c];
        if (syn_norm2 <= 0.0)
            continue; // degenerate lag

        const double *cc_k = cc_phase + static_cast<size_t>(k) * 6;
        double cc_syn = 0.0;
        for (int i = 0; i < 6; ++i)
            cc_syn += m[i] * cc_k[i];

        const double scaled = cc_syn * inv_obs_norm;
        const double score = (scaled * ::fabs(scaled)) / syn_norm2;
        if (!found_cc || score > best_score) {
            best_score = score;
            best_cc_syn = cc_syn;
            best_syn_norm2 = syn_norm2;
            best_k = k;
            found_cc = true;
        }
    }

    cc_max_out[output_index] = found_cc ? best_cc_syn / ::sqrt(obs_n2 * best_syn_norm2) : 0.0;
    best_lag_out[output_index] = static_cast<int32_t>(best_k - maxlag);
}

/// Launch the XCorr work items with OpenMP using 8-trial SIMD blocking.
inline void launch_xcorr_openmp(const double *mt, const double *cc_data, const double *synamp_data,
                                const double *obs_norm2, double *cc_max_out, int32_t *best_lag_out,
                                double *energy_out, int N_phases, int N_trials, int cc_pp,
                                int maxlag) {
    if (N_phases <= 0 || N_trials <= 0)
        return;

    constexpr int BLOCK = 8;
    const int n_blocks = (N_trials + BLOCK - 1) / BLOCK;
    const int total_blocks = N_phases * n_blocks;

#pragma omp parallel for schedule(static)
    for (int work_block = 0; work_block < total_blocks; ++work_block) {
        const int phase = work_block / n_blocks;
        const int block = work_block % n_blocks;
        const int t0 = block * BLOCK;

        if (t0 + BLOCK > N_trials) {
            for (int trial = t0; trial < N_trials; ++trial) {
                xcorr_work_item(mt, cc_data, synamp_data, obs_norm2, cc_max_out, best_lag_out,
                                energy_out, N_phases, N_trials, cc_pp, maxlag,
                                phase * N_trials + trial);
            }
            continue;
        }

        double m[6][BLOCK];
        double q[XCORR_GRAM_SIZE][BLOCK];
        for (int b = 0; b < BLOCK; ++b) {
            const double *mt_b = mt + static_cast<size_t>(t0 + b) * 6;
            for (int c = 0; c < 6; ++c)
                m[c][b] = mt_b[c];
            int coeff = 0;
            for (int i = 0; i < 6; ++i)
                for (int j = i; j < 6; ++j)
                    q[coeff++][b] = (i == j ? 1.0 : 2.0) * m[i][b] * m[j][b];
        }

        const double *cc_phase =
            cc_data + static_cast<size_t>(phase) * static_cast<size_t>(cc_pp) * 6;
        const double *syn_phase =
            synamp_data + static_cast<size_t>(phase) * static_cast<size_t>(cc_pp) * XCORR_GRAM_SIZE;
        const size_t row_base =
            static_cast<size_t>(phase) * static_cast<size_t>(N_trials) + static_cast<size_t>(t0);

        if (energy_out != nullptr) {
            const double *syn_zero = syn_phase + static_cast<size_t>(maxlag) * XCORR_GRAM_SIZE;
            double energy[BLOCK] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (int c = 0; c < XCORR_GRAM_SIZE; ++c) {
                const double s = syn_zero[c];
                for (int b = 0; b < BLOCK; ++b)
                    energy[b] += q[c][b] * s;
            }
            for (int b = 0; b < BLOCK; ++b)
                energy_out[row_base + static_cast<size_t>(b)] = energy[b] > 0.0 ? energy[b] : 0.0;
        }

        const double obs_n2 = obs_norm2[phase];
        if (obs_n2 <= 0.0) {
            for (int b = 0; b < BLOCK; ++b) {
                cc_max_out[row_base + static_cast<size_t>(b)] = 0.0;
                best_lag_out[row_base + static_cast<size_t>(b)] = 0;
            }
            continue;
        }

        const double inv_obs_norm = 1.0 / ::sqrt(obs_n2);
        double best_score[BLOCK] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double best_cc_syn[BLOCK] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double best_syn_norm2[BLOCK] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        bool found_cc[BLOCK] = {false, false, false, false, false, false, false, false};
        int best_k[BLOCK] = {maxlag, maxlag, maxlag, maxlag, maxlag, maxlag, maxlag, maxlag};

        for (int k = 0; k < cc_pp; ++k) {
            const double *syn_k = syn_phase + static_cast<size_t>(k) * XCORR_GRAM_SIZE;
            double syn_norm2[BLOCK] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (int c = 0; c < XCORR_GRAM_SIZE; ++c) {
                const double s = syn_k[c];
                for (int b = 0; b < BLOCK; ++b)
                    syn_norm2[b] += q[c][b] * s;
            }

            const double *cc_k = cc_phase + static_cast<size_t>(k) * 6;
            double cc_syn[BLOCK] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (int i = 0; i < 6; ++i) {
                const double g = cc_k[i];
                for (int b = 0; b < BLOCK; ++b)
                    cc_syn[b] += m[i][b] * g;
            }

            for (int b = 0; b < BLOCK; ++b) {
                if (syn_norm2[b] <= 0.0)
                    continue;
                const double scaled = cc_syn[b] * inv_obs_norm;
                const double score = (scaled * ::fabs(scaled)) / syn_norm2[b];
                if (!found_cc[b] || score > best_score[b]) {
                    best_score[b] = score;
                    best_cc_syn[b] = cc_syn[b];
                    best_syn_norm2[b] = syn_norm2[b];
                    best_k[b] = k;
                    found_cc[b] = true;
                }
            }
        }

        for (int b = 0; b < BLOCK; ++b) {
            cc_max_out[row_base + static_cast<size_t>(b)] =
                found_cc[b] ? best_cc_syn[b] / ::sqrt(obs_n2 * best_syn_norm2[b]) : 0.0;
            best_lag_out[row_base + static_cast<size_t>(b)] =
                static_cast<int32_t>(best_k[b] - maxlag);
        }
    }
}

/// Launch XCorr work items on CUDA device buffers.
void launch_xcorr_cuda(const double *mt, const double *cc_data, const double *synamp_data,
                       const double *obs_norm2, double *cc_max_out, int32_t *best_lag_out,
                       double *energy_out, int n_phases, int n_trials, int cc_pp, int maxlag);

/// Minimum normalized synthetic energy threshold for FP32 lag evaluation.
constexpr float XCORR_F32_MIN_SYN_NORM2 = 1e-12f;

/// Evaluate one normalized FP32 (phase, trial) XCorr work item on host or device.
FM_XCORR_HOST_DEVICE inline void
xcorr_work_item_f32(const float *mt, const float *cc_data, const float *synamp_data,
                    const double *syn_scale, const uint8_t *obs_valid, double *cc_max_out,
                    int32_t *best_lag_out, double *energy_out, int N_phases, int N_trials,
                    int cc_pp, int maxlag, int idx) {
    (void)N_phases;
    const int phase = idx / N_trials;
    const int trial = idx % N_trials;

    float m[6];
    for (int c = 0; c < 6; ++c)
        m[c] = mt[static_cast<size_t>(trial) * 6 + c];

    float q[XCORR_GRAM_SIZE];
    int coeff = 0;
    for (int i = 0; i < 6; ++i)
        for (int j = i; j < 6; ++j)
            q[coeff++] = (i == j ? 1.0f : 2.0f) * m[i] * m[j];

    const float *cc_phase = cc_data + static_cast<size_t>(phase) * static_cast<size_t>(cc_pp) * 6;
    const float *syn_phase =
        synamp_data + static_cast<size_t>(phase) * static_cast<size_t>(cc_pp) * XCORR_GRAM_SIZE;
    const size_t output_index =
        static_cast<size_t>(phase) * static_cast<size_t>(N_trials) + static_cast<size_t>(trial);

    if (energy_out != nullptr) {
        float energy = 0.0f;
        const float *syn_zero = syn_phase + static_cast<size_t>(maxlag) * XCORR_GRAM_SIZE;
        for (int c = 0; c < XCORR_GRAM_SIZE; ++c)
            energy += q[c] * syn_zero[c];
        energy_out[output_index] =
            energy > 0.0f ? static_cast<double>(energy) * syn_scale[phase] : 0.0;
    }

    if (!obs_valid[phase]) {
        cc_max_out[output_index] = 0.0;
        best_lag_out[output_index] = 0;
        return;
    }

    float best_cc = 0.0f;
    bool found_cc = false;
    int best_k = maxlag;
    for (int k = 0; k < cc_pp; ++k) {
        const float *syn_k = syn_phase + static_cast<size_t>(k) * XCORR_GRAM_SIZE;
        float syn_norm2 = 0.0f;
        for (int c = 0; c < XCORR_GRAM_SIZE; ++c)
            syn_norm2 += q[c] * syn_k[c];
        if (syn_norm2 <= XCORR_F32_MIN_SYN_NORM2)
            continue;

        const float *cc_k = cc_phase + static_cast<size_t>(k) * 6;
        float cc_syn = 0.0f;
        for (int i = 0; i < 6; ++i)
            cc_syn += m[i] * cc_k[i];

#if defined(__CUDA_ARCH__)
        const float inv_syn_norm = ::rsqrtf(syn_norm2);
#else
        const float inv_syn_norm = 1.0f / ::sqrtf(syn_norm2);
#endif
        const float raw = cc_syn * inv_syn_norm;
        const float lo = raw > -1.0f ? raw : -1.0f;
        const float cc_norm = lo < 1.0f ? lo : 1.0f;
        if (!found_cc || cc_norm > best_cc) {
            best_cc = cc_norm;
            best_k = k;
            found_cc = true;
        }
    }

    cc_max_out[output_index] = found_cc ? static_cast<double>(best_cc) : 0.0;
    best_lag_out[output_index] = static_cast<int32_t>(best_k - maxlag);
}

/// Launch normalized FP32 XCorr work items with OpenMP using 16-trial SIMD blocking.
inline void launch_xcorr_openmp_f32(const float *mt, const float *cc_data, const float *synamp_data,
                                    const double *syn_scale, const uint8_t *obs_valid,
                                    double *cc_max_out, int32_t *best_lag_out, double *energy_out,
                                    int N_phases, int N_trials, int cc_pp, int maxlag) {
    if (N_phases <= 0 || N_trials <= 0)
        return;

    constexpr int BLOCK = 16;
    const int n_blocks = (N_trials + BLOCK - 1) / BLOCK;
    const int total_blocks = N_phases * n_blocks;

#pragma omp parallel for schedule(static)
    for (int work_block = 0; work_block < total_blocks; ++work_block) {
        const int phase = work_block / n_blocks;
        const int block = work_block % n_blocks;
        const int t0 = block * BLOCK;

        if (t0 + BLOCK > N_trials) {
            for (int trial = t0; trial < N_trials; ++trial) {
                xcorr_work_item_f32(mt, cc_data, synamp_data, syn_scale, obs_valid, cc_max_out,
                                    best_lag_out, energy_out, N_phases, N_trials, cc_pp, maxlag,
                                    phase * N_trials + trial);
            }
            continue;
        }

        alignas(64) float m[6][BLOCK];
        alignas(64) float q[XCORR_GRAM_SIZE][BLOCK];
        for (int b = 0; b < BLOCK; ++b) {
            const float *mt_b = mt + static_cast<size_t>(t0 + b) * 6;
            for (int c = 0; c < 6; ++c)
                m[c][b] = mt_b[c];
            int coeff = 0;
            for (int i = 0; i < 6; ++i)
                for (int j = i; j < 6; ++j)
                    q[coeff++][b] = (i == j ? 1.0f : 2.0f) * m[i][b] * m[j][b];
        }

        const float *cc_phase =
            cc_data + static_cast<size_t>(phase) * static_cast<size_t>(cc_pp) * 6;
        const float *syn_phase =
            synamp_data + static_cast<size_t>(phase) * static_cast<size_t>(cc_pp) * XCORR_GRAM_SIZE;
        const size_t row_base =
            static_cast<size_t>(phase) * static_cast<size_t>(N_trials) + static_cast<size_t>(t0);

        if (energy_out != nullptr) {
            const float *syn_zero = syn_phase + static_cast<size_t>(maxlag) * XCORR_GRAM_SIZE;
            alignas(64) float energy[BLOCK] = {};
            for (int c = 0; c < XCORR_GRAM_SIZE; ++c) {
                const float s = syn_zero[c];
#pragma omp simd
                for (int b = 0; b < BLOCK; ++b)
                    energy[b] += q[c][b] * s;
            }
            const double scale = syn_scale[phase];
            for (int b = 0; b < BLOCK; ++b)
                energy_out[row_base + static_cast<size_t>(b)] =
                    energy[b] > 0.0f ? static_cast<double>(energy[b]) * scale : 0.0;
        }

        if (!obs_valid[phase]) {
            for (int b = 0; b < BLOCK; ++b) {
                cc_max_out[row_base + static_cast<size_t>(b)] = 0.0;
                best_lag_out[row_base + static_cast<size_t>(b)] = 0;
            }
            continue;
        }

        alignas(64) float best_cc[BLOCK];
        alignas(64) int32_t best_k[BLOCK];
        for (int b = 0; b < BLOCK; ++b) {
            best_cc[b] = -2.0f;
            best_k[b] = maxlag;
        }

        for (int k = 0; k < cc_pp; ++k) {
            const float *syn_k = syn_phase + static_cast<size_t>(k) * XCORR_GRAM_SIZE;
            alignas(64) float syn_norm2[BLOCK] = {};
            for (int c = 0; c < XCORR_GRAM_SIZE; ++c) {
                const float s = syn_k[c];
#pragma omp simd
                for (int b = 0; b < BLOCK; ++b)
                    syn_norm2[b] += q[c][b] * s;
            }

            const float *cc_k = cc_phase + static_cast<size_t>(k) * 6;
            alignas(64) float cc_syn[BLOCK] = {};
            for (int i = 0; i < 6; ++i) {
                const float g = cc_k[i];
#pragma omp simd
                for (int b = 0; b < BLOCK; ++b)
                    cc_syn[b] += m[i][b] * g;
            }

            alignas(64) float safe_syn[BLOCK];
            alignas(64) float inv_syn[BLOCK];
            alignas(64) float cc_norm[BLOCK];
#pragma omp simd
            for (int b = 0; b < BLOCK; ++b)
                safe_syn[b] = syn_norm2[b] > XCORR_F32_MIN_SYN_NORM2 ? syn_norm2[b] : 1.0f;
#pragma omp simd
            for (int b = 0; b < BLOCK; ++b)
                inv_syn[b] = 1.0f / ::sqrtf(safe_syn[b]);
#pragma omp simd
            for (int b = 0; b < BLOCK; ++b) {
                const float raw = cc_syn[b] * inv_syn[b];
                const float lo = raw > -1.0f ? raw : -1.0f;
                const float hi = lo < 1.0f ? lo : 1.0f;
                cc_norm[b] = syn_norm2[b] > XCORR_F32_MIN_SYN_NORM2 ? hi : -2.0f;
            }
            const int32_t k32 = static_cast<int32_t>(k);
#pragma omp simd
            for (int b = 0; b < BLOCK; ++b) {
                const int32_t mask = cc_norm[b] > best_cc[b] ? -1 : 0;
                best_cc[b] = mask ? cc_norm[b] : best_cc[b];
                best_k[b] = (k32 & mask) | (best_k[b] & ~mask);
            }
        }

        for (int b = 0; b < BLOCK; ++b) {
            cc_max_out[row_base + static_cast<size_t>(b)] =
                best_cc[b] >= -1.0f ? static_cast<double>(best_cc[b]) : 0.0;
            best_lag_out[row_base + static_cast<size_t>(b)] =
                static_cast<int32_t>(best_k[b] - maxlag);
        }
    }
}

/// Launch normalized FP32 XCorr work items on CUDA device buffers.
void launch_xcorr_cuda_f32(const float *mt, const float *cc_data, const float *synamp_data,
                           const double *syn_scale, const uint8_t *obs_valid, double *cc_max_out,
                           int32_t *best_lag_out, double *energy_out, int n_phases, int n_trials,
                           int cc_pp, int maxlag);

} // namespace fm

#undef FM_XCORR_HOST_DEVICE

#endif // XCORR_KERNEL_H
