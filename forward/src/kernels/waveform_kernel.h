#ifndef WAVEFORM_KERNEL_H
#define WAVEFORM_KERNEL_H

#include <cfloat>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define FM_WAVEFORM_HOST_DEVICE __host__ __device__
#else
#define FM_WAVEFORM_HOST_DEVICE
#endif

namespace fm {

/// Compute half peak-to-peak amplitude and the sign of the earlier extremum.
/// Layouts (all row-major C-order):
///   mt             [n_trials × 6]
///   gf             [n_phases × n_samples × 6]
///   amp_scale_out  [n_phases × n_trials]
///   sign_scale_out [n_phases × n_trials]
FM_WAVEFORM_HOST_DEVICE inline void waveform_scale_work_item(const double *mt, const double *gf,
                                                             double *amp_scale_out,
                                                             int8_t *sign_scale_out, int n_phases,
                                                             int n_trials, int n_samples,
                                                             int index) {
    (void)n_phases;
    const int phase = index / n_trials;
    const int trial = index % n_trials;
    const size_t output_index =
        static_cast<size_t>(phase) * static_cast<size_t>(n_trials) + static_cast<size_t>(trial);
    if (n_samples <= 0) {
        amp_scale_out[output_index] = 0.0;
        sign_scale_out[output_index] = 0;
        return;
    }

    double m[6];
    const double *mt_trial = mt + static_cast<size_t>(trial) * 6;
    for (int c = 0; c < 6; ++c)
        m[c] = mt_trial[c];

    const double *gf_phase = gf + static_cast<size_t>(phase) * static_cast<size_t>(n_samples) * 6;
    double minimum = 0.0;
    double maximum = 0.0;
    int minimum_index = 0;
    int maximum_index = 0;
    for (int sample = 0; sample < n_samples; ++sample) {
        const double *g = gf_phase + static_cast<size_t>(sample) * 6;
        double value = 0.0;
        for (int component = 0; component < 6; ++component)
            value += g[component] * m[component];
        if (sample == 0 || value < minimum) {
            minimum = value;
            minimum_index = sample;
        }
        if (sample == 0 || value > maximum) {
            maximum = value;
            maximum_index = sample;
        }
    }

    amp_scale_out[output_index] = (maximum - minimum) / 2.0;
    const double signed_extreme = minimum_index <= maximum_index ? minimum : maximum;
    sign_scale_out[output_index] =
        signed_extreme > 0.0 ? int8_t {1} : (signed_extreme < 0.0 ? int8_t {-1} : int8_t {0});
}

/// Launch waveform scaling work items with OpenMP using 8-trial SIMD blocking.
inline void launch_waveform_openmp(const double *mt, const double *gf, double *amp_scale_out,
                                   int8_t *sign_scale_out, int n_phases, int n_trials,
                                   int n_samples) {
    if (n_phases <= 0 || n_trials <= 0)
        return;

    if (n_samples <= 0) {
        const size_t total = static_cast<size_t>(n_phases) * static_cast<size_t>(n_trials);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < total; ++i) {
            amp_scale_out[i] = 0.0;
            sign_scale_out[i] = 0;
        }
        return;
    }

    constexpr int BLOCK = 8;
    const int n_blocks = (n_trials + BLOCK - 1) / BLOCK;
    const int total_blocks = n_phases * n_blocks;

#pragma omp parallel for schedule(static)
    for (int work_block = 0; work_block < total_blocks; ++work_block) {
        const int phase = work_block / n_blocks;
        const int block = work_block % n_blocks;
        const int t0 = block * BLOCK;

        if (t0 + BLOCK > n_trials) {
            for (int trial = t0; trial < n_trials; ++trial) {
                waveform_scale_work_item(mt, gf, amp_scale_out, sign_scale_out, n_phases, n_trials,
                                         n_samples, phase * n_trials + trial);
            }
            continue;
        }

        double m[6][BLOCK];
        for (int b = 0; b < BLOCK; ++b) {
            const double *mt_b = mt + static_cast<size_t>(t0 + b) * 6;
            for (int c = 0; c < 6; ++c)
                m[c][b] = mt_b[c];
        }

        const double *gf_phase =
            gf + static_cast<size_t>(phase) * static_cast<size_t>(n_samples) * 6;
        double minimum[BLOCK] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double maximum[BLOCK] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        int minimum_index[BLOCK] = {0, 0, 0, 0, 0, 0, 0, 0};
        int maximum_index[BLOCK] = {0, 0, 0, 0, 0, 0, 0, 0};

        {
            const double *g = gf_phase;
            double value[BLOCK] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (int c = 0; c < 6; ++c) {
                const double gc = g[c];
                for (int b = 0; b < BLOCK; ++b)
                    value[b] += gc * m[c][b];
            }
            for (int b = 0; b < BLOCK; ++b) {
                minimum[b] = value[b];
                maximum[b] = value[b];
            }
        }

        for (int sample = 1; sample < n_samples; ++sample) {
            const double *g = gf_phase + static_cast<size_t>(sample) * 6;
            double value[BLOCK] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (int c = 0; c < 6; ++c) {
                const double gc = g[c];
                for (int b = 0; b < BLOCK; ++b)
                    value[b] += gc * m[c][b];
            }
            for (int b = 0; b < BLOCK; ++b) {
                if (value[b] < minimum[b]) {
                    minimum[b] = value[b];
                    minimum_index[b] = sample;
                }
                if (value[b] > maximum[b]) {
                    maximum[b] = value[b];
                    maximum_index[b] = sample;
                }
            }
        }

        const size_t row_base =
            static_cast<size_t>(phase) * static_cast<size_t>(n_trials) + static_cast<size_t>(t0);
        for (int b = 0; b < BLOCK; ++b) {
            amp_scale_out[row_base + static_cast<size_t>(b)] = (maximum[b] - minimum[b]) / 2.0;
            const double signed_extreme =
                minimum_index[b] <= maximum_index[b] ? minimum[b] : maximum[b];
            sign_scale_out[row_base + static_cast<size_t>(b)] =
                signed_extreme > 0.0 ? int8_t {1}
                                     : (signed_extreme < 0.0 ? int8_t {-1} : int8_t {0});
        }
    }
}

void launch_waveform_cuda(const double *mt, const double *gf, double *amp_scale_out,
                          int8_t *sign_scale_out, int n_phases, int n_trials, int n_samples);

/// Compute normalized FP32 half peak-to-peak amplitude and earlier-extremum sign.
FM_WAVEFORM_HOST_DEVICE inline void
waveform_scale_work_item_f32(const float *mt, const float *gf, const double *gf_scale,
                             double *amp_scale_out, int8_t *sign_scale_out, int n_phases,
                             int n_trials, int n_samples, int index) {
    (void)n_phases;
    const int phase = index / n_trials;
    const int trial = index % n_trials;
    const size_t output_index =
        static_cast<size_t>(phase) * static_cast<size_t>(n_trials) + static_cast<size_t>(trial);
    if (n_samples <= 0 || gf_scale[phase] <= 0.0) {
        amp_scale_out[output_index] = 0.0;
        sign_scale_out[output_index] = 0;
        return;
    }

    float m[6];
    const float *mt_trial = mt + static_cast<size_t>(trial) * 6;
    for (int c = 0; c < 6; ++c)
        m[c] = mt_trial[c];

    const float *gf_phase = gf + static_cast<size_t>(phase) * static_cast<size_t>(n_samples) * 6;
    float minimum = 0.0f;
    float maximum = 0.0f;
    int minimum_index = 0;
    int maximum_index = 0;
    for (int sample = 0; sample < n_samples; ++sample) {
        const float *g = gf_phase + static_cast<size_t>(sample) * 6;
        float value = 0.0f;
        for (int component = 0; component < 6; ++component)
            value += g[component] * m[component];
        if (sample == 0 || value < minimum) {
            minimum = value;
            minimum_index = sample;
        }
        if (sample == 0 || value > maximum) {
            maximum = value;
            maximum_index = sample;
        }
    }

    amp_scale_out[output_index] = static_cast<double>((maximum - minimum) * 0.5f) * gf_scale[phase];
    const float signed_extreme = minimum_index <= maximum_index ? minimum : maximum;
    sign_scale_out[output_index] =
        signed_extreme > 0.0f ? int8_t {1} : (signed_extreme < 0.0f ? int8_t {-1} : int8_t {0});
}

/// Launch normalized FP32 waveform scaling with OpenMP using 16-trial SIMD blocking.
inline void launch_waveform_openmp_f32(const float *mt, const float *gf, const double *gf_scale,
                                       double *amp_scale_out, int8_t *sign_scale_out, int n_phases,
                                       int n_trials, int n_samples) {
    if (n_phases <= 0 || n_trials <= 0)
        return;

    if (n_samples <= 0) {
        const size_t total = static_cast<size_t>(n_phases) * static_cast<size_t>(n_trials);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < total; ++i) {
            amp_scale_out[i] = 0.0;
            sign_scale_out[i] = 0;
        }
        return;
    }

    constexpr int BLOCK = 16;
    const int n_blocks = (n_trials + BLOCK - 1) / BLOCK;
    const int total_blocks = n_phases * n_blocks;

#pragma omp parallel for schedule(static)
    for (int work_block = 0; work_block < total_blocks; ++work_block) {
        const int phase = work_block / n_blocks;
        const int block = work_block % n_blocks;
        const int t0 = block * BLOCK;

        if (t0 + BLOCK > n_trials) {
            for (int trial = t0; trial < n_trials; ++trial) {
                waveform_scale_work_item_f32(mt, gf, gf_scale, amp_scale_out, sign_scale_out,
                                             n_phases, n_trials, n_samples,
                                             phase * n_trials + trial);
            }
            continue;
        }

        const size_t row_base =
            static_cast<size_t>(phase) * static_cast<size_t>(n_trials) + static_cast<size_t>(t0);
        const double scale = gf_scale[phase];
        if (scale <= 0.0) {
            for (int b = 0; b < BLOCK; ++b) {
                amp_scale_out[row_base + static_cast<size_t>(b)] = 0.0;
                sign_scale_out[row_base + static_cast<size_t>(b)] = 0;
            }
            continue;
        }

        alignas(64) float m[6][BLOCK];
        for (int b = 0; b < BLOCK; ++b) {
            const float *mt_b = mt + static_cast<size_t>(t0 + b) * 6;
            for (int c = 0; c < 6; ++c)
                m[c][b] = mt_b[c];
        }

        const float *gf_phase =
            gf + static_cast<size_t>(phase) * static_cast<size_t>(n_samples) * 6;
        alignas(64) float minimum[BLOCK];
        alignas(64) float maximum[BLOCK];
        alignas(64) int32_t minimum_index[BLOCK] = {};
        alignas(64) int32_t maximum_index[BLOCK] = {};

        {
            const float *g = gf_phase;
            alignas(64) float value[BLOCK] = {};
            for (int c = 0; c < 6; ++c) {
                const float gc = g[c];
#pragma omp simd
                for (int b = 0; b < BLOCK; ++b)
                    value[b] += gc * m[c][b];
            }
            for (int b = 0; b < BLOCK; ++b) {
                minimum[b] = value[b];
                maximum[b] = value[b];
            }
        }

        for (int sample = 1; sample < n_samples; ++sample) {
            const float *g = gf_phase + static_cast<size_t>(sample) * 6;
            alignas(64) float value[BLOCK] = {};
            for (int c = 0; c < 6; ++c) {
                const float gc = g[c];
#pragma omp simd
                for (int b = 0; b < BLOCK; ++b)
                    value[b] += gc * m[c][b];
            }
            const int32_t s32 = static_cast<int32_t>(sample);
#pragma omp simd
            for (int b = 0; b < BLOCK; ++b) {
                const int32_t lt_mask = value[b] < minimum[b] ? -1 : 0;
                minimum[b] = lt_mask ? value[b] : minimum[b];
                minimum_index[b] = (s32 & lt_mask) | (minimum_index[b] & ~lt_mask);
                const int32_t gt_mask = value[b] > maximum[b] ? -1 : 0;
                maximum[b] = gt_mask ? value[b] : maximum[b];
                maximum_index[b] = (s32 & gt_mask) | (maximum_index[b] & ~gt_mask);
            }
        }

        for (int b = 0; b < BLOCK; ++b) {
            amp_scale_out[row_base + static_cast<size_t>(b)] =
                static_cast<double>((maximum[b] - minimum[b]) * 0.5f) * scale;
            const float signed_extreme =
                minimum_index[b] <= maximum_index[b] ? minimum[b] : maximum[b];
            sign_scale_out[row_base + static_cast<size_t>(b)] =
                signed_extreme > 0.0f ? int8_t {1}
                                      : (signed_extreme < 0.0f ? int8_t {-1} : int8_t {0});
        }
    }
}

void launch_waveform_cuda_f32(const float *mt, const float *gf, const double *gf_scale,
                              double *amp_scale_out, int8_t *sign_scale_out, int n_phases,
                              int n_trials, int n_samples);

} // namespace fm

#undef FM_WAVEFORM_HOST_DEVICE

#endif // WAVEFORM_KERNEL_H
