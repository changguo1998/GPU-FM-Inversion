#include "kernels/xcorr_kernel.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace fm {
namespace {

constexpr int XCORR_F32_THREADS = 128;
constexpr int XCORR_F32_TILE_LAGS = 32;

__global__ void xcorr_kernel_f32(const float *__restrict__ mt, const float *__restrict__ cc_data,
                                 const float *__restrict__ synamp_data,
                                 const double *__restrict__ syn_scale,
                                 const uint8_t *__restrict__ obs_valid, double *cc_max_out,
                                 int32_t *best_lag_out, double *energy_out, int n_phases,
                                 int n_trials, int cc_pp, int maxlag) {
    __shared__ float sh_syn[XCORR_F32_TILE_LAGS * XCORR_GRAM_SIZE];
    __shared__ float sh_cc[XCORR_F32_TILE_LAGS * 6];

    const int trial = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = trial < n_trials;

    float m[6];
    float q[XCORR_GRAM_SIZE];
    if (active) {
        const float *mt_t = mt + static_cast<size_t>(trial) * 6;
#pragma unroll
        for (int c = 0; c < 6; ++c)
            m[c] = mt_t[c];
        int coeff = 0;
#pragma unroll
        for (int i = 0; i < 6; ++i) {
#pragma unroll
            for (int j = i; j < 6; ++j)
                q[coeff++] = (i == j ? 1.0f : 2.0f) * m[i] * m[j];
        }
    }

    for (int phase = blockIdx.y; phase < n_phases; phase += gridDim.y) {
        const size_t output_index =
            static_cast<size_t>(phase) * static_cast<size_t>(n_trials) + static_cast<size_t>(trial);
        const float *cc_phase =
            cc_data + static_cast<size_t>(phase) * static_cast<size_t>(cc_pp) * 6;
        const float *syn_phase =
            synamp_data + static_cast<size_t>(phase) * static_cast<size_t>(cc_pp) * XCORR_GRAM_SIZE;

        if (active && energy_out != nullptr) {
            const float *syn_zero = syn_phase + static_cast<size_t>(maxlag) * XCORR_GRAM_SIZE;
            float energy = 0.0f;
#pragma unroll
            for (int c = 0; c < XCORR_GRAM_SIZE; ++c)
                energy = fmaf(q[c], syn_zero[c], energy);
            energy_out[output_index] =
                energy > 0.0f ? static_cast<double>(energy) * syn_scale[phase] : 0.0;
        }

        if (!obs_valid[phase]) {
            if (active) {
                cc_max_out[output_index] = 0.0;
                best_lag_out[output_index] = 0;
            }
            continue;
        }

        float best_cc = 0.0f;
        bool found_cc = false;
        int best_k = maxlag;

        for (int tile_k = 0; tile_k < cc_pp; tile_k += XCORR_F32_TILE_LAGS) {
            const int tile_len = min(XCORR_F32_TILE_LAGS, cc_pp - tile_k);
            const int syn_elems = tile_len * XCORR_GRAM_SIZE;
            const int cc_elems = tile_len * 6;
            const float *syn_src = syn_phase + static_cast<size_t>(tile_k) * XCORR_GRAM_SIZE;
            const float *cc_src = cc_phase + static_cast<size_t>(tile_k) * 6;

            for (int idx = threadIdx.x; idx < syn_elems; idx += XCORR_F32_THREADS)
                sh_syn[idx] = syn_src[idx];
            for (int idx = threadIdx.x; idx < cc_elems; idx += XCORR_F32_THREADS)
                sh_cc[idx] = cc_src[idx];
            __syncthreads();

            if (active) {
                for (int lk = 0; lk < tile_len; ++lk) {
                    const float *syn_k = sh_syn + lk * XCORR_GRAM_SIZE;
                    float syn_norm2 = 0.0f;
#pragma unroll
                    for (int c = 0; c < XCORR_GRAM_SIZE; ++c)
                        syn_norm2 = fmaf(q[c], syn_k[c], syn_norm2);
                    if (syn_norm2 <= XCORR_F32_MIN_SYN_NORM2)
                        continue;

                    const float *cc_k = sh_cc + lk * 6;
                    float cc_syn = 0.0f;
#pragma unroll
                    for (int i = 0; i < 6; ++i)
                        cc_syn = fmaf(m[i], cc_k[i], cc_syn);

                    const float cc_norm = fminf(1.0f, fmaxf(-1.0f, cc_syn * rsqrtf(syn_norm2)));
                    if (!found_cc || cc_norm > best_cc) {
                        best_cc = cc_norm;
                        best_k = tile_k + lk;
                        found_cc = true;
                    }
                }
            }
            __syncthreads();
        }

        if (active) {
            cc_max_out[output_index] = found_cc ? static_cast<double>(best_cc) : 0.0;
            best_lag_out[output_index] = static_cast<int32_t>(best_k - maxlag);
        }
    }
}

} // namespace

void launch_xcorr_cuda_f32(const float *mt, const float *cc_data, const float *synamp_data,
                           const double *syn_scale, const uint8_t *obs_valid, double *cc_max_out,
                           int32_t *best_lag_out, double *energy_out, int n_phases, int n_trials,
                           int cc_pp, int maxlag) {
    if (n_phases <= 0 || n_trials <= 0)
        return;

    const dim3 block(XCORR_F32_THREADS);
    const dim3 grid((n_trials + XCORR_F32_THREADS - 1) / XCORR_F32_THREADS,
                    std::min(n_phases, 65535));
    xcorr_kernel_f32<<<grid, block>>>(mt, cc_data, synamp_data, syn_scale, obs_valid, cc_max_out,
                                      best_lag_out, energy_out, n_phases, n_trials, cc_pp, maxlag);
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("CUDA FP32 XCorr launch failed: ") +
                                 cudaGetErrorString(error));
}

} // namespace fm
