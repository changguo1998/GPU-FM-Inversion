#include "kernels/waveform_kernel.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <stdexcept>
#include <string>

namespace fm {
namespace {

constexpr int WAVEFORM_F32_THREADS = 128;
constexpr int WAVEFORM_F32_TILE_SAMPLES = 64;

__global__ void waveform_kernel_f32(const float *__restrict__ mt, const float *__restrict__ gf,
                                    const double *__restrict__ gf_scale, double *amp_scale_out,
                                    int8_t *sign_scale_out, int n_phases, int n_trials,
                                    int n_samples) {
    __shared__ float sh_gf[WAVEFORM_F32_TILE_SAMPLES * 6];

    const int trial = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = trial < n_trials;

    float m[6];
    if (active) {
        const float *mt_t = mt + static_cast<size_t>(trial) * 6;
#pragma unroll
        for (int c = 0; c < 6; ++c)
            m[c] = mt_t[c];
    }

    for (int phase = blockIdx.y; phase < n_phases; phase += gridDim.y) {
        const size_t output_index =
            static_cast<size_t>(phase) * static_cast<size_t>(n_trials) + static_cast<size_t>(trial);
        const double scale = gf_scale[phase];
        if (n_samples <= 0 || scale <= 0.0) {
            if (active) {
                amp_scale_out[output_index] = 0.0;
                sign_scale_out[output_index] = 0;
            }
            continue;
        }

        const float *gf_phase =
            gf + static_cast<size_t>(phase) * static_cast<size_t>(n_samples) * 6;
        float minimum = FLT_MAX;
        float maximum = -FLT_MAX;
        int minimum_index = 0;
        int maximum_index = 0;

        for (int tile_s = 0; tile_s < n_samples; tile_s += WAVEFORM_F32_TILE_SAMPLES) {
            const int tile_len = min(WAVEFORM_F32_TILE_SAMPLES, n_samples - tile_s);
            const int gf_elems = tile_len * 6;
            const float *gf_src = gf_phase + static_cast<size_t>(tile_s) * 6;

            for (int idx = threadIdx.x; idx < gf_elems; idx += WAVEFORM_F32_THREADS)
                sh_gf[idx] = gf_src[idx];
            __syncthreads();

            if (active) {
                for (int ls = 0; ls < tile_len; ++ls) {
                    const float *g = sh_gf + ls * 6;
                    float value = 0.0f;
#pragma unroll
                    for (int c = 0; c < 6; ++c)
                        value = fmaf(g[c], m[c], value);
                    const int sample = tile_s + ls;
                    if (value < minimum) {
                        minimum = value;
                        minimum_index = sample;
                    }
                    if (value > maximum) {
                        maximum = value;
                        maximum_index = sample;
                    }
                }
            }
            __syncthreads();
        }

        if (active) {
            amp_scale_out[output_index] = static_cast<double>((maximum - minimum) * 0.5f) * scale;
            const float signed_extreme = minimum_index <= maximum_index ? minimum : maximum;
            sign_scale_out[output_index] = signed_extreme > 0.0f
                                               ? int8_t {1}
                                               : (signed_extreme < 0.0f ? int8_t {-1} : int8_t {0});
        }
    }
}

} // namespace

void launch_waveform_cuda_f32(const float *mt, const float *gf, const double *gf_scale,
                              double *amp_scale_out, int8_t *sign_scale_out, int n_phases,
                              int n_trials, int n_samples) {
    if (n_phases <= 0 || n_trials <= 0)
        return;

    const dim3 block(WAVEFORM_F32_THREADS);
    const dim3 grid((n_trials + WAVEFORM_F32_THREADS - 1) / WAVEFORM_F32_THREADS,
                    std::min(n_phases, 65535));
    waveform_kernel_f32<<<grid, block>>>(mt, gf, gf_scale, amp_scale_out, sign_scale_out, n_phases,
                                         n_trials, n_samples);
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("CUDA FP32 waveform launch failed: ") +
                                 cudaGetErrorString(error));
}

} // namespace fm
