#ifndef FP32_NORM_H
#define FP32_NORM_H

#include "kernels/xcorr_kernel.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace fm {

/// Reusable host-side normalized FP32 buffers and FP64 per-phase scale factors.
struct NormalizedComboFP32 {
    std::vector<float> cc;          // [n_phases × cc_rows × 6] row-major
    std::vector<float> synamp;      // [n_phases × cc_rows × 21] row-major
    std::vector<float> gf;          // [n_phases × n_samples × 6] row-major (optional)
    std::vector<double> syn_scale;  // [n_phases]
    std::vector<double> gf_scale;   // [n_phases]
    std::vector<uint8_t> obs_valid; // [n_phases]
};

/// Convert row-major [n_trials × 6] FP64 moment tensors to FP32.
inline void pack_mt_fp32(const double *mt, size_t n_trials, std::vector<float> &mt_f32) {
    const size_t count = n_trials * 6;
    mt_f32.resize(count);
    if (n_trials >= 4096) {
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < count; ++i)
            mt_f32[i] = static_cast<float>(mt[i]);
    } else {
        for (size_t i = 0; i < count; ++i)
            mt_f32[i] = static_cast<float>(mt[i]);
    }
}

/// Normalize one combo's FP64 reductions (and optional GF) into O(1) FP32 arrays per phase.
inline void normalize_combo_fp32(const double *cc, const double *synamp, const double *obs_norm2,
                                 const double *gf, size_t n_phases, size_t cc_rows,
                                 size_t n_samples, NormalizedComboFP32 &out) {
    const size_t cc_stride = cc_rows * 6;
    const size_t syn_stride = cc_rows * static_cast<size_t>(XCORR_GRAM_SIZE);
    out.cc.resize(n_phases * cc_stride);
    out.synamp.resize(n_phases * syn_stride);
    out.syn_scale.resize(n_phases);
    out.obs_valid.resize(n_phases);

    const bool has_gf = (gf != nullptr && n_samples > 0);
    const size_t gf_stride = n_samples * 6;
    if (has_gf) {
        out.gf.resize(n_phases * gf_stride);
        out.gf_scale.resize(n_phases);
    }

    for (size_t p = 0; p < n_phases; ++p) {
        const double *syn_src = synamp + p * syn_stride;
        float *syn_dst = out.synamp.data() + p * syn_stride;
        const double *cc_src = cc + p * cc_stride;
        float *cc_dst = out.cc.data() + p * cc_stride;

        double syn_scale = 0.0;
        for (size_t i = 0; i < syn_stride; ++i)
            syn_scale = std::max(syn_scale, std::fabs(syn_src[i]));
        out.syn_scale[p] = syn_scale;

        if (syn_scale <= 0.0) {
            std::fill_n(syn_dst, syn_stride, 0.0f);
            std::fill_n(cc_dst, cc_stride, 0.0f);
            out.obs_valid[p] = 0;
        } else {
            const double inv_syn = 1.0 / syn_scale;
            for (size_t i = 0; i < syn_stride; ++i)
                syn_dst[i] = static_cast<float>(syn_src[i] * inv_syn);

            if (obs_norm2[p] > 0.0) {
                out.obs_valid[p] = 1;
                const double inv_cc =
                    (1.0 / std::sqrt(obs_norm2[p])) * (1.0 / std::sqrt(syn_scale));
                for (size_t i = 0; i < cc_stride; ++i)
                    cc_dst[i] = static_cast<float>(cc_src[i] * inv_cc);
            } else {
                out.obs_valid[p] = 0;
                std::fill_n(cc_dst, cc_stride, 0.0f);
            }
        }

        if (has_gf) {
            const double *gf_src = gf + p * gf_stride;
            float *gf_dst = out.gf.data() + p * gf_stride;
            double gf_scale = 0.0;
            for (size_t i = 0; i < gf_stride; ++i)
                gf_scale = std::max(gf_scale, std::fabs(gf_src[i]));
            out.gf_scale[p] = gf_scale;
            if (gf_scale > 0.0) {
                const double inv_gf = 1.0 / gf_scale;
                for (size_t i = 0; i < gf_stride; ++i)
                    gf_dst[i] = static_cast<float>(gf_src[i] * inv_gf);
            } else {
                std::fill_n(gf_dst, gf_stride, 0.0f);
            }
        }
    }
}

} // namespace fm

#endif // FP32_NORM_H
