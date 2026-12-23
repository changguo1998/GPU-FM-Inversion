#include "data_cache.h"
#include "hdf5_io.h"
#include "kernels/xcorr_kernel.h"
#include "validation.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace fm {

int gaussian_stf_halfwidth(double sigma, double dt) {
    if (!std::isfinite(sigma) || sigma < 0.0)
        throw std::runtime_error("STF sigma must be finite and non-negative");
    if (!std::isfinite(dt) || dt <= 0.0)
        throw std::runtime_error("STF dt must be finite and positive");
    if (sigma <= 0.0)
        return 0;
    return static_cast<int>(std::rint(3.0 * sigma / dt));
}

void convolve_gaussian_stf_padded(const double *gf_pad, int n_phases, int n_out, int stf_pad,
                                  double sigma, double dt, double *gf_out) {
    if (n_phases < 0 || n_out < 0 || stf_pad < 0)
        throw std::runtime_error("convolve_gaussian_stf_padded: negative dimension");
    if (n_phases == 0 || n_out == 0)
        return;

    const int n_pad = n_out + 2 * stf_pad;
    const int nh = gaussian_stf_halfwidth(sigma, dt);
    if (nh > stf_pad) {
        throw std::runtime_error("convolve_gaussian_stf_padded: half-width " + std::to_string(nh) +
                                 " exceeds database stf_pad " + std::to_string(stf_pad));
    }

    if (sigma <= 0.0 || nh == 0) {
#pragma omp parallel for schedule(static)
        for (int p = 0; p < n_phases; ++p) {
            const double *src = gf_pad + (static_cast<size_t>(p) * n_pad + stf_pad) * 6;
            double *dst = gf_out + static_cast<size_t>(p) * n_out * 6;
            std::copy_n(src, static_cast<size_t>(n_out) * 6, dst);
        }
        return;
    }

    const int klen = 2 * nh + 1;
    std::vector<double> kernel(static_cast<size_t>(klen));
    const double inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    double ksum = 0.0;
    for (int k = 0; k < klen; ++k) {
        const double t = static_cast<double>(k - nh) * dt;
        const double w = std::exp(-(t * t) * inv_2s2);
        kernel[static_cast<size_t>(k)] = w;
        ksum += w;
    }
    const double inv_sum = 1.0 / ksum;
    for (double &w : kernel)
        w *= inv_sum;

#pragma omp parallel for schedule(static)
    for (int p = 0; p < n_phases; ++p) {
        const double *src_phase = gf_pad + static_cast<size_t>(p) * n_pad * 6;
        double *dst_phase = gf_out + static_cast<size_t>(p) * n_out * 6;
        for (int t = 0; t < n_out; ++t) {
            const int center = t + stf_pad;
            double acc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (int j = -nh; j <= nh; ++j) {
                const double w = kernel[static_cast<size_t>(j + nh)];
                const double *g = src_phase + static_cast<size_t>(center + j) * 6;
                for (int c = 0; c < 6; ++c)
                    acc[c] += g[c] * w;
            }
            double *dst = dst_phase + static_cast<size_t>(t) * 6;
            for (int c = 0; c < 6; ++c)
                dst[c] = acc[c];
        }
    }
}

} // namespace fm

// ─ DataCache construction / destruction ─

DataCache::DataCache(std::string group_key, std::vector<int> maxlag_by_band, double dt,
                     std::vector<double> durations, bool retain_waveforms)
    : group_key_(std::move(group_key)), maxlag_by_band_(std::move(maxlag_by_band)), dt_(dt),
      durations_(std::move(durations)), retain_waveforms_(retain_waveforms) {
    if (group_key_.empty())
        throw std::runtime_error("DataCache: group key must not be empty");
    if (maxlag_by_band_.empty())
        throw std::runtime_error("DataCache: maxlag_by_band must not be empty for " + group_key_);
    for (int lag : maxlag_by_band_) {
        if (lag <= 0)
            throw std::runtime_error("DataCache: maxlag must be positive for " + group_key_);
    }
    if (!std::isfinite(dt_) || dt_ <= 0.0)
        throw std::runtime_error("DataCache: dt must be finite and positive for " + group_key_);
    if (durations_.empty())
        throw std::runtime_error("DataCache: durations must not be empty for " + group_key_);
}

DataCache::~DataCache() {
    release_all();
}

int DataCache::local_band(int freq_idx) const {
    if (freq_idx < 1)
        throw std::runtime_error("DataCache: invalid freq_idx " + std::to_string(freq_idx));
    if (maxlag_by_band_.size() == 1)
        return 1;
    if (static_cast<size_t>(freq_idx) > maxlag_by_band_.size())
        throw std::runtime_error("DataCache: freq_idx " + std::to_string(freq_idx) +
                                 " out of range for group " + group_key_);
    return freq_idx;
}

// ─ prepare: cache obs per local band, validate stf_pad & GF shapes ─

void DataCache::prepare(const std::string &database_path, const std::vector<CacheKey> &combos) {
    release_all();
    if (combos.empty())
        throw std::runtime_error("DataCache: no (freq, location, duration) combos in plan");

    auto h5 = std::make_unique<Hdf5Handle>();
    h5->open(database_path.c_str(), H5F_ACC_RDONLY);

    try {
        const std::string ids_path = "/" + group_key_ + "/channel_id";
        if (!h5->group_exists(ids_path.c_str()))
            throw std::runtime_error("DataCache: missing " + ids_path);
        const std::vector<std::string> ids = h5->read_string_1d(ids_path.c_str());
        const size_t n_ph = ids.size();
        if (n_ph == 0)
            throw std::runtime_error("DataCache: group " + group_key_ + " has no XCorr entries");

        const std::string station_path = "/" + group_key_ + "/station_idx";
        if (!h5->group_exists(station_path.c_str()))
            throw std::runtime_error("DataCache: missing " + station_path);
        if (h5->read_int_1d(station_path.c_str()).size() != n_ph)
            throw std::runtime_error("DataCache: station_idx length does not match phase count");

        const std::string pad_path = "/" + group_key_ + "/stf_pad";
        if (!h5->group_exists(pad_path.c_str()))
            throw std::runtime_error("DataCache: missing " + pad_path);
        stf_pad_ = h5->read_int_scalar(pad_path.c_str());
        if (stf_pad_ < 0)
            throw std::runtime_error("DataCache: negative stf_pad in " + pad_path);

        n_phases_ = static_cast<int>(n_ph);

        // Validate STF half-width for every active duration_idx in combos.
        std::unordered_set<int> seen_durations;
        for (const auto &[freq_idx, location_idx, duration_idx] : combos) {
            (void)freq_idx;
            (void)location_idx;
            if (!seen_durations.insert(duration_idx).second)
                continue;
            if (duration_idx < 1 || static_cast<size_t>(duration_idx) > durations_.size()) {
                throw std::runtime_error("DataCache: duration_idx " + std::to_string(duration_idx) +
                                         " out of range");
            }
            const double sigma = durations_[static_cast<size_t>(duration_idx - 1)];
            const int nh = fm::gaussian_stf_halfwidth(sigma, dt_);
            if (nh > stf_pad_) {
                throw std::runtime_error("DataCache: duration " + std::to_string(sigma) +
                                         " s requires stf_pad >= " + std::to_string(nh) + ", got " +
                                         std::to_string(stf_pad_) + " for " + group_key_);
            }
        }

        // Load and validate observed waveforms once per unique local band index.
        std::unordered_set<int> seen_freqs;
        for (const auto &[freq_idx, location_idx, duration_idx] : combos) {
            (void)location_idx;
            (void)duration_idx;
            const int local_f = local_band(freq_idx);
            if (!seen_freqs.insert(local_f).second)
                continue;

            const std::string freq_str = std::to_string(local_f);
            const std::string obs_path = "/" + group_key_ + "/obs/" + freq_str + "/obs";
            if (!h5->group_exists(obs_path.c_str()))
                throw std::runtime_error("DataCache: missing " + obs_path);
            int n_obs = 0;
            int n_ph_obs = 0;
            const std::vector<double> obs_mod =
                h5->read_double_2d(obs_path.c_str(), n_obs, n_ph_obs);
            if (n_obs <= 0 || n_ph_obs != n_phases_)
                throw std::runtime_error("DataCache: invalid shape for " + obs_path);

            FreqObsCache obs_entry;
            obs_entry.window_length = n_obs;
            obs_entry.obs.resize(
                fm::checked_mul(n_ph, static_cast<size_t>(n_obs), "XCorr observation cache"));
            obs_entry.obs_norm2.resize(n_ph, 0.0);

            // Transpose HDF5 [n_obs, n_phases] -> phase-major [n_phases, n_obs].
            for (int j = 0; j < n_phases_; ++j) {
                double *dst = obs_entry.obs.data() + static_cast<size_t>(j) * n_obs;
                for (int t = 0; t < n_obs; ++t)
                    dst[t] = obs_mod[static_cast<size_t>(t) * n_phases_ + j];
            }

            fm::validate_finite(obs_entry.obs.data(), obs_entry.obs.size(), "XCorr observation");
            for (int ph = 0; ph < n_phases_; ++ph) {
                const double *obs_ph = obs_entry.obs.data() + static_cast<size_t>(ph) * n_obs;
                double norm2 = 0.0;
                for (int t = 0; t < n_obs; ++t)
                    norm2 += obs_ph[t] * obs_ph[t];
                obs_entry.obs_norm2[static_cast<size_t>(ph)] = norm2;
            }
            fm::validate_finite(obs_entry.obs_norm2.data(), obs_entry.obs_norm2.size(),
                                "XCorr obs_norm2");

            const int band_maxlag = maxlag_by_band_[static_cast<size_t>(local_f - 1)];
            const int eff_maxlag = std::min(band_maxlag, (n_obs - 1) / 2);
            const size_t cc_rows = static_cast<size_t>(2 * eff_maxlag + 1);
            max_eff_maxlag_ = std::max(max_eff_maxlag_, eff_maxlag);
            max_cc_rows_ = std::max(max_cc_rows_, cc_rows);
            max_samples_ = std::max(max_samples_, static_cast<size_t>(n_obs));

            obs_cache_.emplace(local_f, std::move(obs_entry));
        }

        // Metadata-only preflight for every unique (local_f, location_idx) padded GF.
        std::unordered_set<int64_t> seen_gf;
        for (const auto &[freq_idx, location_idx, duration_idx] : combos) {
            (void)duration_idx;
            const int local_f = local_band(freq_idx);
            const int64_t pair_key =
                (static_cast<int64_t>(location_idx) << 32) | static_cast<uint32_t>(local_f);
            if (!seen_gf.insert(pair_key).second)
                continue;
            const int expected_gf_len = obs_cache_.at(local_f).window_length + 2 * stf_pad_;
            const std::string gf_path = "/" + group_key_ + "/gf/" + std::to_string(location_idx) +
                                        "/" + std::to_string(local_f) + "/gf";
            if (!h5->group_exists(gf_path.c_str()))
                throw std::runtime_error("DataCache: missing " + gf_path);
            int n_gf = 0;
            int n_comp = 0;
            int n_ph_gf = 0;
            h5->get_dataset_3d_dims(gf_path.c_str(), n_gf, n_comp, n_ph_gf);
            if (n_gf != expected_gf_len || n_comp != 6 || n_ph_gf != n_phases_)
                throw std::runtime_error("DataCache: invalid shape for " + gf_path);
        }
    } catch (...) {
        h5->close();
        obs_cache_.clear();
        max_eff_maxlag_ = 0;
        max_cc_rows_ = 0;
        max_samples_ = 0;
        stf_pad_ = 0;
        throw;
    }

    h5_ = std::move(h5);
}

// ─ load_combo: reuse padded GF across durations, convolve STF, compute O(N + maxlag) reductions ─

const CacheEntry &DataCache::load_combo(int freq_idx, int location_idx, int duration_idx) {
    if (!h5_)
        throw std::runtime_error("DataCache: prepare() must be called before load_combo()");

    const int local_f = local_band(freq_idx);
    if (current_entry_.valid() && current_entry_.freq_idx == local_f &&
        current_entry_.location_idx == location_idx && current_entry_.duration_idx == duration_idx)
        return current_entry_;

    const auto obs_it = obs_cache_.find(local_f);
    if (obs_it == obs_cache_.end())
        throw std::runtime_error("DataCache: local band " + std::to_string(local_f) +
                                 " not prepared for " + group_key_);

    const FreqObsCache &obs_entry = obs_it->second;
    const int N = obs_entry.window_length;
    const int n_pad = N + 2 * stf_pad_;
    const int n_ph = n_phases_;

    // Read & transpose padded GF only when (local_f, location_idx) changes.
    if (raw_gf_freq_ != local_f || raw_gf_loc_ != location_idx) {
        const std::string gf_path = "/" + group_key_ + "/gf/" + std::to_string(location_idx) + "/" +
                                    std::to_string(local_f) + "/gf";
        if (!h5_->group_exists(gf_path.c_str()))
            throw std::runtime_error("DataCache: missing " + gf_path);

        int n_gf = 0;
        int n_comp = 0;
        int n_ph_gf = 0;
        const std::vector<double> gf_mod =
            h5_->read_double_3d(gf_path.c_str(), n_gf, n_comp, n_ph_gf);
        if (n_gf != n_pad || n_comp != 6 || n_ph_gf != n_ph)
            throw std::runtime_error("DataCache: invalid shape for " + gf_path);

        const size_t pad_total = fm::checked_mul(
            fm::checked_mul(static_cast<size_t>(n_ph), static_cast<size_t>(n_pad), "XCorr GF pad"),
            6, "XCorr GF pad components");
        raw_gf_pad_.resize(pad_total);

        // Transpose HDF5 [n_pad, 6, n_ph] -> phase-major [n_ph, n_pad, 6].
        const size_t comp_stride = static_cast<size_t>(n_ph);
        const size_t time_stride = static_cast<size_t>(6) * comp_stride;
        for (int j = 0; j < n_ph; ++j) {
            double *dst_phase = raw_gf_pad_.data() + static_cast<size_t>(j) * n_pad * 6;
            for (int t = 0; t < n_pad; ++t) {
                const size_t src_base = static_cast<size_t>(t) * time_stride + j;
                double *dst = dst_phase + static_cast<size_t>(t) * 6;
                for (int c = 0; c < 6; ++c)
                    dst[c] = gf_mod[src_base + static_cast<size_t>(c) * comp_stride];
            }
        }
        fm::validate_finite(raw_gf_pad_.data(), raw_gf_pad_.size(), "XCorr Green function");
        raw_gf_freq_ = local_f;
        raw_gf_loc_ = location_idx;
    }

    std::vector<double> &gf_flat = retain_waveforms_ ? current_entry_.waveform.gf : gf_scratch_;
    const size_t gf_total = fm::checked_mul(
        fm::checked_mul(static_cast<size_t>(n_ph), static_cast<size_t>(N), "XCorr GF"), 6,
        "XCorr GF components");
    gf_flat.resize(gf_total);

    const double sigma = durations_[static_cast<size_t>(duration_idx - 1)];
    fm::convolve_gaussian_stf_padded(raw_gf_pad_.data(), n_ph, N, stf_pad_, sigma, dt_,
                                     gf_flat.data());

    const int band_maxlag = maxlag_by_band_[static_cast<size_t>(local_f - 1)];
    const int eff_maxlag = std::min(band_maxlag, (N - 1) / 2);
    const int cc_rows = 2 * eff_maxlag + 1;
    const size_t cc_count = fm::checked_mul(
        fm::checked_mul(static_cast<size_t>(n_ph), static_cast<size_t>(cc_rows), "XCorr cc"), 6,
        "XCorr cc components");
    const size_t synamp_count = fm::checked_mul(
        fm::checked_mul(static_cast<size_t>(n_ph), static_cast<size_t>(cc_rows), "XCorr synamp"),
        static_cast<size_t>(fm::XCORR_GRAM_SIZE), "XCorr synamp entries");

    current_entry_.xcorr.cc.resize(cc_count);
    current_entry_.xcorr.synamp.resize(synamp_count);

    double *cc_total = current_entry_.xcorr.cc.data();
    double *synamp_tot = current_entry_.xcorr.synamp.data();

    // O(N + maxlag) prefix/suffix-sum synamp (pure additions, zero cancellation),
    // stored row-major as [n_ph × cc_rows × 21].
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n_ph; ++i) {
        const double *gf_phase = gf_flat.data() + static_cast<size_t>(i) * N * 6;
        double *syn_phase = synamp_tot + static_cast<size_t>(i) * cc_rows * fm::XCORR_GRAM_SIZE;

        // lag >= 0: sum over u in [0, N - 1 - lag]
        double prefix[fm::XCORR_GRAM_SIZE] = {};
        const int prefix_start_emit = N - 1 - eff_maxlag;
        for (int u = 0; u < N; ++u) {
            const double *g = gf_phase + static_cast<size_t>(u) * 6;
            int coeff = 0;
            for (int a = 0; a < 6; ++a)
                for (int b = a; b < 6; ++b)
                    prefix[coeff++] += g[a] * g[b];
            if (u >= prefix_start_emit) {
                const int lag = N - 1 - u;
                const int lag_idx = lag + eff_maxlag;
                double *dst = syn_phase + static_cast<size_t>(lag_idx) * fm::XCORR_GRAM_SIZE;
                for (int c = 0; c < fm::XCORR_GRAM_SIZE; ++c)
                    dst[c] = prefix[c];
            }
        }

        // lag < 0: sum over u in [-lag, N - 1]
        if (eff_maxlag > 0) {
            double suffix[fm::XCORR_GRAM_SIZE] = {};
            for (int u = N - 1; u >= 1; --u) {
                const double *g = gf_phase + static_cast<size_t>(u) * 6;
                int coeff = 0;
                for (int a = 0; a < 6; ++a)
                    for (int b = a; b < 6; ++b)
                        suffix[coeff++] += g[a] * g[b];
                if (u <= eff_maxlag) {
                    const int lag_idx = eff_maxlag - u;
                    double *dst = syn_phase + static_cast<size_t>(lag_idx) * fm::XCORR_GRAM_SIZE;
                    for (int c = 0; c < fm::XCORR_GRAM_SIZE; ++c)
                        dst[c] = suffix[c];
                }
            }
        }
    }

    // Branchless time-domain CC reduction parallelized across (phase, lag),
    // stored row-major as [n_ph × cc_rows × 6].
    const int total_cc_items = n_ph * cc_rows;
#pragma omp parallel for schedule(static)
    for (int item = 0; item < total_cc_items; ++item) {
        const int i = item / cc_rows;
        const int lag_idx = item % cc_rows;
        const int lag = lag_idx - eff_maxlag;
        const int t_begin = lag < 0 ? -lag : 0;
        const int t_end = lag > 0 ? N - lag : N;

        const double *obs_phase = obs_entry.obs.data() + static_cast<size_t>(i) * N;
        const double *gf_phase = gf_flat.data() + static_cast<size_t>(i) * N * 6;

        double acc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (int t = t_begin; t < t_end; ++t) {
            const double o = obs_phase[t + lag];
            const double *g = gf_phase + static_cast<size_t>(t) * 6;
            for (int comp = 0; comp < 6; ++comp)
                acc[comp] += o * g[comp];
        }

        double *dst = cc_total + static_cast<size_t>(item) * 6;
        for (int comp = 0; comp < 6; ++comp)
            dst[comp] = acc[comp];
    }

    fm::validate_finite(cc_total, cc_count, "XCorr cc");
    fm::validate_finite(synamp_tot, synamp_count, "XCorr synamp");

    current_entry_.freq_idx = local_f;
    current_entry_.location_idx = location_idx;
    current_entry_.duration_idx = duration_idx;
    current_entry_.maxlag = band_maxlag;
    current_entry_.n_phases = n_ph;
    current_entry_.xcorr.obs_norm2 = obs_entry.obs_norm2.data();
    current_entry_.xcorr.cc_rows = cc_rows;
    current_entry_.xcorr.n_phases = n_ph;
    current_entry_.xcorr.maxlag = eff_maxlag;
    if (retain_waveforms_) {
        current_entry_.waveform.n_phases = n_ph;
        current_entry_.waveform.n_samples = N;
    } else {
        current_entry_.waveform.n_phases = 0;
        current_entry_.waveform.n_samples = 0;
    }

    return current_entry_;
}

// ─ release_all ─

void DataCache::release_all() {
    if (h5_) {
        h5_->close();
        h5_.reset();
    }
    obs_cache_.clear();
    current_entry_.release();
    raw_gf_pad_.clear();
    raw_gf_freq_ = -1;
    raw_gf_loc_ = -1;
    stf_pad_ = 0;
    gf_scratch_.clear();
    n_phases_ = 0;
    max_eff_maxlag_ = 0;
    max_cc_rows_ = 0;
    max_samples_ = 0;
}
