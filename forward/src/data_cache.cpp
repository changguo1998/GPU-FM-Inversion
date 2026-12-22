#include "data_cache.h"
#include "hdf5_io.h"
#include "kernels/xcorr_kernel.h"
#include "validation.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>

// ─ DataCache construction / destruction ─

DataCache::DataCache(std::string module_name, std::vector<int> maxlag_by_band,
                     bool retain_waveforms)
    : module_name_(std::move(module_name)), maxlag_by_band_(std::move(maxlag_by_band)),
      retain_waveforms_(retain_waveforms) {
    if (module_name_.empty())
        throw std::runtime_error("DataCache: module name must not be empty");
    if (maxlag_by_band_.empty())
        throw std::runtime_error("DataCache: maxlag_by_band must not be empty for " + module_name_);
    for (int lag : maxlag_by_band_) {
        if (lag <= 0)
            throw std::runtime_error("DataCache: maxlag must be positive for " + module_name_);
    }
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
                                 " out of range for module " + module_name_);
    return freq_idx;
}

// ─ prepare: cache obs per local band and preflight GF dataset shapes ─

void DataCache::prepare(const std::string &database_path, const std::vector<CacheKey> &combos) {
    release_all();
    if (combos.empty())
        throw std::runtime_error("DataCache: no (freq, location, duration) combos in trials");

    auto h5 = std::make_unique<Hdf5Handle>();
    h5->open(database_path.c_str(), H5F_ACC_RDONLY);

    try {
        const std::string ids_path = "/" + module_name_ + "/channel_id";
        if (!h5->group_exists(ids_path.c_str()))
            throw std::runtime_error("DataCache: missing " + ids_path);
        const std::vector<std::string> ids = h5->read_string_1d(ids_path.c_str());
        const size_t n_ph = ids.size();
        if (n_ph == 0)
            throw std::runtime_error("DataCache: module " + module_name_ + " has no XCorr entries");

        const std::string station_path = "/" + module_name_ + "/station_idx";
        if (!h5->group_exists(station_path.c_str()))
            throw std::runtime_error("DataCache: missing " + station_path);
        if (h5->read_int_1d(station_path.c_str()).size() != n_ph)
            throw std::runtime_error("DataCache: station_idx length does not match phase count");

        n_phases_ = static_cast<int>(n_ph);

        // Load and validate observed waveforms once per unique local band index.
        std::unordered_set<int> seen_freqs;
        for (const auto &[freq_idx, location_idx, duration_idx] : combos) {
            (void)location_idx;
            (void)duration_idx;
            const int local_f = local_band(freq_idx);
            if (!seen_freqs.insert(local_f).second)
                continue;

            const std::string freq_str = std::to_string(local_f);
            const std::string obs_path = "/" + module_name_ + "/obs/" + freq_str + "/obs";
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
            max_cc_rows_ = std::max(max_cc_rows_, cc_rows);
            max_samples_ = std::max(max_samples_, static_cast<size_t>(n_obs));

            obs_cache_.emplace(local_f, std::move(obs_entry));
        }

        // Metadata-only preflight for every unique (local_f, location_idx, duration_idx) GF.
        std::unordered_set<CacheKey, CacheKeyHash> seen_gf;
        for (const auto &[freq_idx, location_idx, duration_idx] : combos) {
            const int local_f = local_band(freq_idx);
            if (!seen_gf.insert({local_f, location_idx, duration_idx}).second)
                continue;
            const int window_length = obs_cache_.at(local_f).window_length;
            const std::string gf_path = "/" + module_name_ + "/gf/" + std::to_string(location_idx) +
                                        "/" + std::to_string(local_f) + "/" +
                                        std::to_string(duration_idx) + "/gf";
            if (!h5->group_exists(gf_path.c_str()))
                throw std::runtime_error("DataCache: missing " + gf_path);
            int n_gf = 0;
            int n_comp = 0;
            int n_ph_gf = 0;
            h5->get_dataset_3d_dims(gf_path.c_str(), n_gf, n_comp, n_ph_gf);
            if (n_gf != window_length || n_comp != 6 || n_ph_gf != n_phases_)
                throw std::runtime_error("DataCache: invalid shape for " + gf_path);
        }
    } catch (...) {
        h5->close();
        obs_cache_.clear();
        max_cc_rows_ = 0;
        max_samples_ = 0;
        throw;
    }

    h5_ = std::move(h5);
}

// ─ load_combo: stream one combo GF and compute O(N + maxlag) reductions ─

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
                                 " not prepared for " + module_name_);

    const FreqObsCache &obs_entry = obs_it->second;
    const int N = obs_entry.window_length;
    const int n_ph = n_phases_;

    const std::string gf_path = "/" + module_name_ + "/gf/" + std::to_string(location_idx) + "/" +
                                std::to_string(local_f) + "/" + std::to_string(duration_idx) +
                                "/gf";
    if (!h5_->group_exists(gf_path.c_str()))
        throw std::runtime_error("DataCache: missing " + gf_path);

    int n_gf = 0;
    int n_comp = 0;
    int n_ph_gf = 0;
    const std::vector<double> gf_mod = h5_->read_double_3d(gf_path.c_str(), n_gf, n_comp, n_ph_gf);
    if (n_gf != N || n_comp != 6 || n_ph_gf != n_ph)
        throw std::runtime_error("DataCache: invalid shape for " + gf_path);

    std::vector<double> &gf_flat = retain_waveforms_ ? current_entry_.waveform.gf : gf_scratch_;
    const size_t gf_total = fm::checked_mul(
        fm::checked_mul(static_cast<size_t>(n_ph), static_cast<size_t>(N), "XCorr GF"), 6,
        "XCorr GF components");
    gf_flat.resize(gf_total);

    // Transpose HDF5 [n_gf, 6, n_ph] -> phase-major [n_ph, n_gf, 6].
    const size_t comp_stride = static_cast<size_t>(n_ph);
    const size_t time_stride = static_cast<size_t>(6) * comp_stride;
    for (int j = 0; j < n_ph; ++j) {
        double *dst_phase = gf_flat.data() + static_cast<size_t>(j) * N * 6;
        for (int t = 0; t < N; ++t) {
            const size_t src_base = static_cast<size_t>(t) * time_stride + j;
            double *dst = dst_phase + static_cast<size_t>(t) * 6;
            for (int c = 0; c < 6; ++c)
                dst[c] = gf_mod[src_base + static_cast<size_t>(c) * comp_stride];
        }
    }

    fm::validate_finite(gf_flat.data(), gf_flat.size(), "XCorr Green function");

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
    gf_scratch_.clear();
    n_phases_ = 0;
    max_cc_rows_ = 0;
    max_samples_ = 0;
}
