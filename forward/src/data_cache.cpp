#include "data_cache.h"
#include "hdf5_io.h"
#include "kernels/xcorr_kernel.h"
#include "validation.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>

// ─ DataCache construction / destruction ─

DataCache::DataCache(int maxlag, bool retain_waveforms, std::string p_module, std::string s_module)
    : maxlag_(maxlag), retain_waveforms_(retain_waveforms), p_module_(std::move(p_module)),
      s_module_(std::move(s_module)) {
}

DataCache::~DataCache() {
    release_all();
}

// ─ prepare: cache obs per freq_idx and preflight GF dataset shapes ─

void DataCache::prepare(const std::string &database_path, const std::vector<CacheKey> &combos) {
    release_all();
    if (combos.empty())
        throw std::runtime_error("DataCache: no (freq, location, duration) combos in trials");

    auto h5 = std::make_unique<Hdf5Handle>();
    h5->open(database_path.c_str(), H5F_ACC_RDONLY);

    try {
        std::vector<std::string> p_ids;
        std::vector<std::string> s_ids;
        const std::string p_ids_path = "/" + p_module_ + "/channel_id";
        const std::string s_ids_path = "/" + s_module_ + "/channel_id";
        if (!p_module_.empty() && h5->group_exists(p_ids_path.c_str()))
            p_ids = h5->read_string_1d(p_ids_path.c_str());
        if (!s_module_.empty() && h5->group_exists(s_ids_path.c_str()))
            s_ids = h5->read_string_1d(s_ids_path.c_str());

        const int n_p = static_cast<int>(p_ids.size());
        const int n_s = static_cast<int>(s_ids.size());
        const size_t n_ph = static_cast<size_t>(n_p) + static_cast<size_t>(n_s);
        if (n_ph == 0)
            throw std::runtime_error("DataCache: combo has no XCorr data");

        size_t station_idx_count = 0;
        const std::string p_station_path = "/" + p_module_ + "/station_idx";
        const std::string s_station_path = "/" + s_module_ + "/station_idx";
        if (!p_module_.empty() && h5->group_exists(p_station_path.c_str()))
            station_idx_count += h5->read_int_1d(p_station_path.c_str()).size();
        if (!s_module_.empty() && h5->group_exists(s_station_path.c_str()))
            station_idx_count += h5->read_int_1d(s_station_path.c_str()).size();
        if (station_idx_count != n_ph)
            throw std::runtime_error("DataCache: station_idx length does not match phase count");

        n_p_ = n_p;
        n_s_ = n_s;
        n_phases_ = static_cast<int>(n_ph);

        // Load and validate observed waveforms once per unique freq_idx.
        std::unordered_set<int> seen_freqs;
        for (const auto &[freq_idx, location_idx, duration_idx] : combos) {
            (void)location_idx;
            (void)duration_idx;
            if (!seen_freqs.insert(freq_idx).second)
                continue;

            const std::string freq_str = std::to_string(freq_idx);
            FreqObsCache obs_entry;
            int window_length = -1;

            auto load_module_obs = [&](const std::string &module_name, int n_mod,
                                       int phase_offset) {
                if (n_mod <= 0)
                    return;
                const std::string obs_path = "/" + module_name + "/obs/" + freq_str + "/obs";
                if (!h5->group_exists(obs_path.c_str()))
                    throw std::runtime_error("DataCache: missing " + obs_path);
                int n_obs = 0;
                int n_ph_obs = 0;
                const std::vector<double> obs_mod =
                    h5->read_double_2d(obs_path.c_str(), n_obs, n_ph_obs);
                if (n_obs <= 0 || n_ph_obs != n_mod)
                    throw std::runtime_error("DataCache: invalid shape for " + obs_path);

                if (window_length < 0) {
                    window_length = n_obs;
                    obs_entry.window_length = n_obs;
                    obs_entry.obs.resize(fm::checked_mul(n_ph, static_cast<size_t>(window_length),
                                                         "XCorr observation cache"));
                    obs_entry.obs_norm2.resize(n_ph, 0.0);
                } else if (n_obs != window_length) {
                    throw std::runtime_error("DataCache: P/S XCorr window lengths differ");
                }

                // Transpose HDF5 [n_obs, n_mod] -> phase-major [n_ph, n_obs].
                for (int j = 0; j < n_mod; ++j) {
                    double *dst = obs_entry.obs.data() +
                                  static_cast<size_t>(phase_offset + j) * window_length;
                    for (int t = 0; t < window_length; ++t)
                        dst[t] = obs_mod[static_cast<size_t>(t) * n_mod + j];
                }
            };

            load_module_obs(p_module_, n_p_, 0);
            load_module_obs(s_module_, n_s_, n_p_);

            if (window_length <= 0)
                throw std::runtime_error("DataCache: combo has no XCorr data");

            fm::validate_finite(obs_entry.obs.data(), obs_entry.obs.size(), "XCorr observation");
            for (int ph = 0; ph < n_phases_; ++ph) {
                const double *obs_ph =
                    obs_entry.obs.data() + static_cast<size_t>(ph) * window_length;
                double norm2 = 0.0;
                for (int t = 0; t < window_length; ++t)
                    norm2 += obs_ph[t] * obs_ph[t];
                obs_entry.obs_norm2[static_cast<size_t>(ph)] = norm2;
            }
            fm::validate_finite(obs_entry.obs_norm2.data(), obs_entry.obs_norm2.size(),
                                "XCorr obs_norm2");

            const int eff_maxlag = std::min(maxlag_, (window_length - 1) / 2);
            const size_t cc_rows = static_cast<size_t>(2 * eff_maxlag + 1);
            max_cc_rows_ = std::max(max_cc_rows_, cc_rows);
            max_samples_ = std::max(max_samples_, static_cast<size_t>(window_length));

            obs_cache_.emplace(freq_idx, std::move(obs_entry));
        }

        // Metadata-only preflight for every combo's GF dataset.
        for (const auto &[freq_idx, location_idx, duration_idx] : combos) {
            const int window_length = obs_cache_.at(freq_idx).window_length;
            const std::string freq_str = std::to_string(freq_idx);
            const std::string location_str = std::to_string(location_idx);
            const std::string duration_str = std::to_string(duration_idx);

            auto check_module_gf = [&](const std::string &module_name, int n_mod) {
                if (n_mod <= 0)
                    return;
                const std::string gf_path = "/" + module_name + "/gf/" + location_str + "/" +
                                            freq_str + "/" + duration_str + "/gf";
                if (!h5->group_exists(gf_path.c_str()))
                    throw std::runtime_error("DataCache: missing " + gf_path);
                int n_gf = 0;
                int n_comp = 0;
                int n_ph_gf = 0;
                h5->get_dataset_3d_dims(gf_path.c_str(), n_gf, n_comp, n_ph_gf);
                if (n_gf != window_length || n_comp != 6 || n_ph_gf != n_mod)
                    throw std::runtime_error("DataCache: invalid shape for " + gf_path);
            };

            check_module_gf(p_module_, n_p_);
            check_module_gf(s_module_, n_s_);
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

    const auto obs_it = obs_cache_.find(freq_idx);
    if (obs_it == obs_cache_.end())
        throw std::runtime_error("DataCache: freq_idx " + std::to_string(freq_idx) +
                                 " not prepared");

    const FreqObsCache &obs_entry = obs_it->second;
    const int N = obs_entry.window_length;
    const int n_ph = n_phases_;

    const std::string freq_str = std::to_string(freq_idx);
    const std::string location_str = std::to_string(location_idx);
    const std::string duration_str = std::to_string(duration_idx);

    std::vector<double> &gf_flat = retain_waveforms_ ? current_entry_.waveform.gf : gf_scratch_;
    const size_t gf_total = fm::checked_mul(
        fm::checked_mul(static_cast<size_t>(n_ph), static_cast<size_t>(N), "XCorr GF"), 6,
        "XCorr GF components");
    gf_flat.resize(gf_total);

    auto load_module_gf = [&](const std::string &module_name, int n_mod, int phase_offset) {
        if (n_mod <= 0)
            return;
        const std::string gf_path =
            "/" + module_name + "/gf/" + location_str + "/" + freq_str + "/" + duration_str + "/gf";
        if (!h5_->group_exists(gf_path.c_str()))
            throw std::runtime_error("DataCache: missing " + gf_path);
        int n_gf = 0;
        int n_comp = 0;
        int n_ph_gf = 0;
        const std::vector<double> gf_mod =
            h5_->read_double_3d(gf_path.c_str(), n_gf, n_comp, n_ph_gf);
        if (n_gf != N || n_comp != 6 || n_ph_gf != n_mod)
            throw std::runtime_error("DataCache: invalid shape for " + gf_path);

        // Transpose HDF5 [n_gf, 6, n_mod] -> phase-major [n_ph, n_gf, 6].
        const size_t comp_stride = static_cast<size_t>(n_mod);
        const size_t time_stride = static_cast<size_t>(6) * comp_stride;
        for (int j = 0; j < n_mod; ++j) {
            double *dst_phase = gf_flat.data() + static_cast<size_t>(phase_offset + j) * N * 6;
            for (int t = 0; t < N; ++t) {
                const size_t src_base = static_cast<size_t>(t) * time_stride + j;
                double *dst = dst_phase + static_cast<size_t>(t) * 6;
                for (int c = 0; c < 6; ++c)
                    dst[c] = gf_mod[src_base + static_cast<size_t>(c) * comp_stride];
            }
        }
    };

    load_module_gf(p_module_, n_p_, 0);
    load_module_gf(s_module_, n_s_, n_p_);

    fm::validate_finite(gf_flat.data(), gf_flat.size(), "XCorr Green function");

    const int eff_maxlag = std::min(maxlag_, (N - 1) / 2);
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

    current_entry_.freq_idx = freq_idx;
    current_entry_.location_idx = location_idx;
    current_entry_.duration_idx = duration_idx;
    current_entry_.maxlag = maxlag_;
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
    n_p_ = 0;
    n_s_ = 0;
    n_phases_ = 0;
    max_cc_rows_ = 0;
    max_samples_ = 0;
}
