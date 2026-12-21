#include "data_cache.h"
#include "hdf5_io.h"
#include "validation.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

// ─ DataCache construction ─

DataCache::DataCache(int maxlag, bool retain_waveforms, std::string p_module, std::string s_module)
    : maxlag_(maxlag), retain_waveforms_(retain_waveforms), p_module_(std::move(p_module)),
      s_module_(std::move(s_module)) {
}

// ─ load_from_database ─

void DataCache::load_from_database(const std::string &database_path,
                                   const std::vector<CacheKey> &combos) {
    if (combos.empty())
        throw std::runtime_error("DataCache: no (freq, location, duration) combos in trials");

    Hdf5Handle h5;
    h5.open(database_path.c_str(), H5F_ACC_RDONLY);

    try {
        std::vector<std::string> p_ids;
        std::vector<std::string> s_ids;
        const std::string p_ids_path = "/" + p_module_ + "/channel_id";
        const std::string s_ids_path = "/" + s_module_ + "/channel_id";
        if (!p_module_.empty() && h5.group_exists(p_ids_path.c_str()))
            p_ids = h5.read_string_1d(p_ids_path.c_str());
        if (!s_module_.empty() && h5.group_exists(s_ids_path.c_str()))
            s_ids = h5.read_string_1d(s_ids_path.c_str());

        const int n_p = static_cast<int>(p_ids.size());
        const int n_s = static_cast<int>(s_ids.size());
        const size_t n_ph = static_cast<size_t>(n_p) + static_cast<size_t>(n_s);

        size_t station_idx_count = 0;
        const std::string p_station_path = "/" + p_module_ + "/station_idx";
        const std::string s_station_path = "/" + s_module_ + "/station_idx";
        if (!p_module_.empty() && h5.group_exists(p_station_path.c_str()))
            station_idx_count += h5.read_int_1d(p_station_path.c_str()).size();
        if (!s_module_.empty() && h5.group_exists(s_station_path.c_str()))
            station_idx_count += h5.read_int_1d(s_station_path.c_str()).size();
        if (station_idx_count != n_ph)
            throw std::runtime_error("DataCache: station_idx length does not match phase count");

        for (const auto &combo : combos) {
            if (cache_.find(combo) != cache_.end())
                continue;
            const auto [freq_idx, location_idx, duration_idx] = combo;
            cache_[combo] = load_combo(h5, freq_idx, location_idx, duration_idx, n_p, n_s);
        }
    } catch (...) {
        h5.close();
        throw;
    }

    h5.close();
}

// ─ load_combo: read + reduce one (freq, location, duration) combo ─

CacheEntry DataCache::load_combo(Hdf5Handle &h5, int freq_idx, int location_idx, int duration_idx,
                                 int n_p, int n_s) {
    const int n_ph = n_p + n_s;
    if (n_ph == 0)
        throw std::runtime_error("DataCache: combo has no XCorr data");

    CacheEntry entry;
    entry.freq_idx = freq_idx;
    entry.location_idx = location_idx;
    entry.duration_idx = duration_idx;
    entry.maxlag = maxlag_;
    entry.n_phases = n_ph;

    const std::string freq_str = std::to_string(freq_idx);
    const std::string duration_str = std::to_string(duration_idx);
    const std::string location_str = std::to_string(location_idx); // 1-based location index

    struct PhaseHostData {
        std::vector<double> obs; // XCorr: [N]
        std::vector<double> gf;  // XCorr: [N * 6]
        int n_xcorr = 0;
    };

    std::vector<PhaseHostData> host_data(n_ph);
    bool has_xcorr = false;

    auto load_module_phases = [&](const std::string &module_name, int n_mod, int phase_offset,
                                  const char *label) {
        if (n_mod <= 0)
            return;
        const std::string obs_path = "/" + module_name + "/obs/" + freq_str + "/obs";
        if (!h5.group_exists(obs_path.c_str()))
            throw std::runtime_error("DataCache: missing " + obs_path);
        int n_obs = 0;
        int n_ph_obs = 0;
        std::vector<double> obs_mod = h5.read_double_2d(obs_path.c_str(), n_obs, n_ph_obs);
        if (n_obs <= 0 || n_ph_obs != n_mod)
            throw std::runtime_error("DataCache: invalid shape for " + obs_path);

        const std::string gf_path =
            "/" + module_name + "/gf/" + location_str + "/" + freq_str + "/" + duration_str + "/gf";
        if (!h5.group_exists(gf_path.c_str()))
            throw std::runtime_error("DataCache: missing " + gf_path);
        int n_gf = 0;
        int n_comp = 0;
        int n_ph_gf = 0;
        std::vector<double> gf_mod = h5.read_double_3d(gf_path.c_str(), n_gf, n_comp, n_ph_gf);
        if (n_gf != n_obs || n_comp != 6 || n_ph_gf != n_mod)
            throw std::runtime_error("DataCache: invalid shape for " + gf_path);

        const size_t gf_phase_size = fm::checked_mul(static_cast<size_t>(n_obs), 6, label);
        for (int j = 0; j < n_mod; ++j) {
            auto &hd = host_data[phase_offset + j];
            // obs: column-major in file is row-major C order: [n_obs, n_mod]
            hd.obs.resize(n_obs);
            for (int t = 0; t < n_obs; ++t)
                hd.obs[t] = obs_mod[t * n_mod + j];
            hd.n_xcorr = n_obs;

            // gf: [n_obs, 6, n_mod] in C order
            hd.gf.resize(gf_phase_size);
            for (int t = 0; t < n_obs; ++t)
                for (int c = 0; c < 6; ++c)
                    hd.gf[t * 6 + c] = gf_mod[t * 6 * n_mod + c * n_mod + j];
            has_xcorr = true;
        }
    };

    load_module_phases(p_module_, n_p, 0, "P GF phase");
    load_module_phases(s_module_, n_s, n_p, "S GF phase");

    if (!has_xcorr)
        throw std::runtime_error("DataCache: combo has no XCorr data");

    int window_length = -1;
    for (int i = 0; i < n_ph; ++i) {
        const auto &hd = host_data[i];
        if (hd.n_xcorr <= 0 || hd.obs.size() != static_cast<size_t>(hd.n_xcorr) ||
            hd.gf.size() != fm::checked_mul(static_cast<size_t>(hd.n_xcorr), 6, "XCorr GF"))
            throw std::runtime_error("DataCache: incomplete XCorr phase " + std::to_string(i));
        if (window_length < 0)
            window_length = hd.n_xcorr;
        else if (hd.n_xcorr != window_length)
            throw std::runtime_error("DataCache: P/S XCorr window lengths differ");
        fm::validate_finite(hd.obs.data(), hd.obs.size(), "XCorr observation");
        fm::validate_finite(hd.gf.data(), hd.gf.size(), "XCorr Green function");
    }

    // ── Allocate flat arrays ──────────────────────────────────────────────
    const int eff_maxlag = std::min(maxlag_, (window_length - 1) / 2);
    const int cc_rows = 2 * eff_maxlag + 1;
    entry.xcorr.maxlag = eff_maxlag;
    entry.xcorr.cc_rows = cc_rows;
    entry.xcorr.n_phases = n_ph;

    const size_t cc_count = fm::checked_mul(
        fm::checked_mul(static_cast<size_t>(n_ph), static_cast<size_t>(cc_rows), "XCorr cc"), 6,
        "XCorr cc components");
    const size_t synamp_count =
        fm::checked_mul(fm::checked_mul(static_cast<size_t>(n_ph), 36, "XCorr synamp"),
                        static_cast<size_t>(cc_rows), "XCorr synamp lags");
    entry.xcorr.cc = new double[cc_count];
    entry.xcorr.synamp = new double[synamp_count];
    entry.xcorr.obs_norm2 = new double[n_ph];

    if (retain_waveforms_) {
        entry.waveform.n_phases = n_ph;
        entry.waveform.n_samples = window_length;
        entry.waveform.gf = new double[fm::checked_mul(
            fm::checked_mul(static_cast<size_t>(n_ph), static_cast<size_t>(window_length),
                            "waveform cache"),
            6, "waveform cache components")];
        for (int phase = 0; phase < n_ph; ++phase)
            for (int sample = 0; sample < window_length; ++sample)
                for (int component = 0; component < 6; ++component) {
                    const size_t destination =
                        static_cast<size_t>(phase) + static_cast<size_t>(sample) * n_ph +
                        static_cast<size_t>(component) * n_ph * window_length;
                    entry.waveform.gf[destination] = host_data[phase].gf[sample * 6 + component];
                }
    }

    // ── Compute XCorr reductions per phase ────────────────────────────────
    double *cc_total = entry.xcorr.cc;
    double *synamp_tot = entry.xcorr.synamp;
    double *obs_norm2 = entry.xcorr.obs_norm2;
    const size_t syn_stride = fm::checked_mul(static_cast<size_t>(n_ph), 36, "XCorr synamp stride");
    const size_t cc_stride =
        fm::checked_mul(static_cast<size_t>(n_ph), static_cast<size_t>(cc_rows), "XCorr cc stride");

    for (int i = 0; i < n_ph; ++i) {
        const auto &hd = host_data[i];
        const int N = hd.n_xcorr;

        // obs_norm2 = sum(obs^2)
        double norm2 = 0.0;
        for (int j = 0; j < N; ++j)
            norm2 += hd.obs[j] * hd.obs[j];
        obs_norm2[i] = norm2;

        // per-lag synamp[6][6] = gf^T * gf (window shifted by -lag)
        // stored column-major [n_ph × 36 × cc_rows]
        for (int lag = -eff_maxlag; lag <= eff_maxlag; ++lag) {
            const int lag_idx = lag + eff_maxlag;
            for (int a = 0; a < 6; ++a) {
                for (int b = a; b < 6; ++b) {
                    double sum = 0.0;
                    for (int t = 0; t < N; ++t) {
                        const int t_shift = t - lag;
                        if (t_shift >= 0 && t_shift < N)
                            sum += hd.gf[t_shift * 6 + a] * hd.gf[t_shift * 6 + b];
                    }
                    const size_t ab_offset = static_cast<size_t>(i) +
                                             static_cast<size_t>(a * 6 + b) * n_ph +
                                             static_cast<size_t>(lag_idx) * syn_stride;
                    const size_t ba_offset = static_cast<size_t>(i) +
                                             static_cast<size_t>(b * 6 + a) * n_ph +
                                             static_cast<size_t>(lag_idx) * syn_stride;
                    synamp_tot[ab_offset] = sum;
                    synamp_tot[ba_offset] = sum; // symmetric
                }
            }
        }

        // CC[2*eff_maxlag+1][6] — time-domain cross-correlation
        // stored as [n_ph*cc_rows × 6] column-major
        for (int lag = -eff_maxlag; lag <= eff_maxlag; ++lag) {
            const int lag_idx = lag + eff_maxlag;
            for (int comp = 0; comp < 6; ++comp) {
                double sum = 0.0;
                for (int t = 0; t < N; ++t) {
                    const int t_shift = t + lag;
                    if (t_shift >= 0 && t_shift < N)
                        sum += hd.obs[t_shift] * hd.gf[t * 6 + comp];
                }
                const size_t offset = static_cast<size_t>(i) * cc_rows + lag_idx +
                                      static_cast<size_t>(comp) * cc_stride;
                cc_total[offset] = sum;
            }
        }
    }

    return entry;
}

// ─ get_or_compute ─

const CacheEntry *DataCache::get_or_compute(int freq_idx, int location_idx, int duration_idx) {
    CacheKey key {freq_idx, location_idx, duration_idx};
    auto it = cache_.find(key);
    if (it != cache_.end())
        return &it->second;
    throw std::runtime_error("DataCache: combo (" + std::to_string(freq_idx) + ", " +
                             std::to_string(location_idx) + ", " + std::to_string(duration_idx) +
                             ") not loaded");
}

// ─ release_all ─

void DataCache::release_all() {
    for (auto &kv : cache_)
        kv.second.release();
    cache_.clear();
}
