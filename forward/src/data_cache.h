#ifndef DATA_CACHE_H
#define DATA_CACHE_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

struct Hdf5Handle;

using CacheKey = std::tuple<int, int, int>; // freq_idx, location_idx, duration_idx

struct CacheKeyHash {
    size_t operator()(const CacheKey &key) const {
        const auto [freq_idx, location_idx, duration_idx] = key;
        return (static_cast<size_t>(freq_idx) * 31 + static_cast<size_t>(location_idx)) * 31 +
               static_cast<size_t>(duration_idx);
    }
};

// ─ Per-module cache storage (flat double* arrays) ─

struct XCorrCache {
    double *cc = nullptr;        // [n_phases × cc_rows × 6] column-major (per-lag obs·GF dots)
    double *synamp = nullptr;    // [n_phases × 36 × cc_rows] column-major (per-lag Gram)
    double *obs_norm2 = nullptr; // [n_phases]
    int cc_rows = 0;             // rows per phase = 2*maxlag+1
    int n_phases = 0;            // length of obs_norm2
    int maxlag = 0;              // half-width of the lag scan
};

struct WaveformCache {
    double *gf = nullptr; // [n_phases × n_samples × 6] column-major
    int n_phases = 0;
    int n_samples = 0;
};

// ─ Cache entry keyed by (freq_idx, location_idx, duration_idx) ─

struct CacheEntry {
    int freq_idx;
    int location_idx;
    int duration_idx;
    int maxlag;
    int n_phases;

    XCorrCache xcorr;
    WaveformCache waveform;

    CacheEntry() : freq_idx(-1), location_idx(-1), duration_idx(-1), maxlag(0), n_phases(0) {
    }

    bool valid() const {
        return freq_idx >= 0;
    }
    void release() {
        delete[] xcorr.cc;
        delete[] xcorr.synamp;
        delete[] xcorr.obs_norm2;
        delete[] waveform.gf;
        xcorr = XCorrCache();
        waveform = WaveformCache();
    }
};

// ─ DataCache — host-side data cache for forward.cpp ─

class DataCache {
  public:
    /// Construct with a maxlag value for XCorr precomputation.
    explicit DataCache(int maxlag, bool retain_waveforms = false, std::string p_module = "XcorrP",
                       std::string s_module = "XcorrS");

    /// Load all unique (freq_idx, location_idx, duration_idx) combos from database.h5.
    void load_from_database(const std::string &database_path, const std::vector<CacheKey> &combos);

    /// Retrieve cached entry; throws if the combo was not loaded.
    const CacheEntry *get_or_compute(int freq_idx, int location_idx, int duration_idx);

    /// Free all memory held by the cache.
    void release_all();

    /// Number of cached entries.
    size_t size() const {
        return cache_.size();
    }

    /// Maximum lag (XCorr window).
    int maxlag() const {
        return maxlag_;
    }

  private:
    std::unordered_map<CacheKey, CacheEntry, CacheKeyHash> cache_;

    int maxlag_;
    bool retain_waveforms_;
    std::string p_module_;
    std::string s_module_;

    /// Read preprocessed XCorr data for one (freq_idx, location_idx, duration_idx) combo
    /// from an open database.h5 handle and compute reductions.
    CacheEntry load_combo(Hdf5Handle &h5, int freq_idx, int location_idx, int duration_idx, int n_p,
                          int n_s);
};

#endif // DATA_CACHE_H
