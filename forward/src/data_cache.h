#ifndef DATA_CACHE_H
#define DATA_CACHE_H

#include <cstddef>
#include <cstdint>
#include <memory>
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

// ─ Per-module cache storage (row-major flat arrays) ─

struct XCorrCache {
    std::vector<double> cc;            // [n_phases × cc_rows × 6] row-major
    std::vector<double> synamp;        // [n_phases × cc_rows × 21] row-major (upper triangle)
    const double *obs_norm2 = nullptr; // borrowed [n_phases] pointer into obs_cache_
    int cc_rows = 0;                   // rows per phase = 2*maxlag+1
    int n_phases = 0;                  // length of obs_norm2
    int maxlag = 0;                    // half-width of the lag scan
};

struct WaveformCache {
    std::vector<double> gf; // [n_phases × n_samples × 6] row-major
    int n_phases = 0;
    int n_samples = 0;
};

struct FreqObsCache {
    int window_length = 0;
    std::vector<double> obs;       // [n_phases × window_length] row-major
    std::vector<double> obs_norm2; // [n_phases]
};

// ─ Active streaming cache entry for one (local_freq_idx, location_idx, duration_idx) combo ─

struct CacheEntry {
    int freq_idx = -1;
    int location_idx = -1;
    int duration_idx = -1;
    int maxlag = 0;
    int n_phases = 0;

    XCorrCache xcorr;
    WaveformCache waveform;

    bool valid() const {
        return freq_idx >= 0;
    }
    void release() {
        xcorr.cc.clear();
        xcorr.synamp.clear();
        xcorr.obs_norm2 = nullptr;
        xcorr.cc_rows = 0;
        xcorr.n_phases = 0;
        xcorr.maxlag = 0;
        waveform.gf.clear();
        waveform.n_phases = 0;
        waveform.n_samples = 0;
        freq_idx = -1;
        location_idx = -1;
        duration_idx = -1;
        maxlag = 0;
        n_phases = 0;
    }
};

// ─ DataCache — streaming single-group cache with per-band obs reuse ─

class DataCache {
  public:
    /// Construct for one independent XCorr module with per-band maxlag counts.
    DataCache(std::string module_name, std::vector<int> maxlag_by_band,
              bool retain_waveforms = false);
    ~DataCache();
    DataCache(const DataCache &) = delete;
    DataCache &operator=(const DataCache &) = delete;

    /// Map a global trial freq_idx (1-based) to this module's local band index (1-based).
    int local_band(int freq_idx) const;

    /// Open database.h5, cache per-band obs/obs_norm2 once, and validate combo GF metadata.
    void prepare(const std::string &database_path, const std::vector<CacheKey> &combos);

    /// Read GF and compute O(N + maxlag) reductions for one combo into the reusable active entry.
    const CacheEntry &load_combo(int freq_idx, int location_idx, int duration_idx);

    /// Close database handle and release all cached buffers.
    void release_all();

    const std::string &module_name() const {
        return module_name_;
    }

    int n_phases() const {
        return n_phases_;
    }

    size_t max_cc_rows() const {
        return max_cc_rows_;
    }

    size_t max_samples() const {
        return max_samples_;
    }

  private:
    std::unique_ptr<Hdf5Handle> h5_;
    std::unordered_map<int, FreqObsCache> obs_cache_;
    CacheEntry current_entry_;
    std::vector<double> gf_scratch_;

    std::string module_name_;
    std::vector<int> maxlag_by_band_;
    bool retain_waveforms_;
    int n_phases_ = 0;
    size_t max_cc_rows_ = 0;
    size_t max_samples_ = 0;
};

#endif // DATA_CACHE_H
