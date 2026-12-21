#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <hdf5.h>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "backends/cuda_runtime.h"
#include "backends/device.h"
#include "data_cache.h"
#include "hdf5_io.h"
#include "intermediates_transaction.h"
#include "kernels/fp32_norm.h"
#include "kernels/waveform_kernel.h"
#include "kernels/xcorr_kernel.h"
#include "mt_utils.h"
#include "validation.h"

// main — forward stage entry point: forward <database.h5> <status_N.h5>
// runs the misfit kernels and writes raw intermediates to
// status_N.h5:/intermediates/{Module}/ (final extract/compose is Julia assess.jl).

// Per-module config metadata read from database.h5:/config/{Module}/
struct ModuleConfig {
    std::string name;
    std::string op;      // "Xcorr" / "Expression"
    std::string phase;   // "P" / "S"
    std::string channel; // "" or "H"/"V"
    bool is_composed;
    std::vector<std::string> primitives;
};

struct XCorrConfigContract {
    std::string module;
    double max_lag_periods;
    std::vector<int> band_low;
    std::vector<int> band_high;
    std::vector<double> trim;
};

struct ComboGroup {
    CacheKey key;
    bool is_contiguous = true;
    int begin = 0;
    int count = 0;
    std::vector<int> indices; // populated only when !is_contiguous
};

struct CanonicalWriter {
    std::string phase;
    Hdf5Dataset2D cc;
    Hdf5Dataset2D lag;
    Hdf5Dataset2D energy;
    Hdf5Dataset2D amp;
    Hdf5Dataset2D sign;

    void close() {
        cc.close();
        lag.close();
        energy.close();
        amp.close();
        sign.close();
    }
};

class TempGroupCleanupGuard {
  public:
    TempGroupCleanupGuard(Hdf5Handle &file, std::string root)
        : file_(file), root_(std::move(root)) {
    }
    TempGroupCleanupGuard(const TempGroupCleanupGuard &) = delete;
    TempGroupCleanupGuard &operator=(const TempGroupCleanupGuard &) = delete;
    ~TempGroupCleanupGuard() {
        if (!active_)
            return;
        try {
            if (file_.group_exists(root_.c_str()))
                file_.delete_group(root_.c_str());
            file_.flush();
        } catch (...) {
        }
    }
    void dismiss() {
        active_ = false;
    }

  private:
    Hdf5Handle &file_;
    std::string root_;
    bool active_ = true;
};

enum class BackendRequest { Auto, Cpu, Cuda };

struct CommandLineOptions {
    BackendRequest backend;
    fm::ComputePrecision precision;
    std::optional<size_t> cuda_batch_trials;
    std::string database_path;
    std::string status_path;
};

struct BackendSelection {
    Backend backend;
    std::string device_name;
    double cuda_context_ms;
};

constexpr const char *USAGE = "Usage: forward [--backend auto|cpu|cuda] [--precision fp64|fp32] "
                              "[--cuda-batch-trials N] <database.h5> <status_N.h5>";

fm::ComputePrecision parse_precision(const std::string &value) {
    if (value == "fp64")
        return fm::ComputePrecision::FP64;
    if (value == "fp32")
        return fm::ComputePrecision::FP32;
    throw std::runtime_error("invalid precision: " + value);
}

const char *precision_name(fm::ComputePrecision precision) {
    return precision == fm::ComputePrecision::FP32 ? "fp32" : "fp64";
}

BackendRequest parse_backend(const std::string &value) {
    if (value == "auto")
        return BackendRequest::Auto;
    if (value == "cpu")
        return BackendRequest::Cpu;
    if (value == "cuda")
        return BackendRequest::Cuda;
    throw std::runtime_error("invalid backend: " + value);
}

const char *backend_name(BackendRequest backend) {
    if (backend == BackendRequest::Cpu)
        return "cpu";
    if (backend == BackendRequest::Cuda)
        return "cuda";
    return "auto";
}

size_t parse_positive_size(const std::string &value, const char *option) {
    if (value.empty() || value.front() == '-')
        throw std::runtime_error(std::string(option) + " must be a positive integer");
    size_t parsed = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (result.ec != std::errc() || result.ptr != value.data() + value.size() || parsed == 0)
        throw std::runtime_error(std::string(option) + " must be a positive integer");
    return parsed;
}

CommandLineOptions parse_command_line(int argc, char *argv[]) {
    std::string backend_value = "auto";
    if (const char *environment = std::getenv("FM_FORWARD_BACKEND"))
        backend_value = environment;
    std::string precision_value = "fp64";
    if (const char *environment = std::getenv("FM_FORWARD_PRECISION"))
        precision_value = environment;
    std::optional<std::string> batch_value;
    if (const char *environment = std::getenv("FM_CUDA_BATCH_TRIALS"))
        batch_value = environment;

    std::vector<std::string> positional;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--backend") {
            if (++index >= argc)
                throw std::runtime_error("--backend requires a value");
            backend_value = argv[index];
        } else if (argument == "--precision") {
            if (++index >= argc)
                throw std::runtime_error("--precision requires a value");
            precision_value = argv[index];
        } else if (argument == "--cuda-batch-trials") {
            if (++index >= argc)
                throw std::runtime_error("--cuda-batch-trials requires a value");
            batch_value = argv[index];
        } else if (argument.rfind("--", 0) == 0) {
            throw std::runtime_error("unknown option: " + argument);
        } else {
            positional.push_back(argument);
        }
    }
    if (positional.size() != 2)
        throw std::runtime_error(USAGE);

    std::optional<size_t> batch_trials;
    if (batch_value)
        batch_trials = parse_positive_size(*batch_value, "--cuda-batch-trials");
    return {parse_backend(backend_value), parse_precision(precision_value), batch_trials,
            positional[0], positional[1]};
}

BackendSelection select_backend(BackendRequest request) {
    if (request == BackendRequest::Cpu)
        return {Backend::OpenMP, "", 0.0};

    const fm::CudaProbeResult probe = fm::probe_cuda_device();
    if (probe.status == fm::CudaProbeStatus::Available)
        return {Backend::CUDA, probe.device_name, probe.initialization_ms};
    if (request == BackendRequest::Auto && (probe.status == fm::CudaProbeStatus::NoDevice ||
                                            probe.status == fm::CudaProbeStatus::NotCompiled))
        return {Backend::OpenMP, "", probe.initialization_ms};
    if (probe.status == fm::CudaProbeStatus::NotCompiled)
        throw std::runtime_error("CUDA backend not compiled");
    if (probe.status == fm::CudaProbeStatus::NoDevice)
        throw std::runtime_error("no CUDA device available");
    throw std::runtime_error("CUDA initialization failed: " + probe.error);
}

std::string intermediate_key(const ModuleConfig &module) {
    std::string key = module.op + module.phase;
    if (!module.channel.empty())
        key += "_" + module.channel;
    return key;
}

void validate_intermediates_group(Hdf5Handle &file, const std::string &root,
                                  const std::vector<ModuleConfig> &modules, int n_p, int n_s,
                                  int n_trials, bool need_psr, bool need_waveform_scale) {
    if (!file.group_exists(root.c_str()))
        throw std::runtime_error(root + ": group does not exist");

    std::set<std::string> validated_keys;
    for (const auto &module : modules) {
        if (module.is_composed)
            continue;
        const std::string key = intermediate_key(module);
        if (!validated_keys.insert(key).second)
            continue;
        const std::string group = root + "/" + key;
        if (!file.group_exists(group.c_str()))
            throw std::runtime_error(group + ": group does not exist");
        if (module.op == "Xcorr" && module.phase == "P") {
            file.validate_dataset_2d((group + "/cc_max").c_str(), H5T_NATIVE_DOUBLE, n_p, n_trials);
            file.validate_dataset_2d((group + "/best_lag").c_str(), H5T_NATIVE_INT32, n_p,
                                     n_trials);
            if (need_psr)
                file.validate_dataset_2d((group + "/syn_energy").c_str(), H5T_NATIVE_DOUBLE, n_p,
                                         n_trials);
            if (need_waveform_scale) {
                file.validate_dataset_2d((group + "/amp_scale").c_str(), H5T_NATIVE_DOUBLE, n_p,
                                         n_trials);
                file.validate_dataset_2d((group + "/sign_scale").c_str(), H5T_NATIVE_INT8, n_p,
                                         n_trials);
            }
        } else if (module.op == "Xcorr" && module.phase == "S") {
            file.validate_dataset_2d((group + "/cc_max").c_str(), H5T_NATIVE_DOUBLE, n_s, n_trials);
            file.validate_dataset_2d((group + "/best_lag").c_str(), H5T_NATIVE_INT32, n_s,
                                     n_trials);
            if (need_psr)
                file.validate_dataset_2d((group + "/syn_energy").c_str(), H5T_NATIVE_DOUBLE, n_s,
                                         n_trials);
            if (need_waveform_scale) {
                file.validate_dataset_2d((group + "/amp_scale").c_str(), H5T_NATIVE_DOUBLE, n_s,
                                         n_trials);
                file.validate_dataset_2d((group + "/sign_scale").c_str(), H5T_NATIVE_INT8, n_s,
                                         n_trials);
            }
        } else {
            throw std::runtime_error("unsupported intermediate module: " + module.name);
        }
    }
}

void release_vector(std::vector<int> &values) {
    values.clear();
    values.shrink_to_fit();
}

bool same_index_sequence(const std::vector<int> &idx, const ComboGroup &a, const ComboGroup &b) {
    if (a.count != b.count)
        return false;
    if (a.is_contiguous && b.is_contiguous) {
        return std::memcmp(idx.data() + a.begin, idx.data() + b.begin,
                           static_cast<size_t>(a.count) * sizeof(int)) == 0;
    }
    for (int k = 0; k < a.count; ++k) {
        const int ta = a.is_contiguous ? a.begin + k : a.indices[static_cast<size_t>(k)];
        const int tb = b.is_contiguous ? b.begin + k : b.indices[static_cast<size_t>(k)];
        if (idx[static_cast<size_t>(ta)] != idx[static_cast<size_t>(tb)])
            return false;
    }
    return true;
}

bool has_shared_mt_grid(const std::vector<ComboGroup> &groups, const std::vector<int> &s_idx,
                        const std::vector<int> &d_idx, const std::vector<int> &r_idx,
                        const std::vector<int> &iso_idx, const std::vector<int> &clvd_idx) {
    if (groups.size() <= 1)
        return true;
    const ComboGroup &ref = groups[0];
    for (size_t g = 1; g < groups.size(); ++g) {
        const ComboGroup &cur = groups[g];
        if (!same_index_sequence(s_idx, ref, cur) || !same_index_sequence(d_idx, ref, cur) ||
            !same_index_sequence(r_idx, ref, cur) || !same_index_sequence(iso_idx, ref, cur) ||
            !same_index_sequence(clvd_idx, ref, cur))
            return false;
    }
    return true;
}

void build_combo_mt(const ComboGroup &group, const std::vector<int> &s_idx,
                    const std::vector<int> &d_idx, const std::vector<int> &r_idx,
                    const std::vector<int> &iso_idx, const std::vector<int> &clvd_idx,
                    const std::vector<double> &strike_vals, const std::vector<double> &dip_vals,
                    const std::vector<double> &rake_vals, const std::vector<double> &iso_vals,
                    const std::vector<double> &clvd_vals, std::vector<double> &mt_out) {
    const size_t n_sub = static_cast<size_t>(group.count);
    mt_out.resize(fm::checked_mul(n_sub, 6, "combo moment tensor"));
    const double deg2rad = M_PI / 180.0;
#pragma omp parallel for schedule(static)
    for (int si = 0; si < group.count; ++si) {
        const size_t t =
            static_cast<size_t>(group.is_contiguous ? group.begin + si : group.indices[si]);
        const MomentTensor mt = sdr_to_mt(strike_vals[static_cast<size_t>(s_idx[t] - 1)] * deg2rad,
                                          dip_vals[static_cast<size_t>(d_idx[t] - 1)] * deg2rad,
                                          rake_vals[static_cast<size_t>(r_idx[t] - 1)] * deg2rad,
                                          iso_vals[static_cast<size_t>(iso_idx[t] - 1)],
                                          clvd_vals[static_cast<size_t>(clvd_idx[t] - 1)]);
        double *dst = mt_out.data() + static_cast<size_t>(si) * 6;
        dst[0] = mt.Mxx;
        dst[1] = mt.Myy;
        dst[2] = mt.Mzz;
        dst[3] = mt.Mxy;
        dst[4] = mt.Mxz;
        dst[5] = mt.Myz;
    }
}

int main(int argc, char *argv[]) {
    try {
        const auto forward_started = std::chrono::steady_clock::now();
        const CommandLineOptions options = parse_command_line(argc, argv);
        const BackendSelection selection = select_backend(options.backend);
        if (options.cuda_batch_trials && selection.backend != Backend::CUDA)
            throw std::runtime_error("--cuda-batch-trials requires CUDA backend");

        std::cout << "fm_forward: requested backend=" << backend_name(options.backend)
                  << ", selected backend=" << (selection.backend == Backend::CUDA ? "cuda" : "cpu")
                  << ", precision=" << precision_name(options.precision);
        if (selection.backend == Backend::CUDA)
            std::cout << ", device=0 (" << selection.device_name << ")";
        std::cout << std::endl;

        const std::string &database_path = options.database_path;
        const std::string &status_path = options.status_path;

        // 1. Read trials from status_N.h5 and physical axes from database.h5:/paraspace
        Hdf5Handle status_file;
        status_file.open(status_path.c_str(), H5F_ACC_RDWR);

        Hdf5Handle db_reader;
        db_reader.open(database_path.c_str(), H5F_ACC_RDONLY);

        const int N_trials = status_file.read_int_scalar("/trials/N_trials");

        auto s_idx_host = status_file.read_int_1d("/trials/strike_idx");
        auto d_idx_host = status_file.read_int_1d("/trials/dip_idx");
        auto r_idx_host = status_file.read_int_1d("/trials/rake_idx");
        auto iso_idx_host = status_file.read_int_1d("/trials/iso_idx");
        auto clvd_idx_host = status_file.read_int_1d("/trials/clvd_idx");
        auto loc_idx_host = status_file.read_int_1d("/trials/location_idx");
        auto f_idx_host = status_file.read_int_1d("/trials/freq_idx");
        auto duration_idx_host = status_file.read_int_1d("/trials/duration_idx");

        const auto strike_vals = db_reader.read_double_1d("/paraspace/strike");
        const auto dip_vals = db_reader.read_double_1d("/paraspace/dip");
        const auto rake_vals = db_reader.read_double_1d("/paraspace/rake");
        const auto iso_vals = db_reader.read_double_1d("/paraspace/iso");
        const auto clvd_vals = db_reader.read_double_1d("/paraspace/clvd");
        const auto lat_vals = db_reader.read_double_1d("/paraspace/latitude");
        const auto lon_vals = db_reader.read_double_1d("/paraspace/longitude");
        const auto depth_vals = db_reader.read_double_1d("/paraspace/depth");
        const auto frequency_vals = db_reader.read_double_1d("/paraspace/frequency");
        const auto duration_vals = db_reader.read_double_1d("/paraspace/duration");

        if (depth_vals.empty() || lat_vals.size() != depth_vals.size() ||
            lon_vals.size() != depth_vals.size()) {
            throw std::runtime_error(
                "/paraspace/{latitude,longitude,depth} must be non-empty and equal length");
        }

        fm::validate_trial_indices(
            N_trials,
            fm::TrialIndexView(s_idx_host, d_idx_host, r_idx_host, iso_idx_host, clvd_idx_host,
                               loc_idx_host, f_idx_host, duration_idx_host),
            fm::ParaspaceSizes {strike_vals.size(), dip_vals.size(), rake_vals.size(),
                                iso_vals.size(), clvd_vals.size(), depth_vals.size(),
                                frequency_vals.size(), duration_vals.size()});
        fm::validate_finite(strike_vals.data(), strike_vals.size(), "/paraspace/strike");
        fm::validate_finite(dip_vals.data(), dip_vals.size(), "/paraspace/dip");
        fm::validate_finite(rake_vals.data(), rake_vals.size(), "/paraspace/rake");
        fm::validate_finite(iso_vals.data(), iso_vals.size(), "/paraspace/iso");
        fm::validate_finite(clvd_vals.data(), clvd_vals.size(), "/paraspace/clvd");
        fm::validate_finite(lat_vals.data(), lat_vals.size(), "/paraspace/latitude");
        fm::validate_finite(lon_vals.data(), lon_vals.size(), "/paraspace/longitude");
        fm::validate_finite(depth_vals.data(), depth_vals.size(), "/paraspace/depth");
        fm::validate_finite(frequency_vals.data(), frequency_vals.size(), "/paraspace/frequency");
        fm::validate_finite(duration_vals.data(), duration_vals.size(), "/paraspace/duration");

        for (size_t i = 0; i < iso_vals.size(); ++i) {
            if (iso_vals[i] < -1.0 || iso_vals[i] > 1.0)
                throw std::runtime_error("/paraspace/iso value out of range [-1.0, 1.0]");
        }
        for (size_t i = 0; i < clvd_vals.size(); ++i) {
            if (clvd_vals[i] < -0.5 || clvd_vals[i] > 0.5)
                throw std::runtime_error("/paraspace/clvd value out of range [-0.5, 0.5]");
        }

        // 2. Single-pass combo grouping with contiguous-slice fast path.
        const size_t trial_count = static_cast<size_t>(N_trials);
        std::vector<ComboGroup> groups;
        std::unordered_map<CacheKey, size_t, CacheKeyHash> group_of_key;
        size_t last_group = 0;
        for (int t = 0; t < N_trials; ++t) {
            const CacheKey key {f_idx_host[t], loc_idx_host[t], duration_idx_host[t]};
            size_t group_index = 0;
            if (!groups.empty() && groups[last_group].key == key) {
                group_index = last_group;
            } else {
                const auto it = group_of_key.find(key);
                if (it == group_of_key.end()) {
                    group_index = groups.size();
                    groups.push_back(ComboGroup {key, true, t, 1, {}});
                    group_of_key.emplace(key, group_index);
                    last_group = group_index;
                    continue;
                }
                group_index = it->second;
            }

            ComboGroup &group = groups[group_index];
            if (group.is_contiguous && t == group.begin + group.count) {
                ++group.count;
            } else {
                if (group.is_contiguous) {
                    group.indices.reserve(static_cast<size_t>(group.count) + 1);
                    for (int k = 0; k < group.count; ++k)
                        group.indices.push_back(group.begin + k);
                    group.is_contiguous = false;
                }
                group.indices.push_back(t);
                ++group.count;
            }
            last_group = group_index;
        }

        release_vector(loc_idx_host);
        release_vector(f_idx_host);
        release_vector(duration_idx_host);

        bool all_contiguous = true;
        size_t max_group_trials = 0;
        std::vector<CacheKey> combos;
        combos.reserve(groups.size());
        for (const auto &group : groups) {
            combos.push_back(group.key);
            all_contiguous = all_contiguous && group.is_contiguous;
            max_group_trials = std::max(max_group_trials, static_cast<size_t>(group.count));
        }

        // Reuse one [n_mt × 6] buffer when every combo shares the exact same MT sequence.
        const bool shared_mt_grid = has_shared_mt_grid(groups, s_idx_host, d_idx_host, r_idx_host,
                                                       iso_idx_host, clvd_idx_host);
        std::vector<double> mt_shared;
        std::vector<double> mt_combo_buf;
        if (shared_mt_grid && !groups.empty()) {
            build_combo_mt(groups[0], s_idx_host, d_idx_host, r_idx_host, iso_idx_host,
                           clvd_idx_host, strike_vals, dip_vals, rake_vals, iso_vals, clvd_vals,
                           mt_shared);
            release_vector(s_idx_host);
            release_vector(d_idx_host);
            release_vector(r_idx_host);
            release_vector(iso_idx_host);
            release_vector(clvd_idx_host);
        }

        // 3. Read module config from database.h5:/config
        const auto module_names = db_reader.read_string_1d("/config/misfit_modules");
        std::vector<ModuleConfig> modules;
        for (const auto &m : module_names) {
            ModuleConfig mc;
            mc.name = m;
            const std::string base = "/config/" + m + "/";
            mc.op = db_reader.read_string_scalar((base + "operator").c_str());
            mc.is_composed = db_reader.read_int_scalar((base + "is_composed").c_str()) != 0;
            if (!mc.is_composed) {
                if (mc.op != "Xcorr")
                    throw std::runtime_error("unsupported base operator: " + mc.op + " (module " +
                                             mc.name + ")");
                mc.phase = db_reader.read_string_scalar((base + "phase").c_str());
                mc.channel = db_reader.read_string_scalar((base + "channel").c_str());
            } else if (db_reader.group_exists((base + "primitives").c_str())) {
                mc.primitives = db_reader.read_string_1d((base + "primitives").c_str());
            }
            modules.push_back(std::move(mc));
        }

        bool need_psr = false;
        bool need_waveform_scale = false;
        for (const auto &module : modules) {
            need_psr = need_psr || (module.is_composed && module.op == "Psr");
            need_waveform_scale =
                need_waveform_scale || (module.is_composed && module.op == "Polarity");
            for (const auto &primitive : module.primitives) {
                need_psr = need_psr || primitive == "energy" || primitive == "rms";
                need_waveform_scale =
                    need_waveform_scale || primitive == "amp_scale" || primitive == "sign_scale";
            }
        }

        bool has_xcorr_config = false;
        XCorrConfigContract xcorr_config;
        for (const auto &mc : modules) {
            if (mc.is_composed || mc.op != "Xcorr")
                continue;
            if (mc.phase != "P" && mc.phase != "S")
                throw std::runtime_error("XCorr module has unsupported phase: " + mc.name);

            const std::string base = "/config/" + mc.name + "/";
            XCorrConfigContract current {
                mc.name, db_reader.read_double_scalar((base + "max_lag_periods").c_str()),
                db_reader.read_int_1d((base + "band_low").c_str()),
                db_reader.read_int_1d((base + "band_high").c_str()),
                db_reader.read_double_1d((base + "trim").c_str())};
            fm::validate_finite(&current.max_lag_periods, 1, base + "max_lag_periods");
            fm::validate_finite(current.trim.data(), current.trim.size(), base + "trim");
            if (current.max_lag_periods <= 0.0 || current.band_low.empty() ||
                current.band_high.empty() || current.band_low.size() != current.band_high.size() ||
                current.trim.size() != 2)
                throw std::runtime_error("invalid XCorr configuration for module " + mc.name);

            if (!has_xcorr_config) {
                xcorr_config = std::move(current);
                has_xcorr_config = true;
            } else if (current.max_lag_periods != xcorr_config.max_lag_periods ||
                       current.band_low != xcorr_config.band_low ||
                       current.band_high != xcorr_config.band_high ||
                       current.trim != xcorr_config.trim) {
                throw std::runtime_error("XCorr P/S configuration mismatch between " +
                                         xcorr_config.module + " and " + current.module);
            }
        }
        if (!has_xcorr_config)
            throw std::runtime_error("no active XCorr module configured");

        // Read P/S station indices from the first base XCorr module per phase.
        std::string p_data_module, s_data_module;
        for (const auto &module : modules) {
            if (module.is_composed || module.op != "Xcorr")
                continue;
            if (module.phase == "P" && p_data_module.empty())
                p_data_module = module.name;
            if (module.phase == "S" && s_data_module.empty())
                s_data_module = module.name;
        }
        int n_p = 0, n_s = 0;
        std::vector<int> st_idx_vec;
        const std::string p_station_path = "/" + p_data_module + "/station_idx";
        const std::string s_station_path = "/" + s_data_module + "/station_idx";
        if (!p_data_module.empty() && db_reader.group_exists(p_station_path.c_str())) {
            auto p_si = db_reader.read_int_1d(p_station_path.c_str());
            for (auto &v : p_si)
                --v; // 1-based in HDF5 -> 0-based vector index
            n_p = static_cast<int>(p_si.size());
            st_idx_vec.insert(st_idx_vec.end(), p_si.begin(), p_si.end());
        }
        if (!s_data_module.empty() && db_reader.group_exists(s_station_path.c_str())) {
            auto s_si = db_reader.read_int_1d(s_station_path.c_str());
            for (auto &v : s_si)
                --v; // 1-based in HDF5 -> 0-based vector index
            n_s = static_cast<int>(s_si.size());
            st_idx_vec.insert(st_idx_vec.end(), s_si.begin(), s_si.end());
        }
        const size_t phase_count =
            fm::checked_add(static_cast<size_t>(n_p), static_cast<size_t>(n_s), "phase count");
        if (phase_count > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("phase count exceeds INT_MAX");
        const int N_phases = static_cast<int>(phase_count);

        int N_stations = 0;
        for (int s : st_idx_vec)
            if (s + 1 > N_stations)
                N_stations = s + 1;

        auto validate_intermediates = [&](const std::string &root) {
            validate_intermediates_group(status_file, root, modules, n_p, n_s, N_trials, need_psr,
                                         need_waveform_scale);
        };
        fm::recover_intermediates(status_file, validate_intermediates);

        // maxlag = round(max_lag_periods / band_high / dt); window-clamped per combo in DataCache.
        for (int index : xcorr_config.band_low)
            if (index < 1 || static_cast<size_t>(index) > frequency_vals.size())
                throw std::runtime_error("XCorr band_low index out of range");
        for (int index : xcorr_config.band_high)
            if (index < 1 || static_cast<size_t>(index) > frequency_vals.size())
                throw std::runtime_error("XCorr band_high index out of range");
        const double band_high_freq =
            frequency_vals[static_cast<size_t>(xcorr_config.band_high[0] - 1)];
        const auto dt_arr = db_reader.read_double_1d("/station/dt");
        fm::validate_finite(dt_arr.data(), dt_arr.size(), "/station/dt");
        if (dt_arr.empty() || band_high_freq <= 0.0)
            throw std::runtime_error("invalid XCorr sampling or frequency configuration");
        const double dt = dt_arr[0];
        if (dt <= 0.0)
            throw std::runtime_error("station dt must be positive");
        for (int station_index : st_idx_vec) {
            if (station_index < 0 || static_cast<size_t>(station_index) >= dt_arr.size())
                throw std::runtime_error("XCorr station index out of range");
            if (dt_arr[static_cast<size_t>(station_index)] != dt)
                throw std::runtime_error("XCorr P/S sampling interval mismatch");
        }
        const int maxlag = std::max(
            1, static_cast<int>(std::llround(xcorr_config.max_lag_periods / band_high_freq / dt)));

        db_reader.close();

        // 4. Prepare streaming DataCache (per-freq obs cache + GF metadata preflight).
        DataCache cache(maxlag, need_waveform_scale, p_data_module, s_data_module);
        cache.prepare(database_path, combos);

        std::unique_ptr<fm::CudaXcorrExecutor> cuda_executor;
        if (selection.backend == Backend::CUDA) {
            cuda_executor = std::make_unique<fm::CudaXcorrExecutor>(
                phase_count, cache.max_cc_rows(), cache.max_samples(), max_group_trials,
                options.cuda_batch_trials, need_psr, need_waveform_scale, options.precision);
            std::cout << "fm_forward: CUDA batch capacity=" << cuda_executor->batch_capacity()
                      << std::endl;
        }

        // Reusable FP32 host scratch buffers for CPU FP32 path.
        const bool is_cpu_f32 = (selection.backend == Backend::OpenMP &&
                                 options.precision == fm::ComputePrecision::FP32);
        fm::NormalizedComboFP32 norm_f32;
        std::vector<float> mt_shared_f32;
        std::vector<float> mt_combo_f32;
        if (is_cpu_f32 && shared_mt_grid && !groups.empty())
            fm::pack_mt_fp32(mt_shared.data(), mt_shared.size() / 6, mt_shared_f32);

        // Reusable per-combo row-major [N_phases × n_sub] output scratch buffers.
        std::vector<double> cc_max_sub;
        std::vector<int32_t> best_lag_sub;
        std::vector<double> energy_sub;
        std::vector<double> amp_scale_sub;
        std::vector<int8_t> sign_scale_sub;
        std::vector<uint8_t> completed(trial_count, 0);

        double evaluation_ms = 0.0;
        auto evaluate_combo = [&](const ComboGroup &group) {
            const auto started = std::chrono::steady_clock::now();
            const auto [f_idx, loc_idx, duration_idx] = group.key;
            const int n_sub = group.count;
            if (n_sub <= 0)
                throw std::runtime_error("empty trial combo");

            const CacheEntry &entry = cache.load_combo(f_idx, loc_idx, duration_idx);
            if (!entry.valid() || entry.xcorr.cc.empty() || entry.xcorr.synamp.empty() ||
                entry.xcorr.obs_norm2 == nullptr)
                throw std::runtime_error("invalid XCorr cache entry for combo");
            if (entry.xcorr.n_phases != N_phases || entry.xcorr.cc_rows <= 0 ||
                entry.xcorr.maxlag < 0 || entry.xcorr.cc_rows != 2 * entry.xcorr.maxlag + 1)
                throw std::runtime_error("invalid XCorr cache shape for combo");
            if (need_waveform_scale &&
                (entry.waveform.gf.empty() || entry.waveform.n_phases != N_phases ||
                 entry.waveform.n_samples <= 0))
                throw std::runtime_error("invalid waveform cache shape for combo");

            const double *mt_ptr = nullptr;
            if (shared_mt_grid) {
                mt_ptr = mt_shared.data();
            } else {
                build_combo_mt(group, s_idx_host, d_idx_host, r_idx_host, iso_idx_host,
                               clvd_idx_host, strike_vals, dip_vals, rake_vals, iso_vals, clvd_vals,
                               mt_combo_buf);
                mt_ptr = mt_combo_buf.data();
            }

            const int cc_pp = entry.xcorr.cc_rows;
            const int maxlag_e = entry.xcorr.maxlag;
            const size_t combo_output_count =
                fm::checked_mul(phase_count, static_cast<size_t>(n_sub), "combo XCorr output");
            if (combo_output_count > static_cast<size_t>(std::numeric_limits<int>::max()))
                throw std::runtime_error("combo XCorr work-item count exceeds INT_MAX");

            cc_max_sub.resize(combo_output_count);
            best_lag_sub.resize(combo_output_count);
            if (need_psr)
                energy_sub.resize(combo_output_count);
            if (need_waveform_scale) {
                amp_scale_sub.resize(combo_output_count);
                sign_scale_sub.resize(combo_output_count);
            }

            if (selection.backend == Backend::CUDA) {
                const std::string combo_context = "combo freq=" + std::to_string(f_idx) +
                                                  " location=" + std::to_string(loc_idx) +
                                                  " duration=" + std::to_string(duration_idx);
                cuda_executor->evaluate(
                    mt_ptr, entry.xcorr.cc.data(), entry.xcorr.synamp.data(), entry.xcorr.obs_norm2,
                    need_waveform_scale ? entry.waveform.gf.data() : nullptr, cc_max_sub.data(),
                    best_lag_sub.data(), need_psr ? energy_sub.data() : nullptr,
                    need_waveform_scale ? amp_scale_sub.data() : nullptr,
                    need_waveform_scale ? sign_scale_sub.data() : nullptr,
                    static_cast<size_t>(n_sub), static_cast<size_t>(cc_pp),
                    need_waveform_scale ? static_cast<size_t>(entry.waveform.n_samples) : 0,
                    maxlag_e, combo_context, shared_mt_grid);
            } else if (is_cpu_f32) {
                const float *mt_f32_ptr = nullptr;
                if (shared_mt_grid) {
                    mt_f32_ptr = mt_shared_f32.data();
                } else {
                    fm::pack_mt_fp32(mt_ptr, static_cast<size_t>(n_sub), mt_combo_f32);
                    mt_f32_ptr = mt_combo_f32.data();
                }
                fm::normalize_combo_fp32(
                    entry.xcorr.cc.data(), entry.xcorr.synamp.data(), entry.xcorr.obs_norm2,
                    need_waveform_scale ? entry.waveform.gf.data() : nullptr, phase_count,
                    static_cast<size_t>(cc_pp),
                    need_waveform_scale ? static_cast<size_t>(entry.waveform.n_samples) : 0,
                    norm_f32);
                fm::launch_xcorr_openmp_f32(mt_f32_ptr, norm_f32.cc.data(), norm_f32.synamp.data(),
                                            norm_f32.syn_scale.data(), norm_f32.obs_valid.data(),
                                            cc_max_sub.data(), best_lag_sub.data(),
                                            need_psr ? energy_sub.data() : nullptr, N_phases, n_sub,
                                            cc_pp, maxlag_e);
                if (need_waveform_scale)
                    fm::launch_waveform_openmp_f32(mt_f32_ptr, norm_f32.gf.data(),
                                                   norm_f32.gf_scale.data(), amp_scale_sub.data(),
                                                   sign_scale_sub.data(), N_phases, n_sub,
                                                   entry.waveform.n_samples);
            } else {
                fm::launch_xcorr_openmp(mt_ptr, entry.xcorr.cc.data(), entry.xcorr.synamp.data(),
                                        entry.xcorr.obs_norm2, cc_max_sub.data(),
                                        best_lag_sub.data(), need_psr ? energy_sub.data() : nullptr,
                                        N_phases, n_sub, cc_pp, maxlag_e);
                if (need_waveform_scale)
                    fm::launch_waveform_openmp(mt_ptr, entry.waveform.gf.data(),
                                               amp_scale_sub.data(), sign_scale_sub.data(),
                                               N_phases, n_sub, entry.waveform.n_samples);
            }

            evaluation_ms += std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - started)
                                 .count();
        };

        // 5-7. Execute and atomically commit status_N.h5:/intermediates.
        if (all_contiguous) {
            // Fast path: stream each contiguous combo directly via HDF5 hyperslab writes.
            auto streaming_writer = [&](const std::string &root) {
                // Cleanup guard declared before dataset handles so handles close before deletion.
                TempGroupCleanupGuard cleanup(status_file, root);
                std::vector<CanonicalWriter> writers;

                status_file.create_group(root.c_str());
                std::set<std::string> created_keys;
                for (const auto &module : modules) {
                    if (module.is_composed)
                        continue;
                    const std::string key = intermediate_key(module);
                    if (!created_keys.insert(key).second)
                        continue;
                    const int n_ph = module.phase == "P" ? n_p : n_s;
                    if (n_ph == 0)
                        continue;
                    const std::string group = root + "/" + key;
                    status_file.create_group(group.c_str());

                    CanonicalWriter w;
                    w.phase = module.phase;
                    w.cc.create(status_file.file_id, (group + "/cc_max").c_str(), H5T_NATIVE_DOUBLE,
                                n_ph, N_trials);
                    w.lag.create(status_file.file_id, (group + "/best_lag").c_str(),
                                 H5T_NATIVE_INT32, n_ph, N_trials);
                    if (need_psr)
                        w.energy.create(status_file.file_id, (group + "/syn_energy").c_str(),
                                        H5T_NATIVE_DOUBLE, n_ph, N_trials);
                    if (need_waveform_scale) {
                        w.amp.create(status_file.file_id, (group + "/amp_scale").c_str(),
                                     H5T_NATIVE_DOUBLE, n_ph, N_trials);
                        w.sign.create(status_file.file_id, (group + "/sign_scale").c_str(),
                                      H5T_NATIVE_INT8, n_ph, N_trials);
                    }
                    writers.push_back(std::move(w));
                }

                for (const auto &group : groups) {
                    evaluate_combo(group);
                    const hsize_t col_offset = static_cast<hsize_t>(group.begin);
                    const hsize_t col_count = static_cast<hsize_t>(group.count);
                    const size_t s_offset =
                        static_cast<size_t>(n_p) * static_cast<size_t>(group.count);

                    for (auto &w : writers) {
                        const size_t offset = w.phase == "P" ? 0 : s_offset;
                        w.cc.write_columns(cc_max_sub.data() + offset, H5T_NATIVE_DOUBLE,
                                           col_offset, col_count);
                        w.lag.write_columns(best_lag_sub.data() + offset, H5T_NATIVE_INT32,
                                            col_offset, col_count);
                        if (need_psr)
                            w.energy.write_columns(energy_sub.data() + offset, H5T_NATIVE_DOUBLE,
                                                   col_offset, col_count);
                        if (need_waveform_scale) {
                            w.amp.write_columns(amp_scale_sub.data() + offset, H5T_NATIVE_DOUBLE,
                                                col_offset, col_count);
                            w.sign.write_columns(sign_scale_sub.data() + offset, H5T_NATIVE_INT8,
                                                 col_offset, col_count);
                        }
                    }

                    for (int si = 0; si < group.count; ++si)
                        fm::mark_trial_completed(completed, static_cast<size_t>(group.begin + si));
                }

                fm::validate_trials_completed(completed);
                for (auto &w : writers)
                    w.close();
                cleanup.dismiss();
            };
            fm::commit_intermediates(status_file, streaming_writer, validate_intermediates);
        } else {
            // Fallback path for shuffled/non-contiguous trials: buffer full arrays and scatter.
            const size_t p_output_count =
                n_p > 0 ? fm::checked_mul(static_cast<size_t>(n_p), trial_count, "P output") : 0;
            const size_t s_output_count =
                n_s > 0 ? fm::checked_mul(static_cast<size_t>(n_s), trial_count, "S output") : 0;
            std::vector<double> cc_max_p(p_output_count, 0.0);
            std::vector<int32_t> best_lag_p(p_output_count, 0);
            std::vector<double> cc_max_s(s_output_count, 0.0);
            std::vector<int32_t> best_lag_s(s_output_count, 0);
            std::vector<double> syn_energy_p(need_psr ? p_output_count : 0, 0.0);
            std::vector<double> syn_energy_s(need_psr ? s_output_count : 0, 0.0);
            std::vector<double> amp_scale_p(need_waveform_scale ? p_output_count : 0, 0.0);
            std::vector<int8_t> sign_scale_p(need_waveform_scale ? p_output_count : 0, 0);
            std::vector<double> amp_scale_s(need_waveform_scale ? s_output_count : 0, 0.0);
            std::vector<int8_t> sign_scale_s(need_waveform_scale ? s_output_count : 0, 0);

            for (const auto &group : groups) {
                evaluate_combo(group);
                const size_t n_sub = static_cast<size_t>(group.count);
                for (int ph = 0; ph < N_phases; ++ph) {
                    const size_t src_base = static_cast<size_t>(ph) * n_sub;
                    if (ph < n_p) {
                        const size_t row_base = static_cast<size_t>(ph) * trial_count;
                        for (int si = 0; si < group.count; ++si) {
                            const size_t trial_index = static_cast<size_t>(
                                group.is_contiguous ? group.begin + si : group.indices[si]);
                            const size_t src = src_base + static_cast<size_t>(si);
                            const size_t dst = row_base + trial_index;
                            cc_max_p[dst] = cc_max_sub[src];
                            best_lag_p[dst] = best_lag_sub[src];
                            if (need_psr)
                                syn_energy_p[dst] = energy_sub[src];
                            if (need_waveform_scale) {
                                amp_scale_p[dst] = amp_scale_sub[src];
                                sign_scale_p[dst] = sign_scale_sub[src];
                            }
                        }
                    } else {
                        const size_t row_base = static_cast<size_t>(ph - n_p) * trial_count;
                        for (int si = 0; si < group.count; ++si) {
                            const size_t trial_index = static_cast<size_t>(
                                group.is_contiguous ? group.begin + si : group.indices[si]);
                            const size_t src = src_base + static_cast<size_t>(si);
                            const size_t dst = row_base + trial_index;
                            cc_max_s[dst] = cc_max_sub[src];
                            best_lag_s[dst] = best_lag_sub[src];
                            if (need_psr)
                                syn_energy_s[dst] = energy_sub[src];
                            if (need_waveform_scale) {
                                amp_scale_s[dst] = amp_scale_sub[src];
                                sign_scale_s[dst] = sign_scale_sub[src];
                            }
                        }
                    }
                }
                for (int si = 0; si < group.count; ++si) {
                    const size_t trial_index = static_cast<size_t>(
                        group.is_contiguous ? group.begin + si : group.indices[si]);
                    fm::mark_trial_completed(completed, trial_index);
                }
            }

            fm::validate_trials_completed(completed);

            auto write_intermediates = [&](const std::string &root) {
                status_file.create_group(root.c_str());
                auto write_xcorr_inter = [&](const std::string &key, const std::vector<double> &cc,
                                             const std::vector<int32_t> &lag,
                                             const std::vector<double> *energy,
                                             const std::vector<double> *amplitude,
                                             const std::vector<int8_t> *sign, int n_ph) {
                    if (n_ph == 0)
                        return;
                    const std::string group = root + "/" + key;
                    status_file.create_group(group.c_str());
                    status_file.write_double_2d((group + "/cc_max").c_str(), cc.data(), n_ph,
                                                N_trials);
                    status_file.write_int32_2d((group + "/best_lag").c_str(), lag.data(), n_ph,
                                               N_trials);
                    if (energy)
                        status_file.write_double_2d((group + "/syn_energy").c_str(), energy->data(),
                                                    n_ph, N_trials);
                    if (amplitude && sign) {
                        status_file.write_double_2d((group + "/amp_scale").c_str(),
                                                    amplitude->data(), n_ph, N_trials);
                        status_file.write_int8_2d((group + "/sign_scale").c_str(), sign->data(),
                                                  n_ph, N_trials);
                    }
                };

                std::set<std::string> written_keys;
                for (const auto &module : modules) {
                    if (module.is_composed)
                        continue;
                    const std::string key = intermediate_key(module);
                    if (!written_keys.insert(key).second)
                        continue;
                    if (module.op == "Xcorr" && module.phase == "P")
                        write_xcorr_inter(key, cc_max_p, best_lag_p,
                                          need_psr ? &syn_energy_p : nullptr,
                                          need_waveform_scale ? &amp_scale_p : nullptr,
                                          need_waveform_scale ? &sign_scale_p : nullptr, n_p);
                    else if (module.op == "Xcorr" && module.phase == "S")
                        write_xcorr_inter(key, cc_max_s, best_lag_s,
                                          need_psr ? &syn_energy_s : nullptr,
                                          need_waveform_scale ? &amp_scale_s : nullptr,
                                          need_waveform_scale ? &sign_scale_s : nullptr, n_s);
                }
            };
            fm::commit_intermediates(status_file, write_intermediates, validate_intermediates);
        }

        if (!shared_mt_grid) {
            release_vector(s_idx_host);
            release_vector(d_idx_host);
            release_vector(r_idx_host);
            release_vector(iso_idx_host);
            release_vector(clvd_idx_host);
        }

        status_file.close();
        cache.release_all();

        if (cuda_executor) {
            const fm::CudaTimings &timings = cuda_executor->timings();
            std::cout << "fm_forward: CUDA timing ms context=" << selection.cuda_context_ms
                      << " allocation=" << timings.initialization_ms << " h2d=" << timings.h2d_ms
                      << " kernel=" << timings.kernel_ms << " d2h=" << timings.d2h_ms << std::endl;
        }
        const double total_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - forward_started)
                                    .count();
        std::cout << "fm_forward: timing ms evaluation=" << evaluation_ms << " total=" << total_ms
                  << " (streaming=" << (all_contiguous ? 1 : 0)
                  << ", shared_mt=" << (shared_mt_grid ? 1 : 0) << ")" << std::endl;

        std::cout << "fm_forward: " << N_trials << " trials × " << combos.size() << " combos -> "
                  << N_phases << " phases, " << N_stations << " stations"
                  << " (intermediates written)" << std::endl;

    } catch (const std::exception &e) {
        std::cerr << "fm_forward error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
