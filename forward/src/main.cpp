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
    std::string intermediate_key;
    bool is_composed;
    std::vector<std::string> primitives;
};

struct XCorrGroupSpec {
    std::string key;
    std::string data_module;
    std::string phase;
    std::string channel;
    double max_lag_periods = 0.0;
    std::vector<int> band_low;
    std::vector<int> band_high;
    std::vector<double> trim;
    int n_phases = 0;
    double dt = 0.0;
    std::vector<int> maxlag_by_band;
};

struct ComboGroup {
    CacheKey key;
    bool is_contiguous = true;
    int begin = 0;
    int count = 0;
    std::vector<int> indices; // populated only when !is_contiguous
};

struct CanonicalWriter {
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

struct GroupBuffers {
    std::vector<double> cc_max;
    std::vector<int32_t> best_lag;
    std::vector<double> syn_energy;
    std::vector<double> amp_scale;
    std::vector<int8_t> sign_scale;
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
    if (!module.intermediate_key.empty())
        return module.intermediate_key;
    std::string key = module.op + module.phase;
    if (!module.channel.empty())
        key += "_" + module.channel;
    return key;
}

void validate_intermediates_group(Hdf5Handle &file, const std::string &root,
                                  const std::vector<XCorrGroupSpec> &active_groups, int n_trials,
                                  bool need_psr, bool need_waveform_scale) {
    if (!file.group_exists(root.c_str()))
        throw std::runtime_error(root + ": group does not exist");

    for (const auto &spec : active_groups) {
        const std::string group = root + "/" + spec.key;
        if (!file.group_exists(group.c_str()))
            throw std::runtime_error(group + ": group does not exist");
        file.validate_dataset_2d((group + "/cc_max").c_str(), H5T_NATIVE_DOUBLE, spec.n_phases,
                                 n_trials);
        file.validate_dataset_2d((group + "/best_lag").c_str(), H5T_NATIVE_INT32, spec.n_phases,
                                 n_trials);
        if (need_psr)
            file.validate_dataset_2d((group + "/syn_energy").c_str(), H5T_NATIVE_DOUBLE,
                                     spec.n_phases, n_trials);
        if (need_waveform_scale) {
            file.validate_dataset_2d((group + "/amp_scale").c_str(), H5T_NATIVE_DOUBLE,
                                     spec.n_phases, n_trials);
            file.validate_dataset_2d((group + "/sign_scale").c_str(), H5T_NATIVE_INT8,
                                     spec.n_phases, n_trials);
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
                if (db_reader.group_exists((base + "intermediate_key").c_str()))
                    mc.intermediate_key =
                        db_reader.read_string_scalar((base + "intermediate_key").c_str());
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

        // Group Level 1 XCorr modules by canonical intermediate key.
        // Modules sharing the same key must share identical configuration; distinct keys are
        // evaluated completely independently (different phase, bands, trims, maxlags, windows).
        const auto dt_arr = db_reader.read_double_1d("/station/dt");
        fm::validate_finite(dt_arr.data(), dt_arr.size(), "/station/dt");
        if (dt_arr.empty())
            throw std::runtime_error("invalid XCorr sampling configuration: /station/dt is empty");

        std::vector<XCorrGroupSpec> all_groups;
        std::unordered_map<std::string, size_t> group_pos;
        for (const auto &mc : modules) {
            if (mc.is_composed || mc.op != "Xcorr")
                continue;
            if (mc.phase != "P" && mc.phase != "S")
                throw std::runtime_error("XCorr module has unsupported phase: " + mc.name);

            const std::string base = "/config/" + mc.name + "/";
            const double max_lag_periods =
                db_reader.read_double_scalar((base + "max_lag_periods").c_str());
            const auto band_low = db_reader.read_int_1d((base + "band_low").c_str());
            const auto band_high = db_reader.read_int_1d((base + "band_high").c_str());
            const auto trim = db_reader.read_double_1d((base + "trim").c_str());
            fm::validate_finite(&max_lag_periods, 1, base + "max_lag_periods");
            fm::validate_finite(trim.data(), trim.size(), base + "trim");
            if (max_lag_periods <= 0.0 || band_low.empty() || band_high.empty() ||
                band_low.size() != band_high.size() || trim.size() != 2)
                throw std::runtime_error("invalid XCorr configuration for module " + mc.name);
            for (int index : band_low)
                if (index < 1 || static_cast<size_t>(index) > frequency_vals.size())
                    throw std::runtime_error("XCorr band_low index out of range for " + mc.name);
            for (int index : band_high) {
                if (index < 1 || static_cast<size_t>(index) > frequency_vals.size())
                    throw std::runtime_error("XCorr band_high index out of range for " + mc.name);
                if (frequency_vals[static_cast<size_t>(index - 1)] <= 0.0)
                    throw std::runtime_error("XCorr band_high frequency must be positive for " +
                                             mc.name);
            }

            const std::string key = intermediate_key(mc);
            auto it = group_pos.find(key);
            if (it == group_pos.end()) {
                XCorrGroupSpec spec;
                spec.key = key;
                spec.data_module = mc.name;
                spec.phase = mc.phase;
                spec.channel = mc.channel;
                spec.max_lag_periods = max_lag_periods;
                spec.band_low = band_low;
                spec.band_high = band_high;
                spec.trim = trim;
                group_pos.emplace(key, all_groups.size());
                all_groups.push_back(std::move(spec));
            } else {
                const XCorrGroupSpec &existing = all_groups[it->second];
                if (existing.phase != mc.phase || existing.channel != mc.channel ||
                    existing.max_lag_periods != max_lag_periods || existing.band_low != band_low ||
                    existing.band_high != band_high || existing.trim != trim) {
                    throw std::runtime_error("XCorr configuration mismatch within group '" + key +
                                             "' between " + existing.data_module + " and " +
                                             mc.name);
                }
            }
        }
        if (all_groups.empty())
            throw std::runtime_error("no active XCorr module configured");

        size_t max_bands = 1;
        for (const auto &spec : all_groups)
            max_bands = std::max(max_bands, spec.band_high.size());
        for (const auto &spec : all_groups) {
            if (spec.band_high.size() != 1 && spec.band_high.size() != max_bands)
                throw std::runtime_error("incompatible candidate band count for group '" +
                                         spec.key + "'");
        }
        for (const auto &combo : combos) {
            const int f_idx = std::get<0>(combo);
            if (f_idx < 1 || static_cast<size_t>(f_idx) > max_bands)
                throw std::runtime_error("trial freq_idx " + std::to_string(f_idx) +
                                         " exceeds configured candidate bands " +
                                         std::to_string(max_bands));
        }

        std::vector<XCorrGroupSpec> active_groups;
        std::set<int> all_station_indices;
        size_t total_phase_count = 0;
        size_t max_group_phases = 0;
        for (auto &spec : all_groups) {
            const std::string station_path = "/" + spec.data_module + "/station_idx";
            if (!db_reader.group_exists(station_path.c_str()))
                continue;
            auto si_vec = db_reader.read_int_1d(station_path.c_str());
            if (si_vec.empty())
                continue;
            for (auto &v : si_vec)
                --v; // 1-based in HDF5 -> 0-based
            const int first_si = si_vec[0];
            if (first_si < 0 || static_cast<size_t>(first_si) >= dt_arr.size())
                throw std::runtime_error("XCorr station index out of range for group '" + spec.key +
                                         "'");
            const double group_dt = dt_arr[static_cast<size_t>(first_si)];
            if (group_dt <= 0.0)
                throw std::runtime_error("station dt must be positive for group '" + spec.key +
                                         "'");
            for (int station_index : si_vec) {
                if (station_index < 0 || static_cast<size_t>(station_index) >= dt_arr.size())
                    throw std::runtime_error("XCorr station index out of range for group '" +
                                             spec.key + "'");
                if (dt_arr[static_cast<size_t>(station_index)] != group_dt)
                    throw std::runtime_error("XCorr sampling interval mismatch in group '" +
                                             spec.key + "'");
                all_station_indices.insert(station_index);
            }
            spec.n_phases = static_cast<int>(si_vec.size());
            spec.dt = group_dt;
            spec.maxlag_by_band.reserve(spec.band_high.size());
            for (int bh_idx : spec.band_high) {
                const double band_high_freq = frequency_vals[static_cast<size_t>(bh_idx - 1)];
                spec.maxlag_by_band.push_back(
                    std::max(1, static_cast<int>(std::llround(spec.max_lag_periods /
                                                              band_high_freq / spec.dt))));
            }
            total_phase_count = fm::checked_add(
                total_phase_count, static_cast<size_t>(spec.n_phases), "total phase count");
            max_group_phases = std::max(max_group_phases, static_cast<size_t>(spec.n_phases));
            active_groups.push_back(std::move(spec));
        }
        if (active_groups.empty())
            throw std::runtime_error("no non-empty XCorr groups found in database");
        if (total_phase_count > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("phase count exceeds INT_MAX");
        const int N_phases = static_cast<int>(total_phase_count);
        const int N_stations = static_cast<int>(all_station_indices.size());

        auto validate_intermediates = [&](const std::string &root) {
            validate_intermediates_group(status_file, root, active_groups, N_trials, need_psr,
                                         need_waveform_scale);
        };
        fm::recover_intermediates(status_file, validate_intermediates);

        db_reader.close();

        // 4. Prepare one streaming DataCache per independent XCorr group.
        std::vector<std::unique_ptr<DataCache>> caches;
        caches.reserve(active_groups.size());
        size_t max_cc_rows = 0;
        size_t max_samples = 0;
        for (const auto &spec : active_groups) {
            auto cache = std::make_unique<DataCache>(spec.data_module, spec.maxlag_by_band,
                                                     need_waveform_scale);
            cache->prepare(database_path, combos);
            if (cache->n_phases() != spec.n_phases)
                throw std::runtime_error("XCorr channel_id / station_idx mismatch in group '" +
                                         spec.key + "'");
            max_cc_rows = std::max(max_cc_rows, cache->max_cc_rows());
            max_samples = std::max(max_samples, cache->max_samples());
            caches.push_back(std::move(cache));
        }

        std::unique_ptr<fm::CudaXcorrExecutor> cuda_executor;
        if (selection.backend == Backend::CUDA) {
            cuda_executor = std::make_unique<fm::CudaXcorrExecutor>(
                max_group_phases, max_cc_rows, max_samples, max_group_trials,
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

        // Reusable per-(combo, group) row-major [g.n_phases × n_sub] output scratch buffers.
        std::vector<double> cc_max_sub;
        std::vector<int32_t> best_lag_sub;
        std::vector<double> energy_sub;
        std::vector<double> amp_scale_sub;
        std::vector<int8_t> sign_scale_sub;
        std::vector<uint8_t> completed(trial_count, 0);

        double evaluation_ms = 0.0;
        auto resolve_combo_mt = [&](const ComboGroup &group) -> const double * {
            if (shared_mt_grid)
                return mt_shared.data();
            build_combo_mt(group, s_idx_host, d_idx_host, r_idx_host, iso_idx_host, clvd_idx_host,
                           strike_vals, dip_vals, rake_vals, iso_vals, clvd_vals, mt_combo_buf);
            return mt_combo_buf.data();
        };

        auto evaluate_combo_group = [&](const ComboGroup &group, size_t g_idx,
                                        const double *mt_ptr) {
            const auto started = std::chrono::steady_clock::now();
            const auto [f_idx, loc_idx, duration_idx] = group.key;
            const int n_sub = group.count;
            if (n_sub <= 0)
                throw std::runtime_error("empty trial combo");

            const XCorrGroupSpec &spec = active_groups[g_idx];
            const CacheEntry &entry = caches[g_idx]->load_combo(f_idx, loc_idx, duration_idx);
            if (!entry.valid() || entry.xcorr.cc.empty() || entry.xcorr.synamp.empty() ||
                entry.xcorr.obs_norm2 == nullptr)
                throw std::runtime_error("invalid XCorr cache entry for group '" + spec.key + "'");
            if (entry.xcorr.n_phases != spec.n_phases || entry.xcorr.cc_rows <= 0 ||
                entry.xcorr.maxlag < 0 || entry.xcorr.cc_rows != 2 * entry.xcorr.maxlag + 1)
                throw std::runtime_error("invalid XCorr cache shape for group '" + spec.key + "'");
            if (need_waveform_scale &&
                (entry.waveform.gf.empty() || entry.waveform.n_phases != spec.n_phases ||
                 entry.waveform.n_samples <= 0))
                throw std::runtime_error("invalid waveform cache shape for group '" + spec.key +
                                         "'");

            const int cc_pp = entry.xcorr.cc_rows;
            const int maxlag_e = entry.xcorr.maxlag;
            const size_t group_phases = static_cast<size_t>(spec.n_phases);
            const size_t combo_output_count =
                fm::checked_mul(group_phases, static_cast<size_t>(n_sub), "combo XCorr output");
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
                const std::string combo_context = "group=" + spec.key +
                                                  " combo freq=" + std::to_string(f_idx) +
                                                  " location=" + std::to_string(loc_idx) +
                                                  " duration=" + std::to_string(duration_idx);
                cuda_executor->evaluate(
                    mt_ptr, entry.xcorr.cc.data(), entry.xcorr.synamp.data(), entry.xcorr.obs_norm2,
                    need_waveform_scale ? entry.waveform.gf.data() : nullptr, cc_max_sub.data(),
                    best_lag_sub.data(), need_psr ? energy_sub.data() : nullptr,
                    need_waveform_scale ? amp_scale_sub.data() : nullptr,
                    need_waveform_scale ? sign_scale_sub.data() : nullptr, group_phases,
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
                    need_waveform_scale ? entry.waveform.gf.data() : nullptr, group_phases,
                    static_cast<size_t>(cc_pp),
                    need_waveform_scale ? static_cast<size_t>(entry.waveform.n_samples) : 0,
                    norm_f32);
                fm::launch_xcorr_openmp_f32(mt_f32_ptr, norm_f32.cc.data(), norm_f32.synamp.data(),
                                            norm_f32.syn_scale.data(), norm_f32.obs_valid.data(),
                                            cc_max_sub.data(), best_lag_sub.data(),
                                            need_psr ? energy_sub.data() : nullptr, spec.n_phases,
                                            n_sub, cc_pp, maxlag_e);
                if (need_waveform_scale)
                    fm::launch_waveform_openmp_f32(mt_f32_ptr, norm_f32.gf.data(),
                                                   norm_f32.gf_scale.data(), amp_scale_sub.data(),
                                                   sign_scale_sub.data(), spec.n_phases, n_sub,
                                                   entry.waveform.n_samples);
            } else {
                fm::launch_xcorr_openmp(mt_ptr, entry.xcorr.cc.data(), entry.xcorr.synamp.data(),
                                        entry.xcorr.obs_norm2, cc_max_sub.data(),
                                        best_lag_sub.data(), need_psr ? energy_sub.data() : nullptr,
                                        spec.n_phases, n_sub, cc_pp, maxlag_e);
                if (need_waveform_scale)
                    fm::launch_waveform_openmp(mt_ptr, entry.waveform.gf.data(),
                                               amp_scale_sub.data(), sign_scale_sub.data(),
                                               spec.n_phases, n_sub, entry.waveform.n_samples);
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
                std::vector<CanonicalWriter> writers(active_groups.size());

                status_file.create_group(root.c_str());
                for (size_t g_idx = 0; g_idx < active_groups.size(); ++g_idx) {
                    const XCorrGroupSpec &spec = active_groups[g_idx];
                    const std::string group = root + "/" + spec.key;
                    status_file.create_group(group.c_str());

                    CanonicalWriter &w = writers[g_idx];
                    w.cc.create(status_file.file_id, (group + "/cc_max").c_str(), H5T_NATIVE_DOUBLE,
                                spec.n_phases, N_trials);
                    w.lag.create(status_file.file_id, (group + "/best_lag").c_str(),
                                 H5T_NATIVE_INT32, spec.n_phases, N_trials);
                    if (need_psr)
                        w.energy.create(status_file.file_id, (group + "/syn_energy").c_str(),
                                        H5T_NATIVE_DOUBLE, spec.n_phases, N_trials);
                    if (need_waveform_scale) {
                        w.amp.create(status_file.file_id, (group + "/amp_scale").c_str(),
                                     H5T_NATIVE_DOUBLE, spec.n_phases, N_trials);
                        w.sign.create(status_file.file_id, (group + "/sign_scale").c_str(),
                                      H5T_NATIVE_INT8, spec.n_phases, N_trials);
                    }
                }

                for (const auto &group : groups) {
                    const double *mt_ptr = resolve_combo_mt(group);
                    const hsize_t col_offset = static_cast<hsize_t>(group.begin);
                    const hsize_t col_count = static_cast<hsize_t>(group.count);

                    for (size_t g_idx = 0; g_idx < active_groups.size(); ++g_idx) {
                        evaluate_combo_group(group, g_idx, mt_ptr);
                        CanonicalWriter &w = writers[g_idx];
                        w.cc.write_columns(cc_max_sub.data(), H5T_NATIVE_DOUBLE, col_offset,
                                           col_count);
                        w.lag.write_columns(best_lag_sub.data(), H5T_NATIVE_INT32, col_offset,
                                            col_count);
                        if (need_psr)
                            w.energy.write_columns(energy_sub.data(), H5T_NATIVE_DOUBLE, col_offset,
                                                   col_count);
                        if (need_waveform_scale) {
                            w.amp.write_columns(amp_scale_sub.data(), H5T_NATIVE_DOUBLE, col_offset,
                                                col_count);
                            w.sign.write_columns(sign_scale_sub.data(), H5T_NATIVE_INT8, col_offset,
                                                 col_count);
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
            std::vector<GroupBuffers> buffers(active_groups.size());
            for (size_t g_idx = 0; g_idx < active_groups.size(); ++g_idx) {
                const size_t output_count =
                    fm::checked_mul(static_cast<size_t>(active_groups[g_idx].n_phases), trial_count,
                                    "group output");
                buffers[g_idx].cc_max.assign(output_count, 0.0);
                buffers[g_idx].best_lag.assign(output_count, 0);
                if (need_psr)
                    buffers[g_idx].syn_energy.assign(output_count, 0.0);
                if (need_waveform_scale) {
                    buffers[g_idx].amp_scale.assign(output_count, 0.0);
                    buffers[g_idx].sign_scale.assign(output_count, 0);
                }
            }

            for (const auto &group : groups) {
                const double *mt_ptr = resolve_combo_mt(group);
                const size_t n_sub = static_cast<size_t>(group.count);
                for (size_t g_idx = 0; g_idx < active_groups.size(); ++g_idx) {
                    evaluate_combo_group(group, g_idx, mt_ptr);
                    const int n_ph = active_groups[g_idx].n_phases;
                    GroupBuffers &buf = buffers[g_idx];
                    for (int ph = 0; ph < n_ph; ++ph) {
                        const size_t src_base = static_cast<size_t>(ph) * n_sub;
                        const size_t row_base = static_cast<size_t>(ph) * trial_count;
                        for (int si = 0; si < group.count; ++si) {
                            const size_t trial_index = static_cast<size_t>(
                                group.is_contiguous ? group.begin + si : group.indices[si]);
                            const size_t src = src_base + static_cast<size_t>(si);
                            const size_t dst = row_base + trial_index;
                            buf.cc_max[dst] = cc_max_sub[src];
                            buf.best_lag[dst] = best_lag_sub[src];
                            if (need_psr)
                                buf.syn_energy[dst] = energy_sub[src];
                            if (need_waveform_scale) {
                                buf.amp_scale[dst] = amp_scale_sub[src];
                                buf.sign_scale[dst] = sign_scale_sub[src];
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
                for (size_t g_idx = 0; g_idx < active_groups.size(); ++g_idx) {
                    const XCorrGroupSpec &spec = active_groups[g_idx];
                    const GroupBuffers &buf = buffers[g_idx];
                    const std::string group = root + "/" + spec.key;
                    status_file.create_group(group.c_str());
                    status_file.write_double_2d((group + "/cc_max").c_str(), buf.cc_max.data(),
                                                spec.n_phases, N_trials);
                    status_file.write_int32_2d((group + "/best_lag").c_str(), buf.best_lag.data(),
                                               spec.n_phases, N_trials);
                    if (need_psr)
                        status_file.write_double_2d((group + "/syn_energy").c_str(),
                                                    buf.syn_energy.data(), spec.n_phases, N_trials);
                    if (need_waveform_scale) {
                        status_file.write_double_2d((group + "/amp_scale").c_str(),
                                                    buf.amp_scale.data(), spec.n_phases, N_trials);
                        status_file.write_int8_2d((group + "/sign_scale").c_str(),
                                                  buf.sign_scale.data(), spec.n_phases, N_trials);
                    }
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
        for (auto &cache : caches)
            cache->release_all();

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
                  << ", shared_mt=" << (shared_mt_grid ? 1 : 0)
                  << ", groups=" << active_groups.size() << ")" << std::endl;

        std::cout << "fm_forward: " << N_trials << " trials × " << combos.size() << " combos -> "
                  << active_groups.size() << " groups, " << N_phases << " phases, " << N_stations
                  << " stations (intermediates written)" << std::endl;

    } catch (const std::exception &e) {
        std::cerr << "fm_forward error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
