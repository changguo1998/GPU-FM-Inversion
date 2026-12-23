#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <hdf5.h>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

#include "backends/cuda_runtime.h"
#include "backends/device.h"
#include "data_cache.h"
#include "hdf5_io.h"
#include "kernels/fp32_norm.h"
#include "kernels/waveform_kernel.h"
#include "kernels/xcorr_kernel.h"
#include "mt_utils.h"
#include "validation.h"

// main — forward stage entry point:
//   forward [--backend auto|cpu|cuda] [--precision fp64|fp32] [--cuda-batch-trials N]
//           [--stream-stdout] <database.h5> <plan_N.h5> [<intermediates_N.h5>]
// Reads compact /plan axes, applies Gaussian STF convolution on the fly, runs
// XCorr/waveform kernels, and either streams FMSTRM01 frames to stdout or
// atomically writes immutable intermediates_N.h5.

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
              "FMSTRM01 binary stream requires a little-endian host");

constexpr char STREAM_MAGIC[8] = {'F', 'M', 'S', 'T', 'R', 'M', '0', '1'};
constexpr uint32_t STREAM_VERSION = 1u;
constexpr uint32_t STREAM_COMBO_TAG = 0x434D424Fu; // "CMBO"
constexpr uint32_t STREAM_END_TAG = 0x454E4453u;   // "ENDS"

void write_all(int fd, const void *data, size_t nbytes) {
    const uint8_t *ptr = static_cast<const uint8_t *>(data);
    size_t remaining = nbytes;
    while (remaining > 0) {
        const ssize_t written = ::write(fd, ptr, remaining);
        if (written < 0) {
            if (errno == EINTR)
                continue;
            throw std::runtime_error(std::string("stream write failed: ") + std::strerror(errno));
        }
        if (written == 0)
            throw std::runtime_error("stream write returned 0 bytes");
        ptr += static_cast<size_t>(written);
        remaining -= static_cast<size_t>(written);
    }
}

template <typename T> void write_pod(int fd, const T &value) {
    write_all(fd, &value, sizeof(T));
}

struct ModuleConfig {
    std::string name;
    std::string op;      // "Xcorr" / "Expression"
    std::string phase;   // "P" / "S"
    std::string channel; // "" or "H"/"V"
    std::string intermediate_key;
    bool is_composed = false;
    std::vector<std::string> primitives;
};

enum class LagStorageType : uint8_t { Int8 = 1, Int16 = 2, Int32 = 3 };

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
    LagStorageType lag_type = LagStorageType::Int32;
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

class TempFileCleanupGuard {
  public:
    explicit TempFileCleanupGuard(std::string path) : path_(std::move(path)) {
    }
    TempFileCleanupGuard(const TempFileCleanupGuard &) = delete;
    TempFileCleanupGuard &operator=(const TempFileCleanupGuard &) = delete;
    ~TempFileCleanupGuard() {
        if (!active_)
            return;
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }
    void dismiss() {
        active_ = false;
    }

  private:
    std::string path_;
    bool active_ = true;
};

enum class BackendRequest { Auto, Cpu, Cuda };

struct CommandLineOptions {
    BackendRequest backend;
    fm::ComputePrecision precision;
    std::optional<size_t> cuda_batch_trials;
    bool stream_stdout;
    std::string database_path;
    std::string plan_path;
    std::string output_path;
};

struct BackendSelection {
    Backend backend;
    std::string device_name;
    double cuda_context_ms;
};

constexpr const char *USAGE = "Usage: forward [--backend auto|cpu|cuda] [--precision fp64|fp32] "
                              "[--cuda-batch-trials N] [--stream-stdout] <database.h5> "
                              "<plan_N.h5> [<intermediates_N.h5>]";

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

    bool stream_stdout = false;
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
        } else if (argument == "--stream-stdout") {
            stream_stdout = true;
        } else if (argument.rfind("--", 0) == 0) {
            throw std::runtime_error("unknown option: " + argument);
        } else {
            positional.push_back(argument);
        }
    }
    const size_t expected_args = stream_stdout ? 2 : 3;
    if (positional.size() != expected_args)
        throw std::runtime_error(USAGE);

    std::optional<size_t> batch_trials;
    if (batch_value)
        batch_trials = parse_positive_size(*batch_value, "--cuda-batch-trials");
    return {parse_backend(backend_value),
            parse_precision(precision_value),
            batch_trials,
            stream_stdout,
            positional[0],
            positional[1],
            stream_stdout ? "" : positional[2]};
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

LagStorageType choose_lag_storage_type(int max_eff_maxlag) {
    if (max_eff_maxlag <= 127)
        return LagStorageType::Int8;
    if (max_eff_maxlag <= 32767)
        return LagStorageType::Int16;
    return LagStorageType::Int32;
}

const char *lag_type_name(LagStorageType lag_type) {
    switch (lag_type) {
    case LagStorageType::Int8:
        return "int8";
    case LagStorageType::Int16:
        return "int16";
    case LagStorageType::Int32:
        return "int32";
    }
    return "unknown";
}

hid_t lag_hdf5_type(LagStorageType lag_type) {
    switch (lag_type) {
    case LagStorageType::Int8:
        return H5T_NATIVE_INT8;
    case LagStorageType::Int16:
        return H5T_NATIVE_INT16;
    case LagStorageType::Int32:
        return H5T_NATIVE_INT32;
    }
    throw std::runtime_error("unknown LagStorageType");
}

void build_shared_mt(const std::vector<int> &s_axes, const std::vector<int> &d_axes,
                     const std::vector<int> &r_axes, const std::vector<int> &iso_axes,
                     const std::vector<int> &clvd_axes, const std::vector<double> &strike_vals,
                     const std::vector<double> &dip_vals, const std::vector<double> &rake_vals,
                     const std::vector<double> &iso_vals, const std::vector<double> &clvd_vals,
                     std::vector<double> &mt_out) {
    size_t n_mt = 1;
    n_mt = fm::checked_mul(n_mt, s_axes.size(), "shared MT size");
    n_mt = fm::checked_mul(n_mt, d_axes.size(), "shared MT size");
    n_mt = fm::checked_mul(n_mt, r_axes.size(), "shared MT size");
    n_mt = fm::checked_mul(n_mt, iso_axes.size(), "shared MT size");
    n_mt = fm::checked_mul(n_mt, clvd_axes.size(), "shared MT size");
    if (n_mt > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("MT grid size exceeds INT_MAX");

    mt_out.resize(fm::checked_mul(n_mt, 6, "shared moment tensor"));
    const double deg2rad = M_PI / 180.0;
    const size_t n_d = d_axes.size();
    const size_t n_r = r_axes.size();
    const size_t n_i = iso_axes.size();
    const size_t n_c = clvd_axes.size();
    const size_t stride_r = n_i * n_c;
    const size_t stride_d = n_r * stride_r;
    const size_t stride_s = n_d * stride_d;

#pragma omp parallel for schedule(static)
    for (size_t si = 0; si < s_axes.size(); ++si) {
        const double s_rad = strike_vals[static_cast<size_t>(s_axes[si] - 1)] * deg2rad;
        for (size_t di = 0; di < n_d; ++di) {
            const double d_rad = dip_vals[static_cast<size_t>(d_axes[di] - 1)] * deg2rad;
            for (size_t ri = 0; ri < n_r; ++ri) {
                const double r_rad = rake_vals[static_cast<size_t>(r_axes[ri] - 1)] * deg2rad;
                for (size_t ii = 0; ii < n_i; ++ii) {
                    const double iso_v = iso_vals[static_cast<size_t>(iso_axes[ii] - 1)];
                    for (size_t ci = 0; ci < n_c; ++ci) {
                        const double clvd_v = clvd_vals[static_cast<size_t>(clvd_axes[ci] - 1)];
                        const size_t idx =
                            si * stride_s + di * stride_d + ri * stride_r + ii * n_c + ci;
                        const MomentTensor mt = sdr_to_mt(s_rad, d_rad, r_rad, iso_v, clvd_v);
                        double *dst = mt_out.data() + idx * 6;
                        dst[0] = mt.Mxx;
                        dst[1] = mt.Myy;
                        dst[2] = mt.Mzz;
                        dst[3] = mt.Mxy;
                        dst[4] = mt.Mxz;
                        dst[5] = mt.Myz;
                    }
                }
            }
        }
    }
}

int main(int argc, char *argv[]) {
    try {
        const auto forward_started = std::chrono::steady_clock::now();
        const CommandLineOptions options = parse_command_line(argc, argv);
        std::ostream &log_out = options.stream_stdout ? std::cerr : std::cout;
        const BackendSelection selection = select_backend(options.backend);
        if (options.cuda_batch_trials && selection.backend != Backend::CUDA)
            throw std::runtime_error("--cuda-batch-trials requires CUDA backend");

        log_out << "fm_forward: requested backend=" << backend_name(options.backend)
                << ", selected backend=" << (selection.backend == Backend::CUDA ? "cuda" : "cpu")
                << ", precision=" << precision_name(options.precision);
        if (selection.backend == Backend::CUDA)
            log_out << ", device=0 (" << selection.device_name << ")";
        log_out << std::endl;

        const std::string &database_path = options.database_path;
        const std::string &plan_path = options.plan_path;
        const std::string &output_path = options.output_path;

        // 1. Read compact /plan from plan_N.h5 and physical axes from database.h5:/paraspace.
        Hdf5Handle plan_file;
        plan_file.open(plan_path.c_str(), H5F_ACC_RDONLY);
        const int64_t N_trials = plan_file.read_int64_scalar("/plan/N_trials");
        const int32_t iteration = plan_file.read_int_scalar("/plan/iteration");
        const auto s_axes = plan_file.read_int_1d("/plan/strike_indices");
        const auto d_axes = plan_file.read_int_1d("/plan/dip_indices");
        const auto r_axes = plan_file.read_int_1d("/plan/rake_indices");
        const auto iso_axes = plan_file.read_int_1d("/plan/iso_indices");
        const auto clvd_axes = plan_file.read_int_1d("/plan/clvd_indices");
        const auto loc_axes = plan_file.read_int_1d("/plan/location_indices");
        const auto f_axes = plan_file.read_int_1d("/plan/freq_indices");
        const auto dur_axes = plan_file.read_int_1d("/plan/duration_indices");
        plan_file.close();

        Hdf5Handle db_reader;
        db_reader.open(database_path.c_str(), H5F_ACC_RDONLY);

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

        fm::validate_plan_axes(N_trials,
                               fm::PlanAxesView(s_axes, d_axes, r_axes, iso_axes, clvd_axes,
                                                loc_axes, f_axes, dur_axes),
                               fm::ParaspaceSizes {strike_vals.size(), dip_vals.size(),
                                                   rake_vals.size(), iso_vals.size(),
                                                   clvd_vals.size(), depth_vals.size(),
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

        for (double v : iso_vals) {
            if (v < -1.0 || v > 1.0)
                throw std::runtime_error("/paraspace/iso value out of range [-1.0, 1.0]");
        }
        for (double v : clvd_vals) {
            if (v < -0.5 || v > 0.5)
                throw std::runtime_error("/paraspace/clvd value out of range [-0.5, 0.5]");
        }

        // 2. Build shared [n_mt × 6] MT table and (location, freq, duration) combo order.
        std::vector<double> mt_shared;
        build_shared_mt(s_axes, d_axes, r_axes, iso_axes, clvd_axes, strike_vals, dip_vals,
                        rake_vals, iso_vals, clvd_vals, mt_shared);
        const size_t n_mt = mt_shared.size() / 6;

        std::vector<CacheKey> combos;
        combos.reserve(
            fm::checked_mul(fm::checked_mul(loc_axes.size(), f_axes.size(), "combo count"),
                            dur_axes.size(), "combo count"));
        for (int loc_idx : loc_axes)
            for (int f_idx : f_axes)
                for (int dur_idx : dur_axes)
                    combos.emplace_back(f_idx, loc_idx, dur_idx);

        // 3. Read module config from database.h5:/config.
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

        const auto dt_arr = db_reader.read_double_1d("/station/dt");
        fm::validate_finite(dt_arr.data(), dt_arr.size(), "/station/dt");
        if (dt_arr.empty())
            throw std::runtime_error("invalid XCorr sampling configuration: /station/dt is empty");

        // Group Level 1 XCorr modules by canonical deduplicated intermediate_key.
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
        for (int f_idx : f_axes) {
            if (f_idx < 1 || static_cast<size_t>(f_idx) > max_bands)
                throw std::runtime_error("plan freq_idx " + std::to_string(f_idx) +
                                         " exceeds configured candidate bands " +
                                         std::to_string(max_bands));
        }

        std::vector<XCorrGroupSpec> active_groups;
        std::set<int> all_station_indices;
        size_t total_phase_count = 0;
        size_t max_group_phases = 0;
        for (auto &spec : all_groups) {
            const std::string station_path = "/" + spec.key + "/station_idx";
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

        db_reader.close();

        // 4. Prepare one streaming DataCache per deduplicated XCorr group.
        std::vector<std::unique_ptr<DataCache>> caches;
        caches.reserve(active_groups.size());
        size_t max_cc_rows = 0;
        size_t max_samples = 0;
        for (auto &spec : active_groups) {
            auto cache = std::make_unique<DataCache>(spec.key, spec.maxlag_by_band, spec.dt,
                                                     duration_vals, need_waveform_scale);
            cache->prepare(database_path, combos);
            if (cache->n_phases() != spec.n_phases)
                throw std::runtime_error("XCorr channel_id / station_idx mismatch in group '" +
                                         spec.key + "'");
            spec.lag_type = choose_lag_storage_type(cache->max_eff_maxlag());
            max_cc_rows = std::max(max_cc_rows, cache->max_cc_rows());
            max_samples = std::max(max_samples, cache->max_samples());
            caches.push_back(std::move(cache));
        }

        std::unique_ptr<fm::CudaXcorrExecutor> cuda_executor;
        if (selection.backend == Backend::CUDA) {
            cuda_executor = std::make_unique<fm::CudaXcorrExecutor>(
                max_group_phases, max_cc_rows, max_samples, n_mt, options.cuda_batch_trials,
                need_psr, need_waveform_scale, options.precision);
            log_out << "fm_forward: CUDA batch capacity=" << cuda_executor->batch_capacity()
                    << std::endl;
        }

        const bool is_cpu_f32 = (selection.backend == Backend::OpenMP &&
                                 options.precision == fm::ComputePrecision::FP32);
        fm::NormalizedComboFP32 norm_f32;
        std::vector<float> mt_shared_f32;
        if (is_cpu_f32 && !combos.empty())
            fm::pack_mt_fp32(mt_shared.data(), n_mt, mt_shared_f32);

        // Reusable per-(combo, group) row-major [g.n_phases × n_mt] output buffers.
        std::vector<double> cc_max_sub;
        std::vector<float> cc_max_f32;
        std::vector<int32_t> best_lag_sub;
        std::vector<int8_t> best_lag_i8;
        std::vector<int16_t> best_lag_i16;
        std::vector<double> energy_sub;
        std::vector<double> amp_scale_sub;
        std::vector<int8_t> sign_scale_sub;

        double evaluation_ms = 0.0;
        auto evaluate_combo_group = [&](const CacheKey &combo, size_t g_idx) {
            const auto started = std::chrono::steady_clock::now();
            const auto [f_idx, loc_idx, duration_idx] = combo;
            const int n_sub = static_cast<int>(n_mt);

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
                fm::checked_mul(group_phases, n_mt, "combo XCorr output");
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
                    mt_shared.data(), entry.xcorr.cc.data(), entry.xcorr.synamp.data(),
                    entry.xcorr.obs_norm2, need_waveform_scale ? entry.waveform.gf.data() : nullptr,
                    cc_max_sub.data(), best_lag_sub.data(), need_psr ? energy_sub.data() : nullptr,
                    need_waveform_scale ? amp_scale_sub.data() : nullptr,
                    need_waveform_scale ? sign_scale_sub.data() : nullptr, group_phases, n_mt,
                    static_cast<size_t>(cc_pp),
                    need_waveform_scale ? static_cast<size_t>(entry.waveform.n_samples) : 0,
                    maxlag_e, combo_context, true);
            } else if (is_cpu_f32) {
                fm::normalize_combo_fp32(
                    entry.xcorr.cc.data(), entry.xcorr.synamp.data(), entry.xcorr.obs_norm2,
                    need_waveform_scale ? entry.waveform.gf.data() : nullptr, group_phases,
                    static_cast<size_t>(cc_pp),
                    need_waveform_scale ? static_cast<size_t>(entry.waveform.n_samples) : 0,
                    norm_f32);
                fm::launch_xcorr_openmp_f32(
                    mt_shared_f32.data(), norm_f32.cc.data(), norm_f32.synamp.data(),
                    norm_f32.syn_scale.data(), norm_f32.obs_valid.data(), cc_max_sub.data(),
                    best_lag_sub.data(), need_psr ? energy_sub.data() : nullptr, spec.n_phases,
                    n_sub, cc_pp, maxlag_e);
                if (need_waveform_scale)
                    fm::launch_waveform_openmp_f32(mt_shared_f32.data(), norm_f32.gf.data(),
                                                   norm_f32.gf_scale.data(), amp_scale_sub.data(),
                                                   sign_scale_sub.data(), spec.n_phases, n_sub,
                                                   entry.waveform.n_samples);
            } else {
                fm::launch_xcorr_openmp(
                    mt_shared.data(), entry.xcorr.cc.data(), entry.xcorr.synamp.data(),
                    entry.xcorr.obs_norm2, cc_max_sub.data(), best_lag_sub.data(),
                    need_psr ? energy_sub.data() : nullptr, spec.n_phases, n_sub, cc_pp, maxlag_e);
                if (need_waveform_scale)
                    fm::launch_waveform_openmp(mt_shared.data(), entry.waveform.gf.data(),
                                               amp_scale_sub.data(), sign_scale_sub.data(),
                                               spec.n_phases, n_sub, entry.waveform.n_samples);
            }

            evaluation_ms += std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - started)
                                 .count();
        };

        auto pack_outputs = [&](const XCorrGroupSpec &spec) {
            const size_t n = cc_max_sub.size();
            cc_max_f32.resize(n);
            for (size_t i = 0; i < n; ++i)
                cc_max_f32[i] = static_cast<float>(cc_max_sub[i]);

            if (spec.lag_type == LagStorageType::Int8) {
                best_lag_i8.resize(n);
                for (size_t i = 0; i < n; ++i) {
                    const int32_t v = best_lag_sub[i];
                    if (v < -128 || v > 127)
                        throw std::runtime_error("best_lag overflows int8 for group " + spec.key);
                    best_lag_i8[i] = static_cast<int8_t>(v);
                }
            } else if (spec.lag_type == LagStorageType::Int16) {
                best_lag_i16.resize(n);
                for (size_t i = 0; i < n; ++i) {
                    const int32_t v = best_lag_sub[i];
                    if (v < -32768 || v > 32767)
                        throw std::runtime_error("best_lag overflows int16 for group " + spec.key);
                    best_lag_i16[i] = static_cast<int16_t>(v);
                }
            }
        };

        // 5. Either stream FMSTRM01 frames to stdout or atomically write intermediates_N.h5.
        if (options.stream_stdout) {
            std::signal(SIGPIPE, SIG_IGN);
            std::cout.flush();
            std::fflush(stdout);
            const int fd = STDOUT_FILENO;
            const uint32_t flags = (need_psr ? 1u : 0u) | (need_waveform_scale ? 2u : 0u);
            write_all(fd, STREAM_MAGIC, sizeof(STREAM_MAGIC));
            write_pod(fd, STREAM_VERSION);
            write_pod(fd, iteration);
            write_pod(fd, N_trials);
            write_pod(fd, static_cast<uint64_t>(n_mt));
            write_pod(fd, static_cast<uint32_t>(combos.size()));
            write_pod(fd, static_cast<uint32_t>(active_groups.size()));
            write_pod(fd, flags);
            for (const XCorrGroupSpec &spec : active_groups) {
                const uint32_t key_len = static_cast<uint32_t>(spec.key.size());
                write_pod(fd, key_len);
                write_all(fd, spec.key.data(), key_len);
                write_pod(fd, static_cast<uint32_t>(spec.n_phases));
                write_pod(fd, static_cast<uint8_t>(spec.lag_type));
            }

            const uint64_t n_mt_u64 = static_cast<uint64_t>(n_mt);
            for (size_t ci = 0; ci < combos.size(); ++ci) {
                write_pod(fd, STREAM_COMBO_TAG);
                write_pod(fd, static_cast<uint32_t>(ci));
                write_pod(fd, static_cast<uint64_t>(ci) * n_mt_u64);
                write_pod(fd, n_mt_u64);
                for (size_t g_idx = 0; g_idx < active_groups.size(); ++g_idx) {
                    const XCorrGroupSpec &spec = active_groups[g_idx];
                    evaluate_combo_group(combos[ci], g_idx);
                    pack_outputs(spec);
                    write_all(fd, cc_max_f32.data(), cc_max_f32.size() * sizeof(float));
                    if (spec.lag_type == LagStorageType::Int8) {
                        write_all(fd, best_lag_i8.data(), best_lag_i8.size() * sizeof(int8_t));
                    } else if (spec.lag_type == LagStorageType::Int16) {
                        write_all(fd, best_lag_i16.data(), best_lag_i16.size() * sizeof(int16_t));
                    } else {
                        write_all(fd, best_lag_sub.data(), best_lag_sub.size() * sizeof(int32_t));
                    }
                    if (need_psr)
                        write_all(fd, energy_sub.data(), energy_sub.size() * sizeof(double));
                    if (need_waveform_scale) {
                        write_all(fd, amp_scale_sub.data(), amp_scale_sub.size() * sizeof(double));
                        write_all(fd, sign_scale_sub.data(),
                                  sign_scale_sub.size() * sizeof(int8_t));
                    }
                }
            }

            const uint32_t reserved = 0u;
            write_pod(fd, STREAM_END_TAG);
            write_pod(fd, reserved);
            write_pod(fd, static_cast<uint64_t>(N_trials));
        } else {
            const std::filesystem::path out_fs(output_path);
            if (out_fs.has_parent_path())
                std::filesystem::create_directories(out_fs.parent_path());
            const std::string tmp_path = output_path + ".tmp." + std::to_string(getpid());
            TempFileCleanupGuard cleanup(tmp_path);

            Hdf5Handle out_file;
            out_file.create(tmp_path.c_str());
            out_file.create_group("/meta");
            out_file.write_int64_scalar("/meta/N_trials", N_trials);
            out_file.write_int32_scalar("/meta/iteration", iteration);

            out_file.create_group("/intermediates");
            std::vector<CanonicalWriter> writers(active_groups.size());
            const hsize_t total_cols = static_cast<hsize_t>(N_trials);
            for (size_t g_idx = 0; g_idx < active_groups.size(); ++g_idx) {
                const XCorrGroupSpec &spec = active_groups[g_idx];
                const std::string group = "/intermediates/" + spec.key;
                out_file.create_group(group.c_str());

                CanonicalWriter &w = writers[g_idx];
                w.cc.create(out_file.file_id, (group + "/cc_max").c_str(), H5T_NATIVE_FLOAT,
                            spec.n_phases, total_cols);
                w.lag.create(out_file.file_id, (group + "/best_lag").c_str(),
                             lag_hdf5_type(spec.lag_type), spec.n_phases, total_cols);
                if (need_psr)
                    w.energy.create(out_file.file_id, (group + "/syn_energy").c_str(),
                                    H5T_NATIVE_DOUBLE, spec.n_phases, total_cols);
                if (need_waveform_scale) {
                    w.amp.create(out_file.file_id, (group + "/amp_scale").c_str(),
                                 H5T_NATIVE_DOUBLE, spec.n_phases, total_cols);
                    w.sign.create(out_file.file_id, (group + "/sign_scale").c_str(),
                                  H5T_NATIVE_INT8, spec.n_phases, total_cols);
                }
            }

            const hsize_t col_count = static_cast<hsize_t>(n_mt);
            for (size_t ci = 0; ci < combos.size(); ++ci) {
                const hsize_t col_offset = static_cast<hsize_t>(ci) * col_count;
                for (size_t g_idx = 0; g_idx < active_groups.size(); ++g_idx) {
                    const XCorrGroupSpec &spec = active_groups[g_idx];
                    evaluate_combo_group(combos[ci], g_idx);
                    pack_outputs(spec);
                    CanonicalWriter &w = writers[g_idx];
                    w.cc.write_columns(cc_max_f32.data(), H5T_NATIVE_FLOAT, col_offset, col_count);
                    if (spec.lag_type == LagStorageType::Int8) {
                        w.lag.write_columns(best_lag_i8.data(), H5T_NATIVE_INT8, col_offset,
                                            col_count);
                    } else if (spec.lag_type == LagStorageType::Int16) {
                        w.lag.write_columns(best_lag_i16.data(), H5T_NATIVE_INT16, col_offset,
                                            col_count);
                    } else {
                        w.lag.write_columns(best_lag_sub.data(), H5T_NATIVE_INT32, col_offset,
                                            col_count);
                    }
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
            }

            for (auto &w : writers)
                w.close();
            out_file.flush();
            out_file.close();
            std::filesystem::rename(tmp_path, output_path);
            cleanup.dismiss();
        }

        for (auto &cache : caches)
            cache->release_all();

        if (cuda_executor) {
            const fm::CudaTimings &timings = cuda_executor->timings();
            log_out << "fm_forward: CUDA timing ms context=" << selection.cuda_context_ms
                    << " allocation=" << timings.initialization_ms << " h2d=" << timings.h2d_ms
                    << " kernel=" << timings.kernel_ms << " d2h=" << timings.d2h_ms << std::endl;
        }
        const double total_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - forward_started)
                                    .count();
        log_out << "fm_forward: timing ms evaluation=" << evaluation_ms << " total=" << total_ms
                << " (groups=" << active_groups.size() << ", lag_types=";
        for (size_t g_idx = 0; g_idx < active_groups.size(); ++g_idx) {
            if (g_idx > 0)
                log_out << ",";
            log_out << active_groups[g_idx].key << ":"
                    << lag_type_name(active_groups[g_idx].lag_type);
        }
        log_out << ")" << std::endl;

        log_out << "fm_forward: " << N_trials << " trials × " << combos.size() << " combos -> "
                << active_groups.size() << " groups, " << N_phases << " phases, " << N_stations
                << " stations ("
                << (options.stream_stdout ? "streamed to stdout" : ("wrote " + output_path)) << ")"
                << std::endl;

    } catch (const std::exception &e) {
        std::cerr << "fm_forward error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
