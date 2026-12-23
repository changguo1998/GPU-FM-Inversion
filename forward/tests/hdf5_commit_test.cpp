#include "data_cache.h"
#include "hdf5_io.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

void require(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}

void test_stf_convolution() {
    require(fm::gaussian_stf_halfwidth(0.0, 0.01) == 0, "sigma=0 halfwidth must be 0");
    require(fm::gaussian_stf_halfwidth(0.2, 0.01) == 60, "sigma=0.2, dt=0.01 halfwidth must be 60");
    // Round-half-to-even (exact binary values): 3 * 0.125 / 0.25 = 1.5 -> 2; 3 * 2.5 / 3.0 = 2.5 ->
    // 2
    require(fm::gaussian_stf_halfwidth(0.125, 0.25) == 2, "round-half-to-even 1.5 -> 2");
    require(fm::gaussian_stf_halfwidth(2.5, 3.0) == 2, "round-half-to-even 2.5 -> 2");

    const int n_phases = 2;
    const int n_out = 20;
    const int stf_pad = 10;
    const int n_pad = n_out + 2 * stf_pad;
    std::vector<double> gf_pad(static_cast<size_t>(n_phases) * n_pad * 6, 0.0);
    // Impulse inside center window for phase 0 comp 2, and near left boundary for phase 1 comp 0.
    gf_pad[(static_cast<size_t>(0) * n_pad + stf_pad + 10) * 6 + 2] = 1.0;
    gf_pad[(static_cast<size_t>(1) * n_pad + stf_pad - 2) * 6 + 0] = 3.0;

    std::vector<double> out0(static_cast<size_t>(n_phases) * n_out * 6, -1.0);
    fm::convolve_gaussian_stf_padded(gf_pad.data(), n_phases, n_out, stf_pad, 0.0, 0.01,
                                     out0.data());
    require(std::abs(out0[(static_cast<size_t>(0) * n_out + 10) * 6 + 2] - 1.0) < 1e-15,
            "sigma=0 must copy center slice");
    require(std::abs(out0[(static_cast<size_t>(1) * n_out + 0) * 6 + 0]) < 1e-15,
            "sigma=0 must exclude padding");

    const double sigma = 0.02;
    const double dt = 0.01;
    const int nh = fm::gaussian_stf_halfwidth(sigma, dt); // 6
    require(nh == 6, "expected nh=6");
    std::vector<double> out(static_cast<size_t>(n_phases) * n_out * 6, 0.0);
    fm::convolve_gaussian_stf_padded(gf_pad.data(), n_phases, n_out, stf_pad, sigma, dt,
                                     out.data());

    // Reference kernel sum check: impulse inside interior must preserve unit area.
    double area = 0.0;
    for (int t = 0; t < n_out; ++t)
        area += out[(static_cast<size_t>(0) * n_out + t) * 6 + 2];
    require(std::abs(area - 1.0) < 1e-14, "convolved unit impulse area must be 1");

    // Verify padded left-boundary impulse leaks symmetrically into out[0..nh-2].
    double wsum = 0.0;
    for (int j = -nh; j <= nh; ++j) {
        const double tt = j * dt;
        wsum += std::exp(-(tt * tt) / (2.0 * sigma * sigma));
    }
    const double expected_t0 =
        3.0 * std::exp(-(2.0 * dt * 2.0 * dt) / (2.0 * sigma * sigma)) / wsum;
    require(std::abs(out[(static_cast<size_t>(1) * n_out + 0) * 6 + 0] - expected_t0) < 1e-14,
            "padded boundary impulse contribution mismatch");

    // Reject nh > stf_pad.
    bool threw = false;
    try {
        fm::convolve_gaussian_stf_padded(gf_pad.data(), n_phases, n_out, 2, sigma, dt, out.data());
    } catch (const std::runtime_error &) {
        threw = true;
    }
    require(threw, "expected error when nh > stf_pad");
}

} // namespace

int main() {
    test_stf_convolution();

    std::string path_template =
        (std::filesystem::temp_directory_path() / "fm-forward-hdf5-io-XXXXXX").string();
    std::vector<char> path_buffer(path_template.begin(), path_template.end());
    path_buffer.push_back('\0');
    const int temporary_fd = mkstemp(path_buffer.data());
    if (temporary_fd < 0)
        throw std::runtime_error("failed to reserve test HDF5 path");
    close(temporary_fd);
    const std::string path(path_buffer.data());

    Hdf5Handle file;
    file.create(path.c_str());
    file.create_group("/meta");
    file.write_int64_scalar("/meta/N_trials", 9733000000LL);
    file.write_int32_scalar("/meta/iteration", 7);

    {
        Hdf5Dataset2D d_f64, d_f32, d_i8, d_i16, d_i32;
        d_f64.create(file.file_id, "/f64", H5T_NATIVE_DOUBLE, 2, 5);
        d_f32.create(file.file_id, "/f32", H5T_NATIVE_FLOAT, 2, 5);
        d_i8.create(file.file_id, "/i8", H5T_NATIVE_INT8, 2, 5);
        d_i16.create(file.file_id, "/i16", H5T_NATIVE_INT16, 2, 5);
        d_i32.create(file.file_id, "/i32", H5T_NATIVE_INT32, 2, 5);

        const double s0_d[4] = {1.0, 2.0, 11.0, 12.0};
        const double s1_d[6] = {3.0, 4.0, 5.0, 13.0, 14.0, 15.0};
        d_f64.write_columns(s0_d, H5T_NATIVE_DOUBLE, 0, 2);
        d_f64.write_columns(s1_d, H5T_NATIVE_DOUBLE, 2, 3);

        const float s0_f[4] = {0.25f, 0.5f, -0.75f, 1.0f};
        const float s1_f[6] = {0.1f, 0.2f, 0.3f, -0.1f, -0.2f, -0.3f};
        d_f32.write_columns(s0_f, H5T_NATIVE_FLOAT, 0, 2);
        d_f32.write_columns(s1_f, H5T_NATIVE_FLOAT, 2, 3);

        const int8_t s0_8[4] = {-120, 0, 127, -1};
        const int8_t s1_8[6] = {1, 2, 3, -3, -2, -1};
        d_i8.write_columns(s0_8, H5T_NATIVE_INT8, 0, 2);
        d_i8.write_columns(s1_8, H5T_NATIVE_INT8, 2, 3);

        const int16_t s0_16[4] = {-300, 150, 32000, -32000};
        const int16_t s1_16[6] = {10, 20, 30, -10, -20, -30};
        d_i16.write_columns(s0_16, H5T_NATIVE_INT16, 0, 2);
        d_i16.write_columns(s1_16, H5T_NATIVE_INT16, 2, 3);

        const int32_t s0_32[4] = {40000, -40000, 5, -5};
        const int32_t s1_32[6] = {100, 200, 300, -100, -200, -300};
        d_i32.write_columns(s0_32, H5T_NATIVE_INT32, 0, 2);
        d_i32.write_columns(s1_32, H5T_NATIVE_INT32, 2, 3);
    }

    // Verify metadata-only 3D dimension probe.
    {
        const hsize_t dims3[3] = {4, 6, 3};
        const hid_t space3 = H5Screate_simple(3, dims3, nullptr);
        require(space3 >= 0, "failed to create 3D dataspace");
        const hid_t dset3 = H5Dcreate(file.file_id, "/probe3d", H5T_NATIVE_DOUBLE, space3,
                                      H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        require(dset3 >= 0, "failed to create 3D dataset");
        H5Sclose(space3);
        H5Dclose(dset3);
    }
    file.flush();
    file.close();

    file.open(path.c_str(), H5F_ACC_RDONLY);
    require(file.read_int64_scalar("/meta/N_trials") == 9733000000LL, "int64 scalar mismatch");
    require(file.read_int_scalar("/meta/iteration") == 7, "int32 scalar mismatch");

    file.validate_dataset_2d("/f64", H5T_NATIVE_DOUBLE, 2, 5);
    file.validate_dataset_2d("/f32", H5T_NATIVE_FLOAT, 2, 5);
    file.validate_dataset_2d("/i8", H5T_NATIVE_INT8, 2, 5);
    file.validate_dataset_2d("/i16", H5T_NATIVE_INT16, 2, 5);
    file.validate_dataset_2d("/i32", H5T_NATIVE_INT32, 2, 5);

    int r = 0, c = 0;
    const std::vector<double> expected_d {1.0, 2.0, 3.0, 4.0, 5.0, 11.0, 12.0, 13.0, 14.0, 15.0};
    require(file.read_double_2d("/f64", r, c) == expected_d && r == 2 && c == 5, "f64 mismatch");

    const std::vector<float> expected_f {0.25f,  0.5f, 0.1f,  0.2f,  0.3f,
                                         -0.75f, 1.0f, -0.1f, -0.2f, -0.3f};
    require(file.read_float_2d("/f32", r, c) == expected_f && r == 2 && c == 5, "f32 mismatch");

    const std::vector<int8_t> expected_8 {-120, 0, 1, 2, 3, 127, -1, -3, -2, -1};
    require(file.read_int8_2d("/i8", r, c) == expected_8 && r == 2 && c == 5, "i8 mismatch");

    const std::vector<int16_t> expected_16 {-300, 150, 10, 20, 30, 32000, -32000, -10, -20, -30};
    require(file.read_int16_2d("/i16", r, c) == expected_16 && r == 2 && c == 5, "i16 mismatch");

    const std::vector<int32_t> expected_32 {40000, -40000, 100, 200, 300, 5, -5, -100, -200, -300};
    require(file.read_int32_2d("/i32", r, c) == expected_32 && r == 2 && c == 5, "i32 mismatch");

    int d1 = 0, d2 = 0, d3 = 0;
    file.get_dataset_3d_dims("/probe3d", d1, d2, d3);
    require(d1 == 4 && d2 == 6 && d3 == 3, "3D metadata probe dims mismatch");
    file.close();

    std::filesystem::remove(path);
    std::cout << "hdf5_commit_test: PASS" << std::endl;
    return 0;
}
