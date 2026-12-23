#ifndef HDF5_IO_H
#define HDF5_IO_H

#include <cstdint>
#include <hdf5.h>
#include <stdexcept>
#include <string>
#include <vector>

struct Hdf5Handle {
    hid_t file_id = -1;
    /// Silent link-exists check (no HDF5-DIAG noise for missing paths).
    static bool link_exists(hid_t file, const char *path);

    // Open/create/close
    void open(const char *path, unsigned flags);
    void create(const char *path);
    void close();

    // Scalar readers
    int read_int_scalar(const char *path);
    int64_t read_int64_scalar(const char *path);
    double read_double_scalar(const char *path);

    // Scalar writers
    void write_int32_scalar(const char *path, int32_t value);
    void write_int64_scalar(const char *path, int64_t value);

    // 1D readers
    std::vector<int> read_int_1d(const char *path);
    std::vector<double> read_double_1d(const char *path);

    // 2D readers — return data as flat vector, output rows/cols
    std::vector<double> read_double_2d(const char *path, int &rows, int &cols);
    std::vector<float> read_float_2d(const char *path, int &rows, int &cols);
    std::vector<int8_t> read_int8_2d(const char *path, int &rows, int &cols);
    std::vector<int16_t> read_int16_2d(const char *path, int &rows, int &cols);
    std::vector<int32_t> read_int32_2d(const char *path, int &rows, int &cols);

    // 3D reader - returns data as flat vector, outputs all three dims
    std::vector<double> read_double_3d(const char *path, int &dim1, int &dim2, int &dim3);

    // 3D metadata probe - reads dataset dimensions without loading payload data
    void get_dataset_3d_dims(const char *path, int &dim1, int &dim2, int &dim3);

    // String readers (variable-length strings)
    std::string read_string_scalar(const char *path);
    std::vector<std::string> read_string_1d(const char *path);

    // Group ops
    bool group_exists(const char *path);
    void create_group(const char *path);
    void delete_group(const char *path);
    void move_link(const char *source, const char *destination);
    void flush();

    /// Validate a 2D dataset's exact datatype and shape.
    void validate_dataset_2d(const char *path, hid_t expected_type, hsize_t dim1, hsize_t dim2);

    // Writer
    void write_double_2d(const char *path, const double *data, hsize_t dim1, hsize_t dim2);
    void write_int32_2d(const char *path, const int32_t *data, hsize_t dim1, hsize_t dim2);
    void write_int8_2d(const char *path, const int8_t *data, hsize_t dim1, hsize_t dim2);
};

/// RAII handle for streaming column-slice writes into a contiguous 2D HDF5 dataset.
class Hdf5Dataset2D {
  public:
    Hdf5Dataset2D() = default;
    ~Hdf5Dataset2D();
    Hdf5Dataset2D(const Hdf5Dataset2D &) = delete;
    Hdf5Dataset2D &operator=(const Hdf5Dataset2D &) = delete;
    Hdf5Dataset2D(Hdf5Dataset2D &&other) noexcept;
    Hdf5Dataset2D &operator=(Hdf5Dataset2D &&other) noexcept;

    void create(hid_t file_id, const char *path, hid_t datatype, hsize_t dim1, hsize_t dim2);
    void write_columns(const void *data, hid_t mem_type, hsize_t col_offset, hsize_t col_count);
    void close();

  private:
    hid_t dset_id_ = -1;
    hsize_t rows_ = 0;
    hsize_t cols_ = 0;
};

#endif // HDF5_IO_H
