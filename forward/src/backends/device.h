#ifndef FM_DEVICE_H
#define FM_DEVICE_H

// Backend selection enum shared by forward runtime and CLI handling.
// OpenMP/CUDA kernel launchers live in forward/src/kernels/.

enum class Backend { OpenMP, CUDA };

namespace fm {

enum class ComputePrecision { FP64, FP32 };

} // namespace fm

#endif // FM_DEVICE_H
