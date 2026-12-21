#ifndef MT_UTILS_H
#define MT_UTILS_H

// Moment tensor SDR (+ optional Zhu & Ben-Zion 2013 ISO/CLVD) → 6-component conversion.
// Formulas match Julia shared/mt/src/MT.jl.
// All angles in RADIANS; iso ∈ [-1, 1], clvd ∈ [-0.5, 0.5] are dimensionless.

// GPU-compatible attributes — no Kokkos dependency required.
#ifdef __CUDACC__
#define MT_HOST_DEVICE __host__ __device__
#else
#define MT_HOST_DEVICE
#endif

struct MomentTensor {
    double Mxx, Myy, Mzz, Mxy, Mxz, Myz;
};

// Host functions: convert SDR (radians) [+ optional ISO/CLVD] → MomentTensor.
MomentTensor sdr_to_mt(double strike_rad, double dip_rad, double rake_rad);
MomentTensor sdr_to_mt(double strike_rad, double dip_rad, double rake_rad, double iso, double clvd);

// GPU device functions (also callable from host).
MT_HOST_DEVICE MomentTensor sdr_to_mt_device(double strike_rad, double dip_rad, double rake_rad);
MT_HOST_DEVICE MomentTensor sdr_to_mt_device(double strike_rad, double dip_rad, double rake_rad,
                                             double iso, double clvd);

#endif // MT_UTILS_H