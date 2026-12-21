#include "mt_utils.h"
#include <algorithm>
#include <cmath>

// Verify that the formula matches Julia's shared/mt/src/MT.jl sdr_to_mt() exactly.
// Returns [Mxx, Myy, Mzz, Mxy, Mxz, Myz] in NED with Frobenius norm sqrt(2).

MomentTensor sdr_to_mt(double strike_rad, double dip_rad, double rake_rad) {
    return sdr_to_mt_device(strike_rad, dip_rad, rake_rad, 0.0, 0.0);
}

MomentTensor sdr_to_mt(double strike_rad, double dip_rad, double rake_rad, double iso,
                       double clvd) {
    return sdr_to_mt_device(strike_rad, dip_rad, rake_rad, iso, clvd);
}

MT_HOST_DEVICE MomentTensor sdr_to_mt_device(double strike_rad, double dip_rad, double rake_rad) {
    return sdr_to_mt_device(strike_rad, dip_rad, rake_rad, 0.0, 0.0);
}

MT_HOST_DEVICE MomentTensor sdr_to_mt_device(double strike_rad, double dip_rad, double rake_rad,
                                             double iso, double clvd) {
    double s = strike_rad;
    double d = dip_rad;
    double r = rake_rad;

    // Precompute trig functions — avoids redundant calls.
    double sin_s = std::sin(s);
    double cos_s = std::cos(s);
    double sin_d = std::sin(d);
    double cos_d = std::cos(d);
    double sin_r = std::sin(r);
    double cos_r = std::cos(r);

    double sin_2s = std::sin(2.0 * s);
    double cos_2s = std::cos(2.0 * s);
    double sin_2d = std::sin(2.0 * d);
    double cos_2d = std::cos(2.0 * d);

    double dc_xx = -(sin_2s * sin_d * cos_r + sin_s * sin_s * sin_2d * sin_r);
    double dc_yy = sin_2s * sin_d * cos_r - cos_s * cos_s * sin_2d * sin_r;
    double dc_zz = sin_2d * sin_r;
    double dc_xy = cos_2s * sin_d * cos_r + 0.5 * sin_2s * sin_2d * sin_r;
    double dc_xz = -(cos_s * cos_d * cos_r + sin_s * cos_2d * sin_r);
    double dc_yz = -(sin_s * cos_d * cos_r - cos_s * cos_2d * sin_r);

    if (iso == 0.0 && clvd == 0.0) {
        return {dc_xx, dc_yy, dc_zz, dc_xy, dc_xz, dc_yz};
    }

    // Null axis b = n × u in NED.
    double bx = cos_d * cos_r * sin_s - sin_r * cos_s;
    double by = -cos_d * cos_r * cos_s - sin_r * sin_s;
    double bz = -sin_d * cos_r;

    double sqrt3 = std::sqrt(3.0);
    double inv_sqrt3 = 1.0 / sqrt3;
    double clvd_xx = (1.0 - 3.0 * bx * bx) * inv_sqrt3;
    double clvd_yy = (1.0 - 3.0 * by * by) * inv_sqrt3;
    double clvd_zz = (1.0 - 3.0 * bz * bz) * inv_sqrt3;
    double clvd_xy = -sqrt3 * bx * by;
    double clvd_xz = -sqrt3 * bx * bz;
    double clvd_yz = -sqrt3 * by * bz;

    double w_dev = std::sqrt(std::max(0.0, 1.0 - iso * iso));
    double w_dc = w_dev * std::sqrt(std::max(0.0, 1.0 - clvd * clvd));
    double w_clvd = w_dev * clvd;
    double w_iso = iso * std::sqrt(2.0 / 3.0);

    double Mxx = w_dc * dc_xx + w_clvd * clvd_xx + w_iso;
    double Myy = w_dc * dc_yy + w_clvd * clvd_yy + w_iso;
    double Mzz = w_dc * dc_zz + w_clvd * clvd_zz + w_iso;
    double Mxy = w_dc * dc_xy + w_clvd * clvd_xy;
    double Mxz = w_dc * dc_xz + w_clvd * clvd_xz;
    double Myz = w_dc * dc_yz + w_clvd * clvd_yz;

    return {Mxx, Myy, Mzz, Mxy, Mxz, Myz};
}
