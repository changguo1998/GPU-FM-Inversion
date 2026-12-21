#include "mt_utils.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

constexpr double DEG2RAD = M_PI / 180.0;

void expect_near(double actual, double expected, double tol, const std::string &label) {
    if (!std::isfinite(actual) || std::fabs(actual - expected) > tol) {
        throw std::runtime_error(label + ": expected " + std::to_string(expected) + ", got " +
                                 std::to_string(actual));
    }
}

void expect_mt_near(const MomentTensor &actual, const MomentTensor &expected, double tol,
                    const std::string &label) {
    expect_near(actual.Mxx, expected.Mxx, tol, label + ".Mxx");
    expect_near(actual.Myy, expected.Myy, tol, label + ".Myy");
    expect_near(actual.Mzz, expected.Mzz, tol, label + ".Mzz");
    expect_near(actual.Mxy, expected.Mxy, tol, label + ".Mxy");
    expect_near(actual.Mxz, expected.Mxz, tol, label + ".Mxz");
    expect_near(actual.Myz, expected.Myz, tol, label + ".Myz");
}

double frob_sq(const MomentTensor &m) {
    return m.Mxx * m.Mxx + m.Myy * m.Myy + m.Mzz * m.Mzz +
           2.0 * (m.Mxy * m.Mxy + m.Mxz * m.Mxz + m.Myz * m.Myz);
}

} // namespace

int main() {
    // 1. 3-arg vs 5-arg exact match at (0, 0).
    const MomentTensor dc3 = sdr_to_mt(30.0 * DEG2RAD, 60.0 * DEG2RAD, 90.0 * DEG2RAD);
    const MomentTensor dc5 = sdr_to_mt(30.0 * DEG2RAD, 60.0 * DEG2RAD, 90.0 * DEG2RAD, 0.0, 0.0);
    expect_mt_near(dc5, dc3, 0.0, "dc_match");

    // 2. Reference values cross-checked against Julia MT.sdr_to_mt (tolerance < 1e-13).
    const MomentTensor ref1 {0.09687457551458947, -0.48852324578671263, 0.8815466188287586,
                             0.5069693845669907,  0.23999999999999985,  -0.4156921938165304};
    const MomentTensor got1 = sdr_to_mt(30.0 * DEG2RAD, 60.0 * DEG2RAD, 90.0 * DEG2RAD, 0.2, -0.2);
    expect_mt_near(got1, ref1, 1e-13, "ref1");
    expect_near(frob_sq(got1), 2.0, 1e-12, "ref1.frob_sq");
    expect_near(got1.Mxx + got1.Myy + got1.Mzz, std::sqrt(6.0) * 0.2, 1e-12, "ref1.trace");

    const MomentTensor ref2 {0.589791059148972,     -0.7891912757465906, -0.7803956805156524,
                             -0.012062001101766709, 0.4331888913868345,  -0.14951589160160558};
    const MomentTensor got2 =
        sdr_to_mt(125.0 * DEG2RAD, 40.0 * DEG2RAD, -35.0 * DEG2RAD, -0.4, 0.35);
    expect_mt_near(got2, ref2, 1e-13, "ref2");
    expect_near(frob_sq(got2), 2.0, 1e-12, "ref2.frob_sq");
    expect_near(got2.Mxx + got2.Myy + got2.Mzz, std::sqrt(6.0) * -0.4, 1e-12, "ref2.trace");

    // 3. Pure ISO (explosion / implosion).
    const double iso_val = std::sqrt(2.0 / 3.0);
    expect_mt_near(sdr_to_mt(10.0 * DEG2RAD, 45.0 * DEG2RAD, 20.0 * DEG2RAD, 1.0, 0.3),
                   {iso_val, iso_val, iso_val, 0.0, 0.0, 0.0}, 1e-12, "pure_explosion");
    expect_mt_near(sdr_to_mt(10.0 * DEG2RAD, 45.0 * DEG2RAD, 20.0 * DEG2RAD, -1.0, -0.3),
                   {-iso_val, -iso_val, -iso_val, 0.0, 0.0, 0.0}, 1e-12, "pure_implosion");

    // 4. CLVD invariants (norm² == 2, trace == 0 when iso == 0).
    const MomentTensor clvd_pos =
        sdr_to_mt(30.0 * DEG2RAD, 60.0 * DEG2RAD, 90.0 * DEG2RAD, 0.0, 0.5);
    const MomentTensor clvd_neg =
        sdr_to_mt(30.0 * DEG2RAD, 60.0 * DEG2RAD, 90.0 * DEG2RAD, 0.0, -0.5);
    expect_near(frob_sq(clvd_pos), 2.0, 1e-12, "clvd_pos.frob_sq");
    expect_near(clvd_pos.Mxx + clvd_pos.Myy + clvd_pos.Mzz, 0.0, 1e-12, "clvd_pos.trace");
    expect_near(frob_sq(clvd_neg), 2.0, 1e-12, "clvd_neg.frob_sq");
    expect_near(clvd_neg.Mxx + clvd_neg.Myy + clvd_neg.Mzz, 0.0, 1e-12, "clvd_neg.trace");

    std::cout << "mt_utils_test: PASS" << std::endl;
    return 0;
}
