#include "validation.h"

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <typename F> void expect_throw(const std::string &name, F &&f) {
    try {
        f();
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("expected failure: " + name);
}

fm::PlanAxesView valid_axes() {
    static const std::vector<int> strike {1, 2};
    static const std::vector<int> dip {1};
    static const std::vector<int> rake {2, 1};
    static const std::vector<int> iso {1, 2};
    static const std::vector<int> clvd {2, 1};
    static const std::vector<int> location {1, 2};
    static const std::vector<int> frequency {1};
    static const std::vector<int> duration {2, 1};
    return {strike, dip, rake, iso, clvd, location, frequency, duration};
}

} // namespace

int main() {
    if (fm::checked_add(2, 3, "sum") != 5 || fm::checked_mul(3, 4, "product") != 12)
        return 1;
    expect_throw("checked_add overflow",
                 [] { fm::checked_add(std::numeric_limits<size_t>::max(), 1, "sum"); });
    expect_throw("checked_mul overflow",
                 [] { fm::checked_mul(std::numeric_limits<size_t>::max(), 2, "product"); });

    const fm::ParaspaceSizes sizes {2, 1, 2, 2, 2, 2, 1, 2};
    // product = 2 * 1 * 2 * 2 * 2 * 2 * 1 * 2 = 64
    fm::validate_plan_axes(64, valid_axes(), sizes);
    expect_throw("zero trials", [&] { fm::validate_plan_axes(0, valid_axes(), sizes); });
    expect_throw("product mismatch", [&] { fm::validate_plan_axes(63, valid_axes(), sizes); });

    using AxisMember = const std::vector<int> *fm::PlanAxesView::*;
    const std::vector<AxisMember> axis_members {
        &fm::PlanAxesView::strike,    &fm::PlanAxesView::dip,      &fm::PlanAxesView::rake,
        &fm::PlanAxesView::iso,       &fm::PlanAxesView::clvd,     &fm::PlanAxesView::location,
        &fm::PlanAxesView::frequency, &fm::PlanAxesView::duration,
    };
    std::vector<int> empty_axis {};
    for (AxisMember member : axis_members) {
        auto axes = valid_axes();
        axes.*member = &empty_axis;
        expect_throw("empty axis", [&] { fm::validate_plan_axes(64, axes, sizes); });
    }
    std::vector<int> invalid_zero {0};
    for (AxisMember member : axis_members) {
        auto axes = valid_axes();
        axes.*member = &invalid_zero;
        expect_throw("zero index", [&] { fm::validate_plan_axes(32, axes, sizes); });
    }

    std::vector<int> invalid_location {1, 3};
    auto axes = valid_axes();
    axes.location = &invalid_location;
    expect_throw("location index out of range", [&] { fm::validate_plan_axes(64, axes, sizes); });

    std::vector<int> invalid_iso {1, 3};
    axes = valid_axes();
    axes.iso = &invalid_iso;
    expect_throw("iso index out of range", [&] { fm::validate_plan_axes(64, axes, sizes); });

    std::vector<int> invalid_clvd {1, 3};
    axes = valid_axes();
    axes.clvd = &invalid_clvd;
    expect_throw("clvd index out of range", [&] { fm::validate_plan_axes(64, axes, sizes); });

    const double finite[] = {0.0, -1.0, 2.0};
    fm::validate_finite(finite, 3, "finite");
    const double nan_values[] = {std::numeric_limits<double>::quiet_NaN()};
    expect_throw("NaN input", [&] { fm::validate_finite(nan_values, 1, "nan"); });
    const double inf_values[] = {std::numeric_limits<double>::infinity()};
    expect_throw("Inf input", [&] { fm::validate_finite(inf_values, 1, "inf"); });

    std::cout << "preflight_test: PASS" << std::endl;
    return 0;
}
