#include "validation.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace fm {

size_t checked_add(size_t lhs, size_t rhs, const std::string &context) {
    if (rhs > std::numeric_limits<size_t>::max() - lhs)
        throw std::runtime_error(context + ": size addition overflow");
    return lhs + rhs;
}

size_t checked_mul(size_t lhs, size_t rhs, const std::string &context) {
    if (lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs)
        throw std::runtime_error(context + ": size multiplication overflow");
    return lhs * rhs;
}

namespace {

uint64_t checked_mul_u64(uint64_t lhs, uint64_t rhs, const std::string &context) {
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs)
        throw std::runtime_error(context + ": uint64 multiplication overflow");
    return lhs * rhs;
}

void validate_axis_vector(const std::vector<int> &indices, size_t axis_size, const char *name) {
    if (indices.empty())
        throw std::runtime_error(std::string("plan axis ") + name + " must not be empty");
    for (size_t pos = 0; pos < indices.size(); ++pos) {
        const int index = indices[pos];
        if (index < 1 || static_cast<size_t>(index) > axis_size) {
            throw std::runtime_error(std::string("plan axis ") + name + " entry " +
                                     std::to_string(pos) + " has invalid index " +
                                     std::to_string(index));
        }
    }
}

} // namespace

void validate_plan_axes(int64_t n_trials, const PlanAxesView &axes, const ParaspaceSizes &sizes) {
    if (n_trials <= 0)
        throw std::runtime_error("N_trials must be positive");

    validate_axis_vector(*axes.strike, sizes.strike, "strike");
    validate_axis_vector(*axes.dip, sizes.dip, "dip");
    validate_axis_vector(*axes.rake, sizes.rake, "rake");
    validate_axis_vector(*axes.iso, sizes.iso, "iso");
    validate_axis_vector(*axes.clvd, sizes.clvd, "clvd");
    validate_axis_vector(*axes.location, sizes.location, "location");
    validate_axis_vector(*axes.frequency, sizes.frequency, "frequency");
    validate_axis_vector(*axes.duration, sizes.duration, "duration");

    uint64_t product = 1;
    product = checked_mul_u64(product, axes.strike->size(), "plan N_trials");
    product = checked_mul_u64(product, axes.dip->size(), "plan N_trials");
    product = checked_mul_u64(product, axes.rake->size(), "plan N_trials");
    product = checked_mul_u64(product, axes.iso->size(), "plan N_trials");
    product = checked_mul_u64(product, axes.clvd->size(), "plan N_trials");
    product = checked_mul_u64(product, axes.location->size(), "plan N_trials");
    product = checked_mul_u64(product, axes.frequency->size(), "plan N_trials");
    product = checked_mul_u64(product, axes.duration->size(), "plan N_trials");

    if (product != static_cast<uint64_t>(n_trials)) {
        throw std::runtime_error("plan N_trials mismatch: stored " + std::to_string(n_trials) +
                                 ", axis product " + std::to_string(product));
    }
}

void validate_finite(const double *values, size_t count, const std::string &context) {
    if (values == nullptr && count != 0)
        throw std::runtime_error(context + ": null numeric input");
    for (size_t index = 0; index < count; ++index) {
        if (!std::isfinite(values[index]))
            throw std::runtime_error(context + ": non-finite value at index " +
                                     std::to_string(index));
    }
}

} // namespace fm
