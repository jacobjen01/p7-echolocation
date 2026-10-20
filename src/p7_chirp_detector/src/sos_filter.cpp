#include "p7_chirp_detector/sos_filter.hpp"

#include <stdexcept>
#include <utility>
#include <vector>

namespace p7_chirp_detector
{

SosFilter::SosFilter(
  std::vector<std::array<double, 6>> sos,
  std::vector<std::array<double, 2>> zi_unit)
: sos_(std::move(sos)), zi_unit_(std::move(zi_unit)), state_(sos_.size())
{
  if (sos_.size() != zi_unit_.size()) {
    throw std::invalid_argument("SosFilter: sos and zi must have the same number of rows");
  }
}

void SosFilter::reset()
{
  started_ = false;
}

void SosFilter::process(const double * x, double * y, std::size_t n)
{
  if (n == 0) {
    return;
  }
  if (!started_) {
    for (std::size_t s = 0; s < sos_.size(); ++s) {
      state_[s] = {zi_unit_[s][0] * x[0], zi_unit_[s][1] * x[0]};
    }
    started_ = true;
  }
  const std::size_t sections = sos_.size();
  for (std::size_t i = 0; i < n; ++i) {
    double cur = x[i];
    for (std::size_t s = 0; s < sections; ++s) {
      // transposed direct form II, exactly like scipy's sosfilt
      const auto & c = sos_[s];
      auto & z = state_[s];
      const double out = c[0] * cur + z[0];
      z[0] = c[1] * cur - c[4] * out + z[1];
      z[1] = c[2] * cur - c[5] * out;
      cur = out;
    }
    y[i] = cur;
  }
}

}  // namespace p7_chirp_detector
