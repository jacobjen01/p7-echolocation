#include "p7_chirp_detector/clock_fit.hpp"

#include <cmath>

namespace p7_chirp_detector
{

ClockFit::ClockFit(double nominal_rate_hz, double window_s)
: nominal_rate_(nominal_rate_hz),
  window_samples_(window_s * nominal_rate_hz),
  slope_ns_(1e9 / nominal_rate_hz)
{
}

void ClockFit::reset()
{
  points_.clear();
  slope_ns_ = 1e9 / nominal_rate_;
  intercept_ns_ = 0.0;
}

void ClockFit::add(int64_t sample_index, int64_t stamp_ns)
{
  if (!points_.empty() && sample_index <= points_.back().first) {
    return;   // only newer data adds information
  }
  points_.emplace_back(sample_index, stamp_ns);
  while (points_.size() > 2 &&
    static_cast<double>(sample_index - points_.front().first) > window_samples_)
  {
    points_.pop_front();
  }
  refit();
}

void ClockFit::refit()
{
  ref_index_ = points_.back().first;
  ref_ns_ = points_.back().second;
  const double n = static_cast<double>(points_.size());
  double mx = 0.0, my = 0.0;
  for (const auto & pt : points_) {
    mx += static_cast<double>(pt.first - ref_index_);
    my += static_cast<double>(pt.second - ref_ns_);
  }
  mx /= n;
  my /= n;
  double sxx = 0.0, sxy = 0.0;
  for (const auto & pt : points_) {
    const double dx = static_cast<double>(pt.first - ref_index_) - mx;
    const double dy = static_cast<double>(pt.second - ref_ns_) - my;
    sxx += dx * dx;
    sxy += dx * dy;
  }
  // Need at least ~50 ms of span before trusting the fitted slope.
  const double span = static_cast<double>(points_.back().first - points_.front().first);
  if (points_.size() >= 2 && span > 0.05 * nominal_rate_ && sxx > 0.0) {
    slope_ns_ = sxy / sxx;
  } else {
    slope_ns_ = 1e9 / nominal_rate_;
  }
  intercept_ns_ = my - slope_ns_ * mx;
}

int64_t ClockFit::stamp_at(double sample_pos) const
{
  const double dx = sample_pos - static_cast<double>(ref_index_);
  return ref_ns_ + static_cast<int64_t>(std::llround(intercept_ns_ + slope_ns_ * dx));
}

}  // namespace p7_chirp_detector
