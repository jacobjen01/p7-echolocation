// Converts a microphone's sample positions to ROS time.
//
// Every audio chunk comes with (first_sample_index, stamp). Single stamps
// jitter by milliseconds (USB, scheduling), so we fit a straight line
//     time = intercept + slope * sample_index
// through the points of the last few seconds. The slope is this AudioMoth's
// true sample period (it drifts a little from 1/384000 s), and the random
// jitter averages out. Each mic has its own line, because each has its own clock.

#ifndef P7_CHIRP_DETECTOR__CLOCK_FIT_HPP_
#define P7_CHIRP_DETECTOR__CLOCK_FIT_HPP_

#include <cstdint>
#include <deque>
#include <utility>

namespace p7_chirp_detector
{

class ClockFit
{
public:
  explicit ClockFit(double nominal_rate_hz, double window_s = 10.0);

  void add(int64_t sample_index, int64_t stamp_ns);
  void reset();
  bool ready() const {return !points_.empty();}
  // Estimated time (ns) of a (sub-sample) position; needs ready().
  int64_t stamp_at(double sample_pos) const;
  // Fitted sample rate (Hz); the nominal rate until enough points exist.
  double rate_hz() const {return 1e9 / slope_ns_;}
  std::size_t size() const {return points_.size();}

private:
  void refit();

  double nominal_rate_;
  double window_samples_;
  std::deque<std::pair<int64_t, int64_t>> points_;   // (sample_index, stamp_ns)
  int64_t ref_index_ = 0;     // fit is done relative to these, to keep precision
  int64_t ref_ns_ = 0;
  double slope_ns_;           // ns per sample
  double intercept_ns_ = 0.0;  // time of ref_index_ minus ref_ns_
};

}  // namespace p7_chirp_detector

#endif  // P7_CHIRP_DETECTOR__CLOCK_FIT_HPP_
