// Causal IIR filter made of second-order sections (biquads), run block by
// block with its state carried over. Same arithmetic as scipy.signal.sosfilt.

#ifndef P7_CHIRP_DETECTOR__SOS_FILTER_HPP_
#define P7_CHIRP_DETECTOR__SOS_FILTER_HPP_

#include <array>
#include <cstddef>
#include <vector>

namespace p7_chirp_detector
{

class SosFilter
{
public:
  // sos rows: b0 b1 b2 a0 a1 a2 (a0 must be 1). zi_unit: the steady-state
  // filter state for a constant input of 1.0 (scipy.signal.sosfilt_zi).
  SosFilter(
    std::vector<std::array<double, 6>> sos,
    std::vector<std::array<double, 2>> zi_unit);

  // Filter n samples. On the first call the state starts as if the first
  // sample had always been there, so a DC offset causes no start-up jump.
  void process(const double * x, double * y, std::size_t n);
  void reset();

private:
  std::vector<std::array<double, 6>> sos_;
  std::vector<std::array<double, 2>> zi_unit_;
  std::vector<std::array<double, 2>> state_;
  bool started_ = false;
};

}  // namespace p7_chirp_detector

#endif  // P7_CHIRP_DETECTOR__SOS_FILTER_HPP_
