// The prefilter: block-size independence, no start-up jump, notch and passband.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "p7_chirp_detector/sos_filter.hpp"
#include "test_helpers.hpp"

namespace
{

double tone_gain(double freq)
{
  const auto tpl = test_helpers::ping_template();
  p7_chirp_detector::SosFilter f(tpl.sos, tpl.zi);
  const std::size_t n = 38400;      // 100 ms; measure the last 50 ms
  std::vector<double> x(n), y(n);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = std::sin(2 * M_PI * freq * i / 384000.0);
  }
  f.process(x.data(), y.data(), n);
  return *std::max_element(y.begin() + n / 2, y.end());
}

}  // namespace

TEST(SosFilter, ChunkingGivesIdenticalOutput)
{
  const auto tpl = test_helpers::ping_template();
  std::mt19937 rng(1);
  std::normal_distribution<double> g(0.01, 0.02);
  std::vector<double> x(50000), whole(x.size()), parts(x.size());
  for (auto & v : x) {
    v = g(rng);
  }
  p7_chirp_detector::SosFilter a(tpl.sos, tpl.zi), b(tpl.sos, tpl.zi);
  a.process(x.data(), whole.data(), x.size());
  for (std::size_t i = 0, step = 1; i < x.size(); i += step, step = step * 3 % 997 + 1) {
    const std::size_t n = std::min(step, x.size() - i);
    b.process(x.data() + i, parts.data() + i, n);
  }
  EXPECT_EQ(whole, parts);
}

TEST(SosFilter, DcOffsetGivesNoStartupJump)
{
  const auto tpl = test_helpers::ping_template();
  p7_chirp_detector::SosFilter f(tpl.sos, tpl.zi);
  std::vector<double> x(1000, 0.3), y(1000);
  f.process(x.data(), y.data(), x.size());
  for (double v : y) {
    EXPECT_LT(std::abs(v), 1e-9);
  }
}

TEST(SosFilter, NotchAndPassband)
{
  EXPECT_LT(tone_gain(44500.0), 0.03);        // notch: below -30 dB
  EXPECT_NEAR(tone_gain(52000.0), 1.0, 0.13);  // passband: within about 1 dB
  EXPECT_NEAR(tone_gain(30000.0), 1.0, 0.13);
  EXPECT_LT(tone_gain(5000.0), 0.01);         // below the band
}
