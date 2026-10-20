// The clock fit must average out timestamp jitter and follow clock drift.

#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "p7_chirp_detector/clock_fit.hpp"

TEST(ClockFit, AveragesJitterAndTracksDrift)
{
  const double true_rate = 384000.0 * (1.0 + 20e-6);     // AudioMoth 20 ppm fast
  const int64_t t0 = 1'700'000'000'000'000'000;
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> jitter(-2e6, 2e6);   // +-2 ms
  p7_chirp_detector::ClockFit fit(384000.0, 10.0);
  for (int64_t idx = 0; idx < 20 * 384000; idx += 7680) {
    fit.add(idx, t0 + static_cast<int64_t>(idx / true_rate * 1e9 + jitter(rng)));
  }
  const double pos = 19.5 * 384000;
  const double truth = t0 + pos / true_rate * 1e9;
  EXPECT_LT(std::abs(fit.stamp_at(pos) - truth), 0.5e6);     // within 0.5 ms
  EXPECT_NEAR(fit.rate_hz() / true_rate, 1.0, 20e-6);
}

TEST(ClockFit, NominalRateUntilEnoughSpan)
{
  p7_chirp_detector::ClockFit fit(384000.0);
  fit.add(1000, 5'000'000'000);
  EXPECT_DOUBLE_EQ(fit.rate_hz(), 384000.0);
  EXPECT_EQ(fit.stamp_at(1000 + 384), 5'000'000'000 + 1'000'000);
}
