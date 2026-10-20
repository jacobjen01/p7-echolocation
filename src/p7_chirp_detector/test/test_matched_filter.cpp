// Overlap-save must give the same numbers as the direct sum, for any chunking.

#include <gtest/gtest.h>

#include <complex>
#include <random>
#include <vector>

#include "p7_chirp_detector/matched_filter.hpp"

TEST(MatchedFilter, EqualsDirectCorrelationForAnyChunking)
{
  std::mt19937 rng(3);
  std::normal_distribution<double> g(0.0, 1.0);
  const std::size_t L = 100, n = 5000;
  std::vector<double> hr(L), hi(L), y(n);
  for (auto & v : hr) {
    v = g(rng);
  }
  for (auto & v : hi) {
    v = g(rng);
  }
  for (auto & v : y) {
    v = g(rng);
  }

  // direct: c[k] = sum y[k+i] * conj(h[i]),  e[k] = sum y[k+i]^2
  std::vector<std::complex<double>> c_ref(n - L + 1);
  std::vector<double> e_ref(n - L + 1);
  for (std::size_t k = 0; k + L <= n; ++k) {
    std::complex<double> c = 0.0;
    double e = 0.0;
    for (std::size_t i = 0; i < L; ++i) {
      c += y[k + i] * std::complex<double>(hr[i], -hi[i]);
      e += y[k + i] * y[k + i];
    }
    c_ref[k] = c;
    e_ref[k] = e;
  }

  for (std::size_t chunk : {1u, 37u, 512u, 5000u}) {
    p7_chirp_detector::MatchedFilter mf(hr, hi, 512);
    std::vector<std::complex<double>> c;
    std::vector<double> e;
    for (std::size_t i = 0; i < n; i += chunk) {
      mf.process(y.data() + i, std::min(chunk, n - i), c, e);
    }
    mf.flush(c, e);
    ASSERT_EQ(c.size(), c_ref.size()) << "chunk " << chunk;
    for (std::size_t k = 0; k < c.size(); ++k) {
      EXPECT_NEAR(std::abs(c[k] - c_ref[k]), 0.0, 1e-9) << "k " << k;
      EXPECT_NEAR(e[k], e_ref[k], 1e-9);
    }
  }
}

TEST(MatchedFilter, RejectsTooSmallFft)
{
  std::vector<double> h(100, 1.0);
  EXPECT_THROW(p7_chirp_detector::MatchedFilter(h, h, 128), std::invalid_argument);
}
