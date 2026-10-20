// Helpers for the tests: the real config/template, and synthetic recordings
// with pings at exactly known (fractional) positions.

#ifndef TEST_HELPERS_HPP_
#define TEST_HELPERS_HPP_

#include <fftw3.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <random>
#include <string>
#include <vector>

#include "p7_chirp_detector/detector_config.hpp"
#include "p7_chirp_detector/ping_detector.hpp"

namespace test_helpers
{

inline std::string config_path()
{
  return std::string(P7_PING_DETECTOR_DIR) + "/config/ping_detector.yaml";
}

inline p7_chirp_detector::DetectorConfig config()
{
  return p7_chirp_detector::load_detector_config(config_path());
}

inline p7_chirp_detector::PingTemplate ping_template()
{
  return p7_chirp_detector::load_template(config().template_path);
}

// Delay x by a fractional number of samples (frequency domain), zero-padded.
inline std::vector<double> fractional_shift(const std::vector<double> & x, double delay, int pad)
{
  const int n = static_cast<int>(x.size()) + 2 * pad;
  int nfft = 1;
  while (nfft < n) {
    nfft *= 2;
  }
  std::vector<std::complex<double>> a(static_cast<std::size_t>(nfft));
  for (std::size_t i = 0; i < x.size(); ++i) {
    a[static_cast<std::size_t>(pad) + i] = x[i];
  }
  auto * p = reinterpret_cast<fftw_complex *>(a.data());
  fftw_plan f = fftw_plan_dft_1d(nfft, p, p, FFTW_FORWARD, FFTW_ESTIMATE);
  fftw_execute(f);
  fftw_destroy_plan(f);
  for (int k = 0; k < nfft; ++k) {
    const double freq = (k <= nfft / 2 ? k : k - nfft) / static_cast<double>(nfft);
    a[static_cast<std::size_t>(k)] *= std::polar(1.0, -2.0 * M_PI * freq * delay);
  }
  // keep the Nyquist bin real so the result stays real
  a[static_cast<std::size_t>(nfft / 2)] = std::real(a[static_cast<std::size_t>(nfft / 2)]);
  fftw_plan b = fftw_plan_dft_1d(nfft, p, p, FFTW_BACKWARD, FFTW_ESTIMATE);
  fftw_execute(b);
  fftw_destroy_plan(b);
  std::vector<double> out(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    out[static_cast<std::size_t>(i)] = std::real(a[static_cast<std::size_t>(i)]) / nfft;
  }
  return out;
}

// Noise plus copies of the (filtered) template whose first sample lies at
// the given fractional positions. Returns the samples (full scale 1.0).
inline std::vector<double> recording(
  const p7_chirp_detector::PingTemplate & tpl, const std::vector<double> & starts,
  double seconds, std::vector<double> amplitudes = {}, double noise = 1e-4, unsigned seed = 1)
{
  const auto n = static_cast<std::size_t>(seconds * tpl.sample_rate);
  std::vector<double> x(n);
  std::mt19937 rng(seed);
  std::normal_distribution<double> gauss(0.0, noise);
  for (auto & v : x) {
    v = gauss(rng);
  }
  const int pad = 32;
  for (std::size_t i = 0; i < starts.size(); ++i) {
    const double amp = amplitudes.empty() ? 0.5 : amplitudes[i];
    const double s = starts[i];
    const auto base = static_cast<int64_t>(std::floor(s));
    const auto shifted = fractional_shift(tpl.samples, s - static_cast<double>(base), pad);
    for (std::size_t k = 0; k < shifted.size(); ++k) {
      const int64_t idx = base - pad + static_cast<int64_t>(k);
      if (idx >= 0 && idx < static_cast<int64_t>(n)) {
        x[static_cast<std::size_t>(idx)] += amp * shifted[k];
      }
    }
  }
  return x;
}

// Run a detector over x in blocks of `block` samples (0 = all at once).
inline std::vector<p7_chirp_detector::Detection> detect(
  const std::vector<double> & x, std::size_t block = 7680,
  p7_chirp_detector::EchoWindow echo = {}, int64_t offset = 0)
{
  const auto cfg = config();
  p7_chirp_detector::PingDetector det(cfg.detection, ping_template(), offset, echo);
  std::vector<p7_chirp_detector::Detection> all;
  if (block == 0) {
    block = x.size();
  }
  for (std::size_t i = 0; i < x.size(); i += block) {
    auto d = det.process(x.data() + i, std::min(block, x.size() - i));
    all.insert(all.end(), d.begin(), d.end());
  }
  auto d = det.flush();
  all.insert(all.end(), d.begin(), d.end());
  return all;
}

}  // namespace test_helpers

#endif  // TEST_HELPERS_HPP_
