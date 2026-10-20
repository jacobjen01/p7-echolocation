#include "p7_chirp_detector/matched_filter.hpp"

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace p7_chirp_detector
{

namespace
{
// FFTW's planner is not thread-safe; executing plans is.
std::mutex & planner_mutex()
{
  static std::mutex m;
  return m;
}
}  // namespace

MatchedFilter::MatchedFilter(
  const std::vector<double> & template_real,
  const std::vector<double> & template_imag,
  std::size_t fft_size)
: L_(template_real.size()), N_(fft_size), M_(0)
{
  if (L_ == 0 || template_imag.size() != L_) {
    throw std::invalid_argument("MatchedFilter: bad template");
  }
  if (N_ < 2 * L_ || N_ % 2 != 0) {
    throw std::invalid_argument("MatchedFilter: fft_size must be even and >= 2 x template length");
  }
  M_ = N_ - L_ + 1;
  prefix_.resize(N_ + 1);
  {
    std::lock_guard<std::mutex> lock(planner_mutex());
    in_ = fftw_alloc_real(N_);
    half_ = fftw_alloc_complex(N_ / 2 + 1);
    full_ = fftw_alloc_complex(N_);
    out_ = fftw_alloc_complex(N_);
    kernel_ = fftw_alloc_complex(N_);
    forward_ = fftw_plan_dft_r2c_1d(static_cast<int>(N_), in_, half_, FFTW_ESTIMATE);
    inverse_ = fftw_plan_dft_1d(static_cast<int>(N_), full_, out_, FFTW_BACKWARD, FFTW_ESTIMATE);
    // kernel g[m] = conj(h[L-1-m]): correlation = convolution with g
    fftw_complex * g = fftw_alloc_complex(N_);
    for (std::size_t m = 0; m < N_; ++m) {
      g[m][0] = m < L_ ? template_real[L_ - 1 - m] : 0.0;
      g[m][1] = m < L_ ? -template_imag[L_ - 1 - m] : 0.0;
    }
    fftw_plan p = fftw_plan_dft_1d(static_cast<int>(N_), g, kernel_, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_execute(p);
    fftw_destroy_plan(p);
    fftw_free(g);
  }
  pending_.reserve(2 * N_);
}

MatchedFilter::~MatchedFilter()
{
  std::lock_guard<std::mutex> lock(planner_mutex());
  fftw_destroy_plan(forward_);
  fftw_destroy_plan(inverse_);
  fftw_free(in_);
  fftw_free(half_);
  fftw_free(full_);
  fftw_free(out_);
  fftw_free(kernel_);
}

void MatchedFilter::process(
  const double * y, std::size_t n,
  std::vector<std::complex<double>> & mf_out, std::vector<double> & energy_out)
{
  pending_.insert(pending_.end(), y, y + n);
  std::size_t used = 0;
  while (pending_.size() - used >= N_) {
    std::copy(pending_.begin() + used, pending_.begin() + used + N_, in_);
    run_block(M_, mf_out, energy_out);
    used += M_;
  }
  if (used > 0) {
    pending_.erase(pending_.begin(), pending_.begin() + used);
  }
}

void MatchedFilter::flush(
  std::vector<std::complex<double>> & mf_out, std::vector<double> & energy_out)
{
  if (pending_.size() < L_) {
    pending_.clear();
    return;
  }
  const std::size_t valid = pending_.size() - L_ + 1;   // < M_ here
  std::fill(in_, in_ + N_, 0.0);
  std::copy(pending_.begin(), pending_.end(), in_);
  run_block(valid, mf_out, energy_out);
  pending_.clear();
}

void MatchedFilter::run_block(
  std::size_t valid, std::vector<std::complex<double>> & mf_out,
  std::vector<double> & energy_out)
{
  // energy under the template for every output position, from prefix sums
  prefix_[0] = 0.0;
  for (std::size_t i = 0; i < N_; ++i) {
    prefix_[i + 1] = prefix_[i] + in_[i] * in_[i];
  }
  fftw_execute(forward_);
  // The block is real, so its spectrum is symmetric: rebuild the negative
  // frequencies from the positive ones, then multiply by the kernel.
  const std::size_t half = N_ / 2;
  for (std::size_t f = 0; f < N_; ++f) {
    double re, im;
    if (f <= half) {
      re = half_[f][0];
      im = half_[f][1];
    } else {
      re = half_[N_ - f][0];
      im = -half_[N_ - f][1];
    }
    const double kr = kernel_[f][0];
    const double ki = kernel_[f][1];
    full_[f][0] = re * kr - im * ki;
    full_[f][1] = re * ki + im * kr;
  }
  fftw_execute(inverse_);
  const double scale = 1.0 / static_cast<double>(N_);
  for (std::size_t t = 0; t < valid; ++t) {
    // output k + t sits at index L-1+t of the circular convolution
    const std::size_t j = L_ - 1 + t;
    mf_out.emplace_back(out_[j][0] * scale, out_[j][1] * scale);
    energy_out.push_back(prefix_[t + L_] - prefix_[t]);
  }
}

}  // namespace p7_chirp_detector
