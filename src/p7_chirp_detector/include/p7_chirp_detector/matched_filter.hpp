// Streaming matched filter with the FFT ("overlap-save").
//
// For every position k it computes
//     mf[k]     = sum_n y[k + n] * conj(h[n])     (h = complex/analytic template)
//     energy[k] = sum_n y[k + n]^2                (n = 0 .. L-1)
// |mf| is the envelope; |mf| / sqrt(energy) is the "match" (0..1).
//
// Overlap-save: the stream is cut into blocks of N samples that overlap by
// L-1 samples. Each block gives N-L+1 finished outputs with one FFT and one
// inverse FFT, and the outputs of consecutive blocks join seamlessly.

#ifndef P7_CHIRP_DETECTOR__MATCHED_FILTER_HPP_
#define P7_CHIRP_DETECTOR__MATCHED_FILTER_HPP_

#include <fftw3.h>

#include <complex>
#include <cstddef>
#include <vector>

namespace p7_chirp_detector
{

class MatchedFilter
{
public:
  MatchedFilter(
    const std::vector<double> & template_real,
    const std::vector<double> & template_imag,
    std::size_t fft_size = 8192);
  ~MatchedFilter();
  MatchedFilter(const MatchedFilter &) = delete;
  MatchedFilter & operator=(const MatchedFilter &) = delete;

  // Feed filtered samples; appends the outputs that are now complete.
  void process(
    const double * y, std::size_t n,
    std::vector<std::complex<double>> & mf_out, std::vector<double> & energy_out);
  // End of stream: also output the positions in the last, partial block.
  void flush(std::vector<std::complex<double>> & mf_out, std::vector<double> & energy_out);

  std::size_t template_length() const {return L_;}
  std::size_t fft_size() const {return N_;}

private:
  void run_block(
    std::size_t valid, std::vector<std::complex<double>> & mf_out,
    std::vector<double> & energy_out);

  std::size_t L_;       // template length
  std::size_t N_;       // FFT size
  std::size_t M_;       // outputs per block = N - L + 1
  std::vector<double> pending_;     // samples of the next block (it starts at pending_[0])
  std::vector<double> prefix_;      // running sum of squares inside a block
  double * in_ = nullptr;
  fftw_complex * half_ = nullptr;   // spectrum of the real block (N/2 + 1 bins)
  fftw_complex * full_ = nullptr;   // full spectrum, multiplied by the kernel
  fftw_complex * out_ = nullptr;
  fftw_complex * kernel_ = nullptr;  // FFT of the reversed, conjugated template
  fftw_plan forward_ = nullptr;
  fftw_plan inverse_ = nullptr;
};

}  // namespace p7_chirp_detector

#endif  // P7_CHIRP_DETECTOR__MATCHED_FILTER_HPP_
