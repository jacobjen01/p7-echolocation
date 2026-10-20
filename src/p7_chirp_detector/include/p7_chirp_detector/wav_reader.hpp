// Minimal WAV reader for the offline tool and tests: 16/32-bit integer or
// 32-bit float PCM, read in blocks (long files never sit in memory at once).
// Samples are scaled so that full scale is 1.0, like the Python tool.

#ifndef P7_CHIRP_DETECTOR__WAV_READER_HPP_
#define P7_CHIRP_DETECTOR__WAV_READER_HPP_

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace p7_chirp_detector
{

class WavReader
{
public:
  explicit WavReader(const std::string & path);   // throws std::runtime_error

  int sample_rate() const {return sample_rate_;}
  int channels() const {return channels_;}
  int64_t frames() const {return frames_;}
  // Read up to n frames of one channel; returns the number read (0 = end).
  std::size_t read(double * out, std::size_t n, int channel = 0);

private:
  std::ifstream file_;
  std::string path_;
  int sample_rate_ = 0;
  int channels_ = 0;
  int bytes_per_sample_ = 0;
  bool is_float_ = false;
  int64_t frames_ = 0;
  int64_t frames_left_ = 0;
  std::vector<char> buf_;
};

}  // namespace p7_chirp_detector

#endif  // P7_CHIRP_DETECTOR__WAV_READER_HPP_
