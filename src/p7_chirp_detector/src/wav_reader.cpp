#include "p7_chirp_detector/wav_reader.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

namespace p7_chirp_detector
{

namespace
{

uint32_t u32(const char * p)
{
  uint32_t v;
  std::memcpy(&v, p, 4);     // WAV is little-endian, like x86 and ARM64
  return v;
}

uint16_t u16(const char * p)
{
  uint16_t v;
  std::memcpy(&v, p, 2);
  return v;
}

}  // namespace

WavReader::WavReader(const std::string & path)
: file_(path, std::ios::binary), path_(path)
{
  if (!file_) {
    throw std::runtime_error("cannot open " + path);
  }
  char head[12];
  if (!file_.read(head, 12) || std::memcmp(head, "RIFF", 4) || std::memcmp(head + 8, "WAVE", 4)) {
    throw std::runtime_error(path + " is not a WAV file");
  }
  file_.seekg(0, std::ios::end);
  const int64_t file_size = file_.tellg();
  file_.seekg(12);
  bool have_fmt = false;
  int format = 0;
  int bits = 0;
  char chunk[8];
  while (file_.read(chunk, 8)) {
    const uint32_t size = u32(chunk + 4);
    if (!std::memcmp(chunk, "fmt ", 4)) {
      std::vector<char> f(size);
      file_.read(f.data(), size);
      if (size < 16) {
        throw std::runtime_error(path + ": bad fmt chunk");
      }
      format = u16(f.data());
      channels_ = u16(f.data() + 2);
      sample_rate_ = static_cast<int>(u32(f.data() + 4));
      bits = u16(f.data() + 14);
      if (format == 0xFFFE && size >= 26) {     // WAVE_FORMAT_EXTENSIBLE
        format = u16(f.data() + 24);
      }
      have_fmt = true;
    } else if (!std::memcmp(chunk, "data", 4)) {
      if (!have_fmt) {
        throw std::runtime_error(path + ": data before fmt");
      }
      if (format == 1 && (bits == 16 || bits == 32)) {
        is_float_ = false;
      } else if (format == 3 && bits == 32) {
        is_float_ = true;
      } else {
        throw std::runtime_error(
                path + ": unsupported WAV format " + std::to_string(format) + " with " +
                std::to_string(bits) + " bits");
      }
      bytes_per_sample_ = bits / 8;
      const int64_t avail = file_size - static_cast<int64_t>(file_.tellg());
      const int64_t bytes = std::min<int64_t>(size, avail);
      frames_ = bytes / (bytes_per_sample_ * channels_);
      frames_left_ = frames_;
      return;
    } else {
      file_.seekg(size + (size & 1), std::ios::cur);   // chunks are padded to even size
    }
  }
  throw std::runtime_error(path + ": no audio data");
}

std::size_t WavReader::read(double * out, std::size_t n, int channel)
{
  if (channel < 0 || channel >= channels_) {
    throw std::runtime_error(path_ + ": channel " + std::to_string(channel) + " does not exist");
  }
  const auto frames = static_cast<std::size_t>(std::min<int64_t>(n, frames_left_));
  const std::size_t frame_bytes = static_cast<std::size_t>(bytes_per_sample_ * channels_);
  buf_.resize(frames * frame_bytes);
  file_.read(buf_.data(), static_cast<std::streamsize>(buf_.size()));
  const std::size_t got = static_cast<std::size_t>(file_.gcount()) / frame_bytes;
  for (std::size_t i = 0; i < got; ++i) {
    const char * s = buf_.data() + i * frame_bytes + channel * bytes_per_sample_;
    if (is_float_) {
      float v;
      std::memcpy(&v, s, 4);
      out[i] = static_cast<double>(v);
    } else if (bytes_per_sample_ == 2) {
      int16_t v;
      std::memcpy(&v, s, 2);
      out[i] = v / 32768.0;
    } else {
      int32_t v;
      std::memcpy(&v, s, 4);
      out[i] = v / 2147483648.0;
    }
  }
  frames_left_ -= static_cast<int64_t>(got);
  return got;
}

}  // namespace p7_chirp_detector
