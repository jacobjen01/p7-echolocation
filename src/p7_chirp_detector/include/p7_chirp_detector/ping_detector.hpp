// Streaming ping detector for ONE microphone: audio blocks in, detections out.
// A line-by-line port of p7_ping_detector/detect.py (the offline reference);
// keep the two in sync. Steps per block:
//   1. prefilter (bandpass + notches)            -> SosFilter
//   2. matched filter, envelope, energy          -> MatchedFilter
//   3. noise floor = median envelope per window (each sample is judged
//      against the PREVIOUS window, so block sizes do not change results)
//   4. first threshold crossing -> highest point within search_ms -> match
//      gate -> parabola for the sub-sample position -> hold-off
//   5. quality: SNR, match, PSLR, clipping, interval, flags
// Optionally the raw audio and envelope right after each ping (the "echo
// window") are attached; a detection is then returned once that window is
// complete.

#ifndef P7_CHIRP_DETECTOR__PING_DETECTOR_HPP_
#define P7_CHIRP_DETECTOR__PING_DETECTOR_HPP_

#include <complex>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "p7_chirp_detector/detector_config.hpp"
#include "p7_chirp_detector/matched_filter.hpp"
#include "p7_chirp_detector/sos_filter.hpp"

namespace p7_chirp_detector
{

// Same bit values as the FLAG_* constants in p7_interfaces/msg/PingDetection.
// Their order is also the order of the names in the CSV "quality" column.
enum Flag : uint16_t
{
  LOW_SNR = 1,
  LOW_MATCH = 2,
  CLIPPED = 4,
  LOW_PSLR = 8,
  NEAR_EDGE = 16,
  MISSED_BEFORE = 32,
  INTERVAL_SHORT = 64,
  INTERVAL_LONG = 128,
  AFTER_GAP = 256,
};

// "ok" or e.g. "low_match;clipped" (the same text as the Python tool).
std::string flags_to_string(uint16_t flags);

struct Detection
{
  int64_t ping_index = 0;         // counts this detector's pings from 0
  int64_t sample_index = 0;       // ping onset (stream index), rounded
  double sample_pos = 0.0;        // ping onset (stream index), sub-sample
  double time_s = 0.0;            // sample_pos / sample_rate
  double snr_db = 0.0;
  double match = 0.0;
  double pslr_db = 0.0;           // NaN if it could not be measured
  bool clipped = false;
  int clipped_samples = 0;
  std::optional<double> interval_samples;   // since the previous ping
  int missed_before = 0;
  uint16_t flags = 0;
  int64_t peak_index = 0;         // matched-filter index of the envelope peak (stream index)
  double noise_floor = 0.0;       // envelope noise floor used for the SNR
  // echo window (only when enabled): index i = i samples after the direct path
  std::vector<int16_t> echo_raw;  // from the ping onset
  std::vector<float> echo_envelope;   // from the direct-path peak
};

struct EchoWindow
{
  double start_ms = 0.0;          // relative to the direct path; >= -clip_pre_ms
  double end_ms = 0.0;            // <= start_ms: no echo window
  bool raw = true;
  bool envelope = true;
  bool enabled() const {return end_ms > start_ms && (raw || envelope);}
};

class PingDetector
{
public:
  // stream_offset: stream index of the first sample that will be fed in.
  PingDetector(
    const DetectionParams & params, const PingTemplate & tpl,
    int64_t stream_offset = 0, EchoWindow echo = EchoWindow{}, std::size_t fft_size = 8192);

  // x: raw samples, full scale = 1.0. Returns the pings that are decided.
  std::vector<Detection> process(const double * x, std::size_t n);
  // End of stream: decide the rest (flagged NEAR_EDGE where cut off).
  std::vector<Detection> flush();
  // The next detection gets AFTER_GAP (used after a reset because of a gap).
  void mark_after_gap() {after_gap_ = true;}

  int64_t samples_in() const {return n_in_;}
  int64_t stream_offset() const {return offset_;}

private:
  int64_t mf_end() const {return mf0_ + static_cast<int64_t>(mf_.size());}
  double env(int64_t k) const {return std::abs(mf_[static_cast<std::size_t>(k - mf0_)]);}
  void update_floors(bool final);
  std::optional<double> floor_at(int64_t k) const;
  int64_t known_until() const;
  void scan(bool final);
  bool make_detection(int64_t c, bool final);
  void finish_echo_windows(bool final, std::vector<Detection> & out);
  void trim();

  DetectionParams p_;
  int64_t offset_;
  double fs_;
  SosFilter prefilter_;
  MatchedFilter matched_;
  int64_t L_;
  int64_t n_search_, n_side0_, n_side1_, lookahead_, n_hold_, n_win_, n_clip_pre_;
  double period_, tol_, ratio_, onset_offset_;
  EchoWindow echo_;
  int64_t echo_i0_ = 0, echo_n_ = 0;

  int64_t n_in_ = 0;                          // raw samples received
  std::deque<std::complex<double>> mf_;       // matched-filter output
  std::deque<double> en_;                     // energy under the template
  int64_t mf0_ = 0;                           // index of mf_[0]
  std::deque<double> raw_;                    // raw samples (clipping check, echo window)
  int64_t raw0_ = 0;
  std::map<int64_t, double> floors_;          // noise window -> floor
  int64_t scan_ = 0;                          // next matched-filter index to examine
  int64_t hold_until_ = 0;
  std::optional<double> last_pos_;
  int64_t count_ = 0;
  bool after_gap_ = false;
  std::deque<Detection> waiting_;             // decided, waiting for the echo window
  std::vector<Detection> decided_;            // decided during the current call
  std::vector<double> tmp_in_, tmp_y_;
  std::vector<std::complex<double>> tmp_mf_;
  std::vector<double> tmp_en_;
};

}  // namespace p7_chirp_detector

#endif  // P7_CHIRP_DETECTOR__PING_DETECTOR_HPP_
