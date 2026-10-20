// Detector settings and ping template, read from the files the Python tool
// (p7_ping_detector) uses, so both implementations share one source of truth:
//   ping_detector.yaml      thresholds etc. (section "detection")
//   ping_template_v1.yaml   template + filter coefficients ("ping_detect export-template")

#ifndef P7_CHIRP_DETECTOR__DETECTOR_CONFIG_HPP_
#define P7_CHIRP_DETECTOR__DETECTOR_CONFIG_HPP_

#include <array>
#include <string>
#include <vector>

namespace p7_chirp_detector
{

struct DetectionParams
{
  int sample_rate = 384000;
  double threshold_db = 20.0;        // envelope must exceed the noise floor by this much
  double search_ms = 6.0;            // peak search after the first threshold crossing
  double holdoff_s = 0.7;            // ignore everything this long after a ping
  double min_match = 0.2;            // below: not a ping, skipped
  double good_match = 0.5;           // below: flag LOW_MATCH
  double noise_window_s = 0.5;       // noise floor = median envelope per window
  double expected_period_s = 1.0;
  double period_tolerance_ms = 5.0;
  double min_snr_db = 25.0;
  double sidelobe_start_ms = 0.2;    // peak-to-sidelobe ratio window after the peak
  double sidelobe_end_ms = 5.0;
  double min_pslr_db = 3.0;
  double clip_level = 0.999;         // fraction of full scale
  int clip_min_samples = 2;
  double clip_pre_ms = 0.5;
};

struct FilterSettings
{
  std::vector<double> bandpass_hz;
  int bandpass_order = 0;
  std::vector<double> notch_hz;
  double notch_q = 0.0;

  bool operator==(const FilterSettings & o) const;
  std::string str() const;
};

struct DetectorConfig
{
  DetectionParams detection;
  FilterSettings filter;
  int channel = 0;
  std::string template_path;           // resolved path of the template .yaml
  std::vector<std::string> exclude;    // file patterns skipped in folders
};

struct PingTemplate
{
  int sample_rate = 0;
  int onset_index = 0;                 // sample of the template where the ping starts
  double filter_delay_samples = 0.0;   // delay added by the causal prefilter
  double center_hz = 0.0;
  FilterSettings filter;
  std::vector<std::array<double, 6>> sos;   // b0 b1 b2 a0 a1 a2 per section
  std::vector<std::array<double, 2>> zi;    // filter state for a constant input of 1.0
  std::vector<double> samples;              // real part of the analytic template
  std::vector<double> analytic_imag;        // imaginary part
};

// Throw std::runtime_error with a readable message on any problem.
DetectorConfig load_detector_config(const std::string & path);
PingTemplate load_template(const std::string & path);

// The template only matches recordings filtered exactly like itself.
void check_compatible(const DetectorConfig & config, const PingTemplate & tpl);

}  // namespace p7_chirp_detector

#endif  // P7_CHIRP_DETECTOR__DETECTOR_CONFIG_HPP_
