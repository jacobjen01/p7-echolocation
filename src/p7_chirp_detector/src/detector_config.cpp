#include "p7_chirp_detector/detector_config.hpp"

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace p7_chirp_detector
{

namespace
{

YAML::Node load_file(const std::string & path)
{
  try {
    return YAML::LoadFile(path);
  } catch (const YAML::Exception & e) {
    throw std::runtime_error("cannot read " + path + ": " + e.what());
  }
}

template<typename T>
void read_if(const YAML::Node & node, const char * key, T & value)
{
  if (node[key]) {
    value = node[key].as<T>();
  }
}

FilterSettings read_filter(const YAML::Node & node)
{
  FilterSettings f;
  read_if(node, "bandpass_hz", f.bandpass_hz);
  read_if(node, "bandpass_order", f.bandpass_order);
  read_if(node, "notch_hz", f.notch_hz);
  read_if(node, "notch_q", f.notch_q);
  return f;
}

}  // namespace

bool FilterSettings::operator==(const FilterSettings & o) const
{
  return bandpass_hz == o.bandpass_hz && bandpass_order == o.bandpass_order &&
         notch_hz == o.notch_hz && notch_q == o.notch_q;
}

std::string FilterSettings::str() const
{
  std::ostringstream s;
  s << "bandpass [";
  for (size_t i = 0; i < bandpass_hz.size(); ++i) {
    s << (i ? ", " : "") << bandpass_hz[i];
  }
  s << "] order " << bandpass_order << ", notches [";
  for (size_t i = 0; i < notch_hz.size(); ++i) {
    s << (i ? ", " : "") << notch_hz[i];
  }
  s << "] Q " << notch_q;
  return s.str();
}

DetectorConfig load_detector_config(const std::string & path)
{
  const YAML::Node root = load_file(path);
  DetectorConfig c;
  DetectionParams & d = c.detection;
  read_if(root, "sample_rate", d.sample_rate);
  read_if(root, "channel", c.channel);
  read_if(root, "exclude", c.exclude);
  if (root["filter"]) {
    c.filter = read_filter(root["filter"]);
  }
  if (const YAML::Node n = root["detection"]) {
    read_if(n, "threshold_db", d.threshold_db);
    read_if(n, "search_ms", d.search_ms);
    read_if(n, "holdoff_s", d.holdoff_s);
    read_if(n, "min_match", d.min_match);
    read_if(n, "good_match", d.good_match);
    read_if(n, "noise_window_s", d.noise_window_s);
    read_if(n, "expected_period_s", d.expected_period_s);
    read_if(n, "period_tolerance_ms", d.period_tolerance_ms);
    read_if(n, "min_snr_db", d.min_snr_db);
    read_if(n, "min_pslr_db", d.min_pslr_db);
    read_if(n, "clip_level", d.clip_level);
    read_if(n, "clip_min_samples", d.clip_min_samples);
    read_if(n, "clip_pre_ms", d.clip_pre_ms);
    if (n["sidelobe_window_ms"]) {
      const auto w = n["sidelobe_window_ms"].as<std::vector<double>>();
      if (w.size() != 2) {
        throw std::runtime_error(path + ": detection.sidelobe_window_ms needs 2 numbers");
      }
      d.sidelobe_start_ms = w[0];
      d.sidelobe_end_ms = w[1];
    }
  }
  // The config names the .npz used by Python; C++ reads the .yaml next to it.
  std::filesystem::path tpl = root["template"] ? root["template"].as<std::string>() :
    "../templates/ping_template_v1.npz";
  if (tpl.is_relative()) {
    tpl = std::filesystem::path(path).parent_path() / tpl;
  }
  if (tpl.extension() == ".npz") {
    tpl.replace_extension(".yaml");
  }
  c.template_path = tpl.lexically_normal().string();

  if (d.threshold_db <= 0 || d.search_ms <= 0 || d.noise_window_s <= 0 ||
    d.expected_period_s <= 0 || d.sidelobe_end_ms <= d.sidelobe_start_ms ||
    d.holdoff_s * 1000.0 <= d.search_ms + d.sidelobe_end_ms || d.min_match > d.good_match)
  {
    throw std::runtime_error(path + ": invalid detection settings");
  }
  return c;
}

PingTemplate load_template(const std::string & path)
{
  const YAML::Node root = load_file(path);
  if (!root["format"] || root["format"].as<std::string>() != "p7_ping_template/1") {
    throw std::runtime_error(
            path + " is not a C++ template file; create it with "
            "\"python3 -m p7_ping_detector export-template\"");
  }
  PingTemplate t;
  t.sample_rate = root["sample_rate"].as<int>();
  t.onset_index = root["onset_index"].as<int>();
  t.filter_delay_samples = root["filter_delay_samples"].as<double>();
  t.center_hz = root["center_hz"].as<double>();
  t.filter = read_filter(root["filter"]);
  t.samples = root["samples"].as<std::vector<double>>();
  t.analytic_imag = root["analytic_imag"].as<std::vector<double>>();
  for (const auto & row : root["sos"]) {
    const auto v = row.as<std::vector<double>>();
    if (v.size() != 6 || v[3] != 1.0) {
      throw std::runtime_error(path + ": sos rows must be b0 b1 b2 1 a1 a2");
    }
    t.sos.push_back({v[0], v[1], v[2], v[3], v[4], v[5]});
  }
  for (const auto & row : root["zi"]) {
    const auto v = row.as<std::vector<double>>();
    if (v.size() != 2) {
      throw std::runtime_error(path + ": zi rows must have 2 values");
    }
    t.zi.push_back({v[0], v[1]});
  }
  if (t.samples.empty() || t.samples.size() != t.analytic_imag.size() ||
    t.sos.empty() || t.sos.size() != t.zi.size() ||
    t.onset_index < 0 || t.onset_index >= static_cast<int>(t.samples.size()))
  {
    throw std::runtime_error(path + ": inconsistent template data");
  }
  return t;
}

void check_compatible(const DetectorConfig & config, const PingTemplate & tpl)
{
  if (tpl.sample_rate != config.detection.sample_rate) {
    throw std::runtime_error(
            "template is for " + std::to_string(tpl.sample_rate) + " Hz, config says " +
            std::to_string(config.detection.sample_rate) + " Hz");
  }
  if (!config.filter.bandpass_hz.empty() && !(config.filter == tpl.filter)) {
    throw std::runtime_error(
            "template was built with different filter settings (" + tpl.filter.str() +
            ") than the config (" + config.filter.str() + "); rebuild the template");
  }
}

}  // namespace p7_chirp_detector
