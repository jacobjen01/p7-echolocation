#include "p7_chirp_detector/detection_csv.hpp"

#include <cmath>
#include <cstdio>
#include <string>

namespace p7_chirp_detector
{

namespace
{

std::string fmt(const char * f, double v)
{
  char b[64];
  std::snprintf(b, sizeof(b), f, v);
  return b;
}

}  // namespace

std::string csv_detection_columns()
{
  return "ping_index,sample_index,sample_pos,time_s,snr_db,match,pslr_db,clipped,"
         "clipped_samples,interval_samples,interval_ms,missed_before,quality";
}

std::string csv_detection_fields(const Detection & d, double sample_rate)
{
  std::string s;
  s += std::to_string(d.ping_index) + ",";
  s += std::to_string(d.sample_index) + ",";
  s += fmt("%.3f", d.sample_pos) + ",";
  s += fmt("%.7f", d.time_s) + ",";
  s += fmt("%.2f", d.snr_db) + ",";
  s += fmt("%.3f", d.match) + ",";
  s += (std::isnan(d.pslr_db) ? std::string() : fmt("%.2f", d.pslr_db)) + ",";
  s += std::string(d.clipped ? "yes" : "no") + ",";
  s += std::to_string(d.clipped_samples) + ",";
  if (d.interval_samples) {
    s += fmt("%.3f", *d.interval_samples) + ",";
    s += fmt("%.4f", *d.interval_samples / sample_rate * 1e3) + ",";
  } else {
    s += ",,";
  }
  s += std::to_string(d.missed_before) + ",";
  s += flags_to_string(d.flags);
  return s;
}

std::string csv_quote(const std::string & s)
{
  if (s.find_first_of(",\"\n") == std::string::npos) {
    return s;
  }
  std::string q = "\"";
  for (char ch : s) {
    q += ch;
    if (ch == '"') {
      q += '"';
    }
  }
  return q + "\"";
}

}  // namespace p7_chirp_detector
