// CSV rows in exactly the format of the Python tool's detections.csv, so
// scripts/compare_detections.py can check C++ against Python row by row.

#ifndef P7_CHIRP_DETECTOR__DETECTION_CSV_HPP_
#define P7_CHIRP_DETECTOR__DETECTION_CSV_HPP_

#include <string>

#include "p7_chirp_detector/ping_detector.hpp"

namespace p7_chirp_detector
{

// "ping_index,sample_index,...,quality" (everything after the first column)
std::string csv_detection_columns();
std::string csv_detection_fields(const Detection & d, double sample_rate);
// Quote a field if it contains a comma or a quote.
std::string csv_quote(const std::string & s);

}  // namespace p7_chirp_detector

#endif  // P7_CHIRP_DETECTOR__DETECTION_CSV_HPP_
