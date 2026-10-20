// detect_wav: run the C++ ping detector on WAV files (no ROS needed) and
// write the same detections.csv as the Python tool ("ping_detect run").
// Used to validate the C++ port against Python, and to measure speed:
// --mics K runs K independent detectors on the same audio, like K microphones.

#include <fnmatch.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "ament_index_cpp/get_package_share_directory.hpp"
#include "p7_chirp_detector/detection_csv.hpp"
#include "p7_chirp_detector/detector_config.hpp"
#include "p7_chirp_detector/ping_detector.hpp"
#include "p7_chirp_detector/wav_reader.hpp"

namespace fs = std::filesystem;
using p7_chirp_detector::Detection;
using p7_chirp_detector::PingDetector;

namespace
{

const char * kUsage =
  "Usage: detect_wav [options] WAV_OR_FOLDER...\n"
  "  --config FILE    ping_detector.yaml (default: the one installed with p7_ping_detector)\n"
  "  --template FILE  template .yaml (default: the one named in the config)\n"
  "  --block N        samples per block fed to the detector (default 7680 = 20 ms)\n"
  "  --fft N          FFT size of the matched filter (default 8192)\n"
  "  --mics K         run K detectors on the same audio, to measure speed (default 1)\n"
  "  --out FILE       CSV output (default detections_cpp.csv; '-' = stdout)\n";

std::vector<std::string> find_wavs(
  const std::vector<std::string> & inputs, const std::vector<std::string> & exclude)
{
  std::vector<std::string> files;
  for (const auto & in : inputs) {
    if (fs::is_directory(in)) {
      std::vector<std::string> found;
      for (const auto & e : fs::recursive_directory_iterator(in)) {
        std::string ext = e.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (!e.is_regular_file() || ext != ".wav") {
          continue;
        }
        const std::string name = e.path().filename().string();
        const bool skip = std::any_of(
          exclude.begin(), exclude.end(),
          [&name](const std::string & pat) {return fnmatch(pat.c_str(), name.c_str(), 0) == 0;});
        if (!skip) {
          found.push_back(e.path().string());
        }
      }
      std::sort(found.begin(), found.end());
      files.insert(files.end(), found.begin(), found.end());
    } else if (fs::exists(in)) {
      files.push_back(in);
    } else {
      throw std::runtime_error(in + " does not exist");
    }
  }
  return files;
}

double cpu_seconds()
{
  return static_cast<double>(std::clock()) / CLOCKS_PER_SEC;
}

}  // namespace

int main(int argc, char ** argv)
{
  std::string config_path, template_path, out_path = "detections_cpp.csv";
  std::size_t block = 7680, fft = 8192;
  int mics = 1;
  std::vector<std::string> inputs;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() -> std::string {
        if (i + 1 >= argc) {
          throw std::runtime_error(a + " needs a value");
        }
        return argv[++i];
      };
    try {
      if (a == "-h" || a == "--help") {
        std::cout << kUsage;
        return 0;
      } else if (a == "--config") {
        config_path = value();
      } else if (a == "--template") {
        template_path = value();
      } else if (a == "--block") {
        block = std::stoul(value());
      } else if (a == "--fft") {
        fft = std::stoul(value());
      } else if (a == "--mics") {
        mics = std::stoi(value());
      } else if (a == "--out") {
        out_path = value();
      } else {
        inputs.push_back(a);
      }
    } catch (const std::exception & e) {
      std::cerr << "error: " << e.what() << "\n" << kUsage;
      return 2;
    }
  }
  if (inputs.empty() || block == 0 || mics < 1) {
    std::cerr << kUsage;
    return 2;
  }

  try {
    if (config_path.empty()) {
      config_path = ament_index_cpp::get_package_share_directory("p7_ping_detector") +
        "/config/ping_detector.yaml";
    }
    const auto config = p7_chirp_detector::load_detector_config(config_path);
    const auto tpl = p7_chirp_detector::load_template(
      template_path.empty() ? config.template_path : template_path);
    p7_chirp_detector::check_compatible(config, tpl);
    const double fs = config.detection.sample_rate;
    const auto files = find_wavs(inputs, config.exclude);

    std::ofstream file_out;
    std::ostream * out = &std::cout;
    if (out_path != "-") {
      file_out.open(out_path);
      if (!file_out) {
        throw std::runtime_error("cannot write " + out_path);
      }
      out = &file_out;
    }
    *out << "file," << p7_chirp_detector::csv_detection_columns() << "\n";

    double total_audio = 0.0, total_wall = 0.0, total_cpu = 0.0;
    std::vector<double> buf(block);
    for (const auto & path : files) {
      p7_chirp_detector::WavReader wav(path);
      if (wav.sample_rate() != config.detection.sample_rate) {
        std::cerr << path << ": " << wav.sample_rate() << " Hz, skipped\n";
        continue;
      }
      std::vector<std::unique_ptr<PingDetector>> detectors;
      for (int m = 0; m < mics; ++m) {
        detectors.push_back(std::make_unique<PingDetector>(
            config.detection, tpl, 0, p7_chirp_detector::EchoWindow{}, fft));
      }
      std::vector<Detection> found;
      const auto t0 = std::chrono::steady_clock::now();
      const double c0 = cpu_seconds();
      std::size_t n;
      while ((n = wav.read(buf.data(), block, config.channel)) > 0) {
        for (int m = 0; m < mics; ++m) {
          auto d = detectors[static_cast<std::size_t>(m)]->process(buf.data(), n);
          if (m == 0) {
            found.insert(found.end(), d.begin(), d.end());
          }
        }
      }
      for (int m = 0; m < mics; ++m) {
        auto d = detectors[static_cast<std::size_t>(m)]->flush();
        if (m == 0) {
          found.insert(found.end(), d.begin(), d.end());
        }
      }
      const double wall = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
      const double cpu = cpu_seconds() - c0;
      const double audio = static_cast<double>(wav.frames()) / fs;
      int flagged = 0;
      for (const auto & d : found) {
        *out << p7_chirp_detector::csv_quote(path) << "," <<
          p7_chirp_detector::csv_detection_fields(d, fs) << "\n";
        flagged += d.flags != 0;
      }
      std::fprintf(
        stderr, "%-60s %3zu pings (%2d flagged)  %6.1f s audio x %d in %6.2f s\n",
        path.c_str(), found.size(), flagged, audio, mics, wall);
      total_audio += audio * mics;
      total_wall += wall;
      total_cpu += cpu;
    }
    if (total_wall > 0) {
      std::fprintf(
        stderr,
        "\n%.0f s of audio (%d mic(s)) processed in %.2f s: %.0fx faster than real time.\n"
        "Real time for %d mic(s) needs about %.1f %% of one CPU core.\n",
        total_audio, mics, total_wall, total_audio / total_wall, mics,
        100.0 * total_cpu / (total_audio / mics));
    }
  } catch (const std::exception & e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
