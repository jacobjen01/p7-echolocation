// Streams every AudioMoth in the config over ALSA and publishes one
// MicRecordings message per block on /recordings, with one MicRecording per mic.
// The only recorder in the repo. Start with: ros2 launch p7_interfaces launch_mics.launch.py
//
// A lost USB packet (384 samples, 1 ms) is not reported by ALSA, so first_sample
// does not show it. echo_core.frontend.sync_session finds and corrects those jumps.
//
// Capture and publishing run on separate threads. publish() can block (a slow
// RELIABLE subscriber makes Fast DDS wait up to 100 ms); if that happened in the
// capture loop the mics overflowed and never caught up (seen on the Jetson,
// 2026-11-17). Now a slow subscriber only costs dropped rounds, never audio.
//
// Parameters (see config/mics.yaml):
//   mic_ids            list of mic ids; order = order in the published list
//   mics.<id>.serial   USB serial of the AudioMoth for that id
//   sample_rate        sample rate in Hz (default 384000)
//   block_size         samples per mic per published message (default 4096)

#include <alsa/asoundlib.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "rclcpp/rclcpp.hpp"

#include "p7_interfaces/msg/mic_recording.hpp"
#include "p7_interfaces/msg/mic_recordings.hpp"

using p7_interfaces::msg::MicRecording;
using p7_interfaces::msg::MicRecordings;
namespace fs = std::filesystem;

static const char * AUDIOMOTH_VENDOR_ID = "16d0";
static const char * AUDIOMOTH_PRODUCT_ID = "06f3";

// Read a single-line sysfs file, or return "" if it doesn't exist
static std::string read_sysfs(const fs::path & path)
{
  std::ifstream f(path);
  std::string line;
  std::getline(f, line);
  return line;
}

// Return {usb_serial: alsa_card_number} for every connected AudioMoth.
// Same lookup as find_audiomoth_cards() in p7_audio_helpers/mic_stream.py:
// /sys/class/sound/cardN/device points to the USB interface, and its parent
// is the USB device with the idVendor, idProduct and serial files.
static std::map<std::string, int> find_audiomoth_cards()
{
  std::map<std::string, int> cards;
  std::error_code ec;
  for (const auto & entry : fs::directory_iterator("/sys/class/sound", ec)) {
    const std::string name = entry.path().filename().string();
    if (name.rfind("card", 0) != 0 || name.size() == 4 ||
      !std::all_of(name.begin() + 4, name.end(), [](unsigned char c) {return std::isdigit(c);}))
    {
      continue;
    }
    const int card_number = std::stoi(name.substr(4));

    fs::path interface_path = fs::canonical(entry.path() / "device", ec);
    if (ec) {
      continue;
    }
    const fs::path usb_device_path = interface_path.parent_path();

    if (read_sysfs(usb_device_path / "idVendor") != AUDIOMOTH_VENDOR_ID ||
      read_sysfs(usb_device_path / "idProduct") != AUDIOMOTH_PRODUCT_ID)
    {
      continue;
    }

    const std::string serial = read_sysfs(usb_device_path / "serial");
    if (!serial.empty()) {
      cards[serial] = card_number;
    }
  }
  return cards;
}


struct MicStream
{
  std::string mic_id;
  std::string serial;
  std::string device;          // "hw:N,0"
  snd_pcm_t * pcm = nullptr;
  uint64_t sample_counter = 0;
};


class PublishingRecorder : public rclcpp::Node
{
public:
  PublishingRecorder()
  : Node("recorder")
  {
    declare_parameter("mic_ids", rclcpp::ParameterType::PARAMETER_STRING_ARRAY);
    std::vector<std::string> mic_ids;
    try {
      mic_ids = get_parameter("mic_ids").as_string_array();
    } catch (const rclcpp::exceptions::ParameterUninitializedException &) {
      throw std::runtime_error(
              "Parameter 'mic_ids' not set. Start with 'ros2 launch p7_interfaces "
              "launch_mics.launch.py', which loads config/mics.yaml");
    }
    if (mic_ids.empty()) {
      throw std::runtime_error("Parameter 'mic_ids' is empty");
    }

    for (const auto & id : mic_ids) {
      const std::string key = "mics." + id + ".serial";
      declare_parameter(key, rclcpp::ParameterType::PARAMETER_STRING);

      MicStream mic;
      mic.mic_id = id;
      try {
        mic.serial = get_parameter(key).as_string();
      } catch (const rclcpp::exceptions::ParameterUninitializedException &) {
        throw std::runtime_error("Parameter '" + key + "' not set");
      }
      mics_.push_back(mic);
    }

    sample_rate_ = static_cast<unsigned int>(declare_parameter<int>("sample_rate", 384000));
    block_size_ = static_cast<snd_pcm_uframes_t>(declare_parameter<int>("block_size", 4096));

    record_pub_ = create_publisher<MicRecordings>("recordings", 10);

    // Open every mic before capturing from any. The destructor doesn't run
    // if the constructor throws, so close what was opened before rethrowing.
    try {
      const auto cards = find_audiomoth_cards();
      for (auto & mic : mics_) {
        mic.device = serial_lookup(mic, cards);
        open_device(mic);
      }

      // Start all streams back to back; otherwise each would start on its
      // first read, one block after the previous mic
      for (auto & mic : mics_) {
        check(snd_pcm_start(mic.pcm), mic.mic_id + ": start");
      }
    } catch (...) {
      close_devices();
      throw;
    }

    // ALSA reads block, so capture runs on its own thread
    // (the Python version got this from sounddevice's audio thread)
    running_ = true;
    capture_thread_ = std::thread(&PublishingRecorder::capture_loop, this);
    publish_thread_ = std::thread(&PublishingRecorder::publish_loop, this);

    RCLCPP_INFO(get_logger(), "Streaming %zu AudioMoth(s)...", mics_.size());
  }

  ~PublishingRecorder() override
  {
    // A round of reads returns within about one block (~11 ms), so the loop
    // sees the flag quickly. ALSA handles are not thread-safe, so close only
    // after the thread has exited.
    running_ = false;
    queue_cv_.notify_all();
    if (capture_thread_.joinable()) {
      capture_thread_.join();
    }
    if (publish_thread_.joinable()) {
      publish_thread_.join();
    }
    close_devices();
  }

private:
  static constexpr unsigned int CHANNELS = 1;

  static void check(int err, const std::string & what)
  {
    if (err < 0) {
      throw std::runtime_error(what + ": " + snd_strerror(err));
    }
  }

  // serial -> ALSA card number (via sysfs) -> "hw:N,0"
  std::string serial_lookup(const MicStream & mic, const std::map<std::string, int> & cards)
  {
    RCLCPP_INFO(get_logger(), "%s: searching for AudioMoth with serial %s",
      mic.mic_id.c_str(), mic.serial.c_str());

    const auto it = cards.find(mic.serial);
    if (it == cards.end()) {
      std::string connected;
      for (const auto & [s, card] : cards) {
        connected += (connected.empty() ? "" : ", ") + s;
      }
      throw std::runtime_error(
        mic.mic_id + ": AudioMoth with serial " + mic.serial +
        " was not found. Connected AudioMoths: " + (connected.empty() ? "none" : connected));
    }

    const std::string device = "hw:" + std::to_string(it->second) + ",0";
    RCLCPP_INFO(get_logger(), "%s: serial %s is ALSA card %d -> %s",
      mic.mic_id.c_str(), mic.serial.c_str(), it->second, device.c_str());
    return device;
  }

  void open_device(MicStream & mic)
  {
    check(snd_pcm_open(&mic.pcm, mic.device.c_str(), SND_PCM_STREAM_CAPTURE, 0),
      mic.mic_id + ": cannot open " + mic.device);

    snd_pcm_hw_params_t * hw = nullptr;
    snd_pcm_hw_params_alloca(&hw);
    check(snd_pcm_hw_params_any(mic.pcm, hw), "hw_params_any");
    check(snd_pcm_hw_params_set_access(mic.pcm, hw, SND_PCM_ACCESS_RW_INTERLEAVED), "set_access");
    check(snd_pcm_hw_params_set_format(mic.pcm, hw, SND_PCM_FORMAT_S16_LE), "set_format int16");
    check(snd_pcm_hw_params_set_channels(mic.pcm, hw, CHANNELS), "set_channels");

    // Exact rate: on a hw: device a silently different rate would break the spectrograms
    check(snd_pcm_hw_params_set_rate(mic.pcm, hw, sample_rate_, 0),
      "set_rate " + std::to_string(sample_rate_));

    // One period per published block, and a few periods of slack before an overflow
    snd_pcm_uframes_t period = block_size_;
    check(snd_pcm_hw_params_set_period_size_near(mic.pcm, hw, &period, nullptr),
      "set_period_size");
    snd_pcm_uframes_t buffer = period * 8;
    check(snd_pcm_hw_params_set_buffer_size_near(mic.pcm, hw, &buffer), "set_buffer_size");

    check(snd_pcm_hw_params(mic.pcm, hw), "hw_params");
    check(snd_pcm_prepare(mic.pcm), "prepare");

    RCLCPP_INFO(get_logger(), "%s: opened %s: %u Hz, period %lu, buffer %lu frames",
      mic.mic_id.c_str(), mic.device.c_str(), sample_rate_,
      static_cast<unsigned long>(period), static_cast<unsigned long>(buffer));
  }

  void close_devices()
  {
    for (auto & mic : mics_) {
      if (mic.pcm != nullptr) {
        snd_pcm_drop(mic.pcm);
        snd_pcm_close(mic.pcm);
        mic.pcm = nullptr;
      }
    }
  }

  // Read one block from the mic into rec. Returns false if the block is bad.
  bool read_block(MicStream & mic, MicRecording & rec)
  {
    rec.mic_id = mic.mic_id;
    rec.serial = mic.serial;
    rec.first_sample = mic.sample_counter;
    rec.data.resize(block_size_ * CHANNELS);

    snd_pcm_sframes_t frames = snd_pcm_readi(mic.pcm, rec.data.data(), block_size_);

    if (frames < 0) {
      // Equivalent of the `status` warning in the sounddevice callback
      if (frames == -EPIPE) {
        RCLCPP_WARN(get_logger(), "%s: input overflow", mic.mic_id.c_str());
      } else {
        RCLCPP_WARN(get_logger(), "%s: read error: %s",
          mic.mic_id.c_str(), snd_strerror(static_cast<int>(frames)));
      }
      int err = snd_pcm_recover(mic.pcm, static_cast<int>(frames), 1);
      if (err < 0) {
        throw std::runtime_error(mic.mic_id + ": cannot recover: " + snd_strerror(err));
      }
      return false;
    }
    if (frames == 0) {
      return false;
    }

    // With one channel, frames == samples
    rec.data.resize(frames * CHANNELS);
    mic.sample_counter += static_cast<uint64_t>(frames);

    if (get_logger().get_effective_level() <= rclcpp::Logger::Level::Debug) {
      auto [mn, mx] = std::minmax_element(rec.data.begin(), rec.data.end());
      RCLCPP_DEBUG(get_logger(), "%s: samples=%ld, min=%d, max=%d",
        mic.mic_id.c_str(), static_cast<long>(frames), *mn, *mx);
    }
    return true;
  }

  void capture_loop()
  {
    // One round = one block from every mic, in mic_ids order. Each read
    // blocks until that mic has a full block; meanwhile ALSA buffers the others.
    while (running_ && rclcpp::ok()) {
      auto msg = std::make_unique<MicRecordings>();
      msg->header.stamp = now();
      msg->recordings.resize(mics_.size());

      bool complete = true;
      try {
        for (size_t i = 0; i < mics_.size(); ++i) {
          // Keep reading the rest even after a bad block, so all mics stay one round apart
          complete = read_block(mics_[i], msg->recordings[i]) && complete;
        }
      } catch (const std::exception & e) {
        RCLCPP_ERROR(get_logger(), "%s", e.what());
        break;
      }

      // Only publish rounds where every mic delivered, so the list always
      // holds all mics. first_sample shows any gap after a dropped round.
      if (!complete) {
        continue;
      }

      // Hand the round to the publish thread; never wait for ROS here
      {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (queue_.size() >= MAX_QUEUED_ROUNDS) {
          queue_.pop_front();  // publishing is ~1 s behind: drop the oldest round, keep capturing
          RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
            "publishing is behind (slow subscriber?), dropping rounds");
        }
        queue_.push_back(std::move(msg));
      }
      queue_cv_.notify_one();
    }
  }

  void publish_loop()
  {
    while (true) {
      std::unique_ptr<MicRecordings> msg;
      {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        queue_cv_.wait(lock, [this] {return !queue_.empty() || !running_;});
        if (queue_.empty()) {
          return;  // stopping, nothing left
        }
        msg = std::move(queue_.front());
        queue_.pop_front();
      }
      try {
        record_pub_->publish(std::move(msg));
      } catch (const std::exception & e) {
        // Happens if ROS shuts down between the ok() check and publish
        if (rclcpp::ok()) {
          RCLCPP_ERROR(get_logger(), "publish failed: %s", e.what());
        }
        return;
      }
    }
  }

  std::vector<MicStream> mics_;
  unsigned int sample_rate_;
  snd_pcm_uframes_t block_size_;

  rclcpp::Publisher<MicRecordings>::SharedPtr record_pub_;

  std::atomic<bool> running_{false};
  std::thread capture_thread_;
  std::thread publish_thread_;
  static constexpr size_t MAX_QUEUED_ROUNDS = 94;  // ~1 s of rounds at 384 kHz / 4096
  std::deque<std::unique_ptr<MicRecordings>> queue_;
  std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
};


int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  int ret = 0;
  try {
    auto node = std::make_shared<PublishingRecorder>();
    rclcpp::spin(node);
  } catch (const std::exception & e) {
    RCLCPP_FATAL(rclcpp::get_logger("recorder"), "%s", e.what());
    ret = 1;
  }
  rclcpp::shutdown();
  return ret;
}
