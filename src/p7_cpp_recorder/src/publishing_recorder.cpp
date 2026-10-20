// Streams the AudioMoth over ALSA and publishes each block on /recording.
//
// C++ port of the Python PublishingRecorder (sounddevice -> ALSA directly).
//
// Parameters:
//   device       ALSA capture device (default "hw:0,0")
//   sample_rate  sample rate in Hz (default 384000)
//   block_size   samples per published message (default 4096)

#include <alsa/asoundlib.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/int16_multi_array.hpp"

using std_msgs::msg::Int16MultiArray;

class PublishingRecorder : public rclcpp::Node
{
public:
  PublishingRecorder()
  : Node("recorder")
  {
    device_ = declare_parameter<std::string>("device", "hw:0,0");
    sample_rate_ = static_cast<unsigned int>(declare_parameter<int>("sample_rate", 384000));
    block_size_ = static_cast<snd_pcm_uframes_t>(declare_parameter<int>("block_size", 4096));

    record_pub_ = create_publisher<Int16MultiArray>("recording", 10);

    open_device();  // throws on failure

    // ALSA reads block, so capture runs on its own thread
    // (the Python version got this from sounddevice's audio thread)
    running_ = true;
    capture_thread_ = std::thread(&PublishingRecorder::capture_loop, this);

    RCLCPP_INFO(get_logger(), "Streaming AudioMoth...");
  }

  ~PublishingRecorder() override
  {
    // A read returns within one block (~11 ms), so the loop sees the flag quickly.
    // ALSA handles are not thread-safe, so close only after the thread has exited.
    running_ = false;
    if (capture_thread_.joinable()) {
      capture_thread_.join();
    }
    if (pcm_ != nullptr) {
      snd_pcm_drop(pcm_);
      snd_pcm_close(pcm_);
    }
  }

private:
  static constexpr unsigned int CHANNELS = 1;

  static void check(int err, const std::string & what)
  {
    if (err < 0) {
      throw std::runtime_error(what + ": " + snd_strerror(err));
    }
  }

  void open_device()
  {
    check(snd_pcm_open(&pcm_, device_.c_str(), SND_PCM_STREAM_CAPTURE, 0),
      "Cannot open " + device_);

    snd_pcm_hw_params_t * hw = nullptr;
    snd_pcm_hw_params_alloca(&hw);
    check(snd_pcm_hw_params_any(pcm_, hw), "hw_params_any");
    check(snd_pcm_hw_params_set_access(pcm_, hw, SND_PCM_ACCESS_RW_INTERLEAVED), "set_access");
    check(snd_pcm_hw_params_set_format(pcm_, hw, SND_PCM_FORMAT_S16_LE), "set_format int16");
    check(snd_pcm_hw_params_set_channels(pcm_, hw, CHANNELS), "set_channels");

    // Exact rate: on a hw: device a silently different rate would break the spectrograms
    check(snd_pcm_hw_params_set_rate(pcm_, hw, sample_rate_, 0),
      "set_rate " + std::to_string(sample_rate_));

    // One period per published block, and a few periods of slack before an overflow
    snd_pcm_uframes_t period = block_size_;
    check(snd_pcm_hw_params_set_period_size_near(pcm_, hw, &period, nullptr), "set_period_size");
    snd_pcm_uframes_t buffer = period * 8;
    check(snd_pcm_hw_params_set_buffer_size_near(pcm_, hw, &buffer), "set_buffer_size");

    check(snd_pcm_hw_params(pcm_, hw), "hw_params");
    check(snd_pcm_prepare(pcm_), "prepare");

    RCLCPP_INFO(get_logger(), "Opened %s: %u Hz, period %lu, buffer %lu frames",
      device_.c_str(), sample_rate_,
      static_cast<unsigned long>(period), static_cast<unsigned long>(buffer));
  }

  void capture_loop()
  {
    std::vector<int16_t> block(block_size_ * CHANNELS);

    while (running_ && rclcpp::ok()) {
      snd_pcm_sframes_t frames = snd_pcm_readi(pcm_, block.data(), block_size_);

      if (frames < 0) {
        // Equivalent of the `status` warning in the sounddevice callback
        if (frames == -EPIPE) {
          RCLCPP_WARN(get_logger(), "input overflow");
        } else {
          RCLCPP_WARN(get_logger(), "read error: %s", snd_strerror(static_cast<int>(frames)));
        }
        int err = snd_pcm_recover(pcm_, static_cast<int>(frames), 1);
        if (err < 0) {
          RCLCPP_ERROR(get_logger(), "Cannot recover: %s", snd_strerror(err));
          break;
        }
        continue;
      }
      if (frames == 0) {
        continue;
      }

      // With one channel, frames == samples
      auto begin = block.begin();
      auto end = block.begin() + frames * CHANNELS;

      if (get_logger().get_effective_level() <= rclcpp::Logger::Level::Debug) {
        auto [mn, mx] = std::minmax_element(begin, end);
        RCLCPP_DEBUG(get_logger(), "samples=%ld, min=%d, max=%d",
          static_cast<long>(frames), *mn, *mx);
      }

      auto msg = std::make_unique<Int16MultiArray>();
      msg->data.assign(begin, end);

      try {
        record_pub_->publish(std::move(msg));
      } catch (const std::exception & e) {
        // Happens if ROS shuts down between the ok() check and publish
        if (rclcpp::ok()) {
          RCLCPP_ERROR(get_logger(), "publish failed: %s", e.what());
        }
        break;
      }
    }
  }

  std::string device_;
  unsigned int sample_rate_;
  snd_pcm_uframes_t block_size_;

  snd_pcm_t * pcm_ = nullptr;
  rclcpp::Publisher<Int16MultiArray>::SharedPtr record_pub_;

  std::atomic<bool> running_{false};
  std::thread capture_thread_;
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