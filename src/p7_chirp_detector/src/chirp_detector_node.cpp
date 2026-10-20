// chirp_detector: real-time ping (chirp) detection for all microphones.
//
// Pulls audio from the get_audio service of multi_recorder (or of the replay
// node) every poll period, runs one PingDetector per microphone, and publishes
//   ping/detection  (PingDetection)  one per mic per ping
//   ping/echo       (PingEcho)       raw audio + envelope right after the ping
//   ping/event      (PingEvent)      all mics' detections of the same ping
//
// Threading: the ROS executor (one thread) only sends requests and puts the
// answers in a queue; it never waits or computes. One worker thread does all
// signal processing and publishing. Each mic has its own detector and clock
// fit, because each AudioMoth has its own clock.

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "ament_index_cpp/get_package_share_directory.hpp"
#include "p7_chirp_detector/clock_fit.hpp"
#include "p7_chirp_detector/detection_csv.hpp"
#include "p7_chirp_detector/detector_config.hpp"
#include "p7_chirp_detector/event_grouper.hpp"
#include "p7_chirp_detector/ping_detector.hpp"
#include "p7_interfaces/msg/ping_detection.hpp"
#include "p7_interfaces/msg/ping_echo.hpp"
#include "p7_interfaces/msg/ping_event.hpp"
#include "p7_interfaces/srv/get_audio.hpp"
#include "rclcpp/rclcpp.hpp"

namespace p7_chirp_detector
{

using GetAudio = p7_interfaces::srv::GetAudio;
using PingDetectionMsg = p7_interfaces::msg::PingDetection;
using PingEchoMsg = p7_interfaces::msg::PingEcho;
using PingEventMsg = p7_interfaces::msg::PingEvent;
using SteadyClock = std::chrono::steady_clock;

namespace
{

int64_t steady_ns()
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
    SteadyClock::now().time_since_epoch()).count();
}

double process_cpu_seconds()
{
  rusage u{};
  getrusage(RUSAGE_SELF, &u);
  return static_cast<double>(u.ru_utime.tv_sec + u.ru_stime.tv_sec) +
         1e-6 * static_cast<double>(u.ru_utime.tv_usec + u.ru_stime.tv_usec);
}

}  // namespace

class ChirpDetectorNode : public rclcpp::Node
{
public:
  explicit ChirpDetectorNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions())
  : Node("chirp_detector", options),
    grouper_(0, 0)
  {
    service_name_ = declare_parameter<std::string>("service_name", "get_audio");
    const auto mic_ids = declare_parameter<std::vector<std::string>>(
      "mic_ids", std::vector<std::string>{});
    const double poll_ms = declare_parameter<double>("poll_period_ms", 20.0);
    request_timeout_ns_ = static_cast<int64_t>(
      declare_parameter<double>("request_timeout_ms", 500.0) * 1e6);
    max_samples_ = declare_parameter<int64_t>("max_samples", 38400);
    std::string config_path = declare_parameter<std::string>("detector_config", "");
    std::string template_path = declare_parameter<std::string>("template", "");
    fft_size_ = static_cast<std::size_t>(declare_parameter<int64_t>("fft_size", 8192));
    const auto window = declare_parameter<std::vector<double>>(
      "echo_window_ms", std::vector<double>{0.0, 30.0});
    echo_.raw = declare_parameter<bool>("publish_echo_raw", true);
    echo_.envelope = declare_parameter<bool>("publish_echo_envelope", true);
    const double tolerance_ms = declare_parameter<double>("group_tolerance_ms", 20.0);
    const double timeout_ms = declare_parameter<double>("event_timeout_ms", 200.0);
    clock_window_s_ = declare_parameter<double>("clock_fit_window_s", 10.0);
    stats_period_ns_ = static_cast<int64_t>(
      declare_parameter<double>("stats_period_s", 10.0) * 1e9);
    const std::string csv_path = declare_parameter<std::string>("csv_path", "");

    if (window.size() != 2) {
      throw std::runtime_error("echo_window_ms must be [start, end]");
    }
    echo_.start_ms = window[0];
    echo_.end_ms = window[1];

    // Same settings and template as the Python tool (one source of truth)
    if (config_path.empty()) {
      config_path = ament_index_cpp::get_package_share_directory("p7_ping_detector") +
        "/config/ping_detector.yaml";
    }
    config_ = load_detector_config(config_path);
    tpl_ = load_template(template_path.empty() ? config_.template_path : template_path);
    check_compatible(config_, tpl_);
    fs_ = config_.detection.sample_rate;
    // fail now, not on the first audio, if the settings do not fit together
    PingDetector check(config_.detection, tpl_, 0, echo_, fft_size_);

    grouper_ = EventGrouper<PingDetectionMsg>(
      static_cast<int64_t>(tolerance_ms * 1e6), static_cast<int64_t>(timeout_ms * 1e6));
    for (const auto & id : mic_ids) {
      cursors_.push_back(Cursor{id, 0, 0});
    }
    mic_list_ = mic_ids;

    if (!csv_path.empty()) {
      csv_.open(csv_path);
      if (!csv_) {
        throw std::runtime_error("cannot write " + csv_path);
      }
      csv_ << "mic_id,ping_id,stamp_ns," << csv_detection_columns() << "\n";
    }

    const auto qos = rclcpp::QoS(100).reliable();
    detection_pub_ = create_publisher<PingDetectionMsg>("ping/detection", qos);
    echo_pub_ = create_publisher<PingEchoMsg>("ping/echo", qos);
    event_pub_ = create_publisher<PingEventMsg>("ping/event", qos);
    client_ = create_client<GetAudio>(service_name_);
    timer_ = create_wall_timer(
      std::chrono::duration<double, std::milli>(poll_ms), [this]() {poll();});

    RCLCPP_INFO(
      get_logger(), "template %s: %zu samples, centre %.1f kHz; config %s",
      (template_path.empty() ? config_.template_path : template_path).c_str(),
      tpl_.samples.size(), tpl_.center_hz / 1e3, config_path.c_str());
    RCLCPP_INFO(
      get_logger(), "polling %s every %.0f ms; echo window %.1f-%.1f ms (raw %s, envelope %s)",
      client_->get_service_name(), poll_ms, echo_.start_ms, echo_.end_ms,
      echo_.raw ? "on" : "off", echo_.envelope ? "on" : "off");

    stats_wall_ns_ = steady_ns();
    stats_cpu_s_ = process_cpu_seconds();
    worker_ = std::thread([this]() {worker_loop();});
  }

  ~ChirpDetectorNode() override
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) {
      worker_.join();
    }
  }

private:
  // ---------------------------------------------------------- executor side

  struct Cursor
  {
    std::string mic_id;
    uint64_t next;      // from_sample_index for the next request (0 = none yet)
    uint64_t newest;
  };

  struct WorkItem
  {
    std::string mic_id;
    uint64_t first = 0;
    int64_t stamp_ns = 0;
    bool gap = false;
    uint64_t newest = 0;
    std::vector<int16_t> data;
  };

  void poll()
  {
    if (pending_) {
      if (steady_ns() - pending_since_ns_ < request_timeout_ns_) {
        return;     // only one request at a time
      }
      // Asking again is safe: the same cursors return the same audio.
      client_->remove_pending_request(pending_id_);
      pending_ = false;
      RCLCPP_WARN(
        get_logger(), "no answer from %s within %.0f ms, asking again",
        client_->get_service_name(), request_timeout_ns_ / 1e6);
    }
    if (!client_->service_is_ready()) {
      RCLCPP_INFO_THROTTLE(
        get_logger(), *get_clock(), 5000, "waiting for service %s ...",
        client_->get_service_name());
      return;
    }
    auto request = std::make_shared<GetAudio::Request>();
    for (const auto & c : cursors_) {
      request->mic_ids.push_back(c.mic_id);
      request->from_sample_index.push_back(c.next);
    }
    request->max_samples = static_cast<uint32_t>(std::max<int64_t>(0, max_samples_));
    auto result = client_->async_send_request(
      request, [this](rclcpp::Client<GetAudio>::SharedFuture f) {on_response(f);});
    pending_ = true;
    pending_id_ = result.request_id;
    pending_since_ns_ = steady_ns();
  }

  void on_response(rclcpp::Client<GetAudio>::SharedFuture future)
  {
    pending_ = false;
    const auto response = future.get();
    if (!response->success) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000, "get_audio failed: %s", response->message.c_str());
      return;
    }
    if (cursors_.empty()) {            // mic_ids not configured: take all the recorder has
      std::vector<std::string> ids;
      for (const auto & ch : response->chunks) {
        cursors_.push_back(Cursor{ch.mic_id, 0, 0});
        ids.push_back(ch.mic_id);
      }
      std::lock_guard<std::mutex> lock(mutex_);
      mic_list_ = ids;
      RCLCPP_INFO(get_logger(), "recorder has %zu mic(s)", ids.size());
    }
    if (response->chunks.size() != cursors_.size()) {
      RCLCPP_ERROR(get_logger(), "expected %zu chunks, got %zu", cursors_.size(),
        response->chunks.size());
      return;
    }
    bool behind = false;
    std::vector<WorkItem> items;
    for (std::size_t i = 0; i < response->chunks.size(); ++i) {
      auto & ch = response->chunks[i];
      Cursor & cur = cursors_[i];
      cur.next = ch.first_sample_index + ch.data.size();
      cur.newest = ch.newest_sample_index;
      if (max_samples_ > 0 && cur.newest > cur.next + static_cast<uint64_t>(max_samples_) / 2) {
        behind = true;
      }
      if (ch.data.empty() && !ch.gap) {
        continue;
      }
      WorkItem item;
      item.mic_id = ch.mic_id;
      item.first = ch.first_sample_index;
      item.stamp_ns = rclcpp::Time(ch.stamp).nanoseconds();
      item.gap = ch.gap;
      item.newest = ch.newest_sample_index;
      item.data = std::move(ch.data);
      items.push_back(std::move(item));
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (auto & item : items) {
        queue_.push_back(std::move(item));
      }
    }
    cv_.notify_one();
    if (behind) {
      poll();       // more audio is waiting: ask again right away
    }
  }

  // ------------------------------------------------------------ worker side

  struct Pipeline
  {
    std::unique_ptr<PingDetector> detector;
    std::unique_ptr<ClockFit> clock;
    uint64_t next = 0;
    uint64_t lag = 0;
    uint64_t gaps = 0;
    uint64_t pings = 0;
    double audio_s = 0.0;
    double busy_s = 0.0;
  };

  void worker_loop()
  {
    std::vector<WorkItem> batch;
    std::vector<std::string> known_mics;
    while (true) {
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait_for(
          lock, std::chrono::milliseconds(50), [this]() {return stop_ || !queue_.empty();});
        if (stop_) {
          break;
        }
        while (!queue_.empty()) {
          batch.push_back(std::move(queue_.front()));
          queue_.pop_front();
        }
        if (mic_list_ != known_mics) {
          known_mics = mic_list_;
          grouper_.set_expected(known_mics);
        }
      }
      for (auto & item : batch) {
        handle(item);
      }
      batch.clear();
      publish_events(false);
      log_stats();
    }
  }

  void handle(WorkItem & item)
  {
    Pipeline & pipe = pipes_[item.mic_id];
    const bool jumped = pipe.detector && item.first != pipe.next;
    if (!pipe.detector || item.gap || jumped) {
      if (pipe.detector) {
        ++pipe.gaps;
        RCLCPP_WARN(
          get_logger(), "%s: %s before sample %" PRIu64 ", restarting its detector",
          item.mic_id.c_str(), item.gap ? "audio missing" : "unexpected jump", item.first);
      }
      const bool after_gap = static_cast<bool>(pipe.detector);
      pipe.detector = std::make_unique<PingDetector>(
        config_.detection, tpl_, static_cast<int64_t>(item.first), echo_, fft_size_);
      if (after_gap) {
        pipe.detector->mark_after_gap();
      }
      pipe.clock = std::make_unique<ClockFit>(fs_, clock_window_s_);
    }
    pipe.next = item.first + item.data.size();
    pipe.lag = item.newest > pipe.next ? item.newest - pipe.next : 0;
    if (item.data.empty()) {
      return;
    }
    pipe.clock->add(static_cast<int64_t>(item.first), item.stamp_ns);
    x_.resize(item.data.size());
    for (std::size_t i = 0; i < item.data.size(); ++i) {
      x_[i] = item.data[i] / 32768.0;
    }
    const auto t0 = SteadyClock::now();
    auto detections = pipe.detector->process(x_.data(), x_.size());
    pipe.busy_s += std::chrono::duration<double>(SteadyClock::now() - t0).count();
    pipe.audio_s += static_cast<double>(x_.size()) / fs_;
    for (auto & d : detections) {
      publish_detection(item.mic_id, pipe, d);
    }
  }

  void publish_detection(const std::string & mic_id, Pipeline & pipe, Detection & d)
  {
    const int64_t stamp = pipe.clock->stamp_at(d.sample_pos);
    PingDetectionMsg msg;
    msg.header.stamp = rclcpp::Time(stamp, RCL_ROS_TIME);
    msg.header.frame_id = mic_id;
    msg.mic_id = mic_id;
    msg.sample_pos = d.sample_pos;
    msg.snr_db = static_cast<float>(d.snr_db);
    msg.match = static_cast<float>(d.match);
    msg.pslr_db = static_cast<float>(d.pslr_db);
    msg.clipped = d.clipped;
    msg.interval_ms = d.interval_samples ?
      static_cast<float>(*d.interval_samples / fs_ * 1e3) :
      std::numeric_limits<float>::quiet_NaN();
    msg.missed_before = static_cast<uint8_t>(std::min(d.missed_before, 255));
    msg.quality_flags = d.flags;
    msg.ping_id = grouper_.add(mic_id, stamp, steady_ns(), msg);
    detection_pub_->publish(msg);
    ++pipe.pings;

    if (echo_.enabled()) {
      PingEchoMsg echo;
      echo.header = msg.header;
      echo.ping_id = msg.ping_id;
      echo.mic_id = mic_id;
      echo.sample_rate = static_cast<uint32_t>(fs_);
      echo.window_start_ms = static_cast<float>(echo_.start_ms);
      echo.noise_floor = static_cast<float>(d.noise_floor);
      echo.raw = std::move(d.echo_raw);
      echo.envelope = std::move(d.echo_envelope);
      echo_pub_->publish(echo);
    }
    if (csv_.is_open()) {
      csv_ << csv_quote(mic_id) << "," << msg.ping_id << "," << stamp << "," <<
        csv_detection_fields(d, fs_) << "\n";
      csv_.flush();
    }
  }

  void publish_events(bool all)
  {
    for (auto & e : grouper_.pop_ready(steady_ns(), all)) {
      PingEventMsg ev;
      ev.header.stamp = rclcpp::Time(e.stamp_ns, RCL_ROS_TIME);
      ev.ping_id = e.ping_id;
      for (auto & m : e.members) {
        ev.detections.push_back(std::move(m.second));
      }
      if (ev.detections.size() < grouper_.expected().size()) {
        ++incomplete_events_;
      }
      ++events_;
      event_pub_->publish(ev);
    }
  }

  void log_stats()
  {
    const int64_t now = steady_ns();
    if (stats_period_ns_ <= 0 || now - stats_wall_ns_ < stats_period_ns_) {
      return;
    }
    const double cpu = process_cpu_seconds();
    const double wall = (now - stats_wall_ns_) / 1e9;
    std::string per_mic;
    for (auto & [mic, pipe] : pipes_) {
      char b[160];
      std::snprintf(
        b, sizeof(b), "%s%s: %.0fx real time, lag %.0f ms, %" PRIu64 " pings, %" PRIu64 " gaps",
        per_mic.empty() ? "" : " | ", mic.c_str(),
        pipe.busy_s > 0 ? pipe.audio_s / pipe.busy_s : 0.0, pipe.lag / fs_ * 1e3,
        pipe.pings, pipe.gaps);
      per_mic += b;
    }
    RCLCPP_INFO(
      get_logger(),
      "%s; process CPU %.1f %% of one core; %" PRIu64 " events (%" PRIu64 " incomplete, %" PRIu64
      " late)", per_mic.c_str(), 100.0 * (cpu - stats_cpu_s_) / wall, events_, incomplete_events_,
      grouper_.late_count());
    stats_wall_ns_ = now;
    stats_cpu_s_ = cpu;
  }

  // parameters and shared data (read-only after construction)
  std::string service_name_;
  int64_t request_timeout_ns_ = 0;
  int64_t max_samples_ = 0;
  std::size_t fft_size_ = 8192;
  EchoWindow echo_;
  double clock_window_s_ = 10.0;
  int64_t stats_period_ns_ = 0;
  DetectorConfig config_;
  PingTemplate tpl_;
  double fs_ = 384000.0;

  // executor thread only
  rclcpp::Client<GetAudio>::SharedPtr client_;
  rclcpp::TimerBase::SharedPtr timer_;
  std::vector<Cursor> cursors_;
  bool pending_ = false;
  int64_t pending_id_ = 0;
  int64_t pending_since_ns_ = 0;

  // shared between the threads (guarded by mutex_)
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<WorkItem> queue_;
  std::vector<std::string> mic_list_;
  bool stop_ = false;

  // worker thread only
  std::thread worker_;
  std::map<std::string, Pipeline> pipes_;
  EventGrouper<PingDetectionMsg> grouper_;
  std::vector<double> x_;
  std::ofstream csv_;
  uint64_t events_ = 0;
  uint64_t incomplete_events_ = 0;
  int64_t stats_wall_ns_ = 0;
  double stats_cpu_s_ = 0.0;

  // publishers are thread-safe
  rclcpp::Publisher<PingDetectionMsg>::SharedPtr detection_pub_;
  rclcpp::Publisher<PingEchoMsg>::SharedPtr echo_pub_;
  rclcpp::Publisher<PingEventMsg>::SharedPtr event_pub_;
};

}  // namespace p7_chirp_detector

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  int rc = 0;
  try {
    rclcpp::spin(std::make_shared<p7_chirp_detector::ChirpDetectorNode>());
  } catch (const std::exception & e) {
    RCLCPP_FATAL(rclcpp::get_logger("chirp_detector"), "%s", e.what());
    rc = 1;
  }
  rclcpp::shutdown();
  return rc;
}
