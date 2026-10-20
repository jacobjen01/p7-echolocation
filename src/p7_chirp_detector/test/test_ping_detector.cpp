// The streaming detector on synthetic signals with known ping positions,
// and on the real quiet_1s.wav recording (skipped if not present).

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <numeric>
#include <string>
#include <vector>

#include "p7_chirp_detector/ping_detector.hpp"
#include "p7_chirp_detector/wav_reader.hpp"
#include "test_helpers.hpp"

using p7_chirp_detector::Detection;
namespace th = test_helpers;

namespace
{
constexpr double kFs = 384000.0;

std::vector<double> starts(int n, double first_s = 0.3)
{
  const double fracs[] = {0.0, 0.25, 0.5, 0.73, 0.9, 0.11};
  std::vector<double> s;
  for (int i = 0; i < n; ++i) {
    s.push_back(first_s * kFs + i * kFs + 1000.0 * i + fracs[i % 6]);
  }
  return s;
}
}  // namespace

TEST(PingDetector, FindsPingsAtSubSamplePositions)
{
  const auto tpl = th::ping_template();
  const auto pos = starts(5);
  const auto dets = th::detect(th::recording(tpl, pos, 5.2));
  ASSERT_EQ(dets.size(), pos.size());
  // The reported onset is template start + onset_index plus a small constant:
  // the test pings are the already filtered template, filtered a second time
  // here, which delays them a bit more than the group delay the detector
  // corrects for (measured: ~3.4 samples = 9 us). Real recordings are filtered
  // once, like the template. What matters: the same offset for every ping.
  std::vector<double> err;
  for (std::size_t i = 0; i < dets.size(); ++i) {
    err.push_back(dets[i].sample_pos - (pos[i] + tpl.onset_index));
    EXPECT_EQ(dets[i].flags, 0) << p7_chirp_detector::flags_to_string(dets[i].flags);
    EXPECT_GT(dets[i].match, 0.95);
  }
  const double mean = std::accumulate(err.begin(), err.end(), 0.0) / err.size();
  double var = 0.0;
  for (double e : err) {
    var += (e - mean) * (e - mean);
  }
  EXPECT_LT(std::sqrt(var / err.size()), 0.05);
  EXPECT_LT(std::abs(mean), 6.0);
}

TEST(PingDetector, NoiseAloneGivesNothing)
{
  const auto tpl = th::ping_template();
  EXPECT_TRUE(th::detect(th::recording(tpl, {}, 3.0)).empty());
}

TEST(PingDetector, BlockSizeDoesNotChangeResults)
{
  const auto tpl = th::ping_template();
  // two of the pings clipped: the clipping check must not depend on blocks either
  auto x = th::recording(tpl, starts(4), 4.2, {20.0, 0.5, 20.0, 20.0});
  for (auto & v : x) {
    v = std::clamp(v, -1.0, 32767.0 / 32768.0);
  }
  const auto ref = th::detect(x, 0);
  ASSERT_EQ(ref.size(), 4u);
  EXPECT_TRUE(ref[0].clipped && !ref[1].clipped && ref[2].clipped && ref[3].clipped);
  for (std::size_t block : {4096u, 7680u, 100003u}) {
    const auto got = th::detect(x, block);
    ASSERT_EQ(got.size(), ref.size()) << "block " << block;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      EXPECT_EQ(got[i].sample_index, ref[i].sample_index);
      EXPECT_NEAR(got[i].sample_pos, ref[i].sample_pos, 1e-9);
      EXPECT_NEAR(got[i].snr_db, ref[i].snr_db, 1e-9);
      EXPECT_NEAR(got[i].pslr_db, ref[i].pslr_db, 1e-9);
      EXPECT_EQ(got[i].clipped_samples, ref[i].clipped_samples) << "block " << block;
      EXPECT_EQ(got[i].flags, ref[i].flags);
    }
  }
}

TEST(PingDetector, IntervalFlags)
{
  const auto tpl = th::ping_template();
  // 10 ms late, then one ping missing
  const std::vector<double> pos = {0.3 * kFs, 1.3 * kFs, 2.31 * kFs, 3.3 * kFs, 5.3 * kFs};
  const auto d = th::detect(th::recording(tpl, pos, 5.6));
  ASSERT_EQ(d.size(), 5u);
  EXPECT_EQ(d[1].flags, 0);
  EXPECT_TRUE(d[2].flags & p7_chirp_detector::INTERVAL_LONG);
  EXPECT_TRUE(d[3].flags & p7_chirp_detector::INTERVAL_SHORT);
  EXPECT_TRUE(d[4].flags & p7_chirp_detector::MISSED_BEFORE);
  EXPECT_EQ(d[4].missed_before, 1);
}

TEST(PingDetector, EchoWindowAndStreamOffset)
{
  const auto tpl = th::ping_template();
  const auto x = th::recording(tpl, starts(2), 2.2);
  p7_chirp_detector::EchoWindow echo{0.0, 30.0, true, true};
  const auto plain = th::detect(x, 7680);
  const auto with_echo = th::detect(x, 7680, echo, 1000000);
  ASSERT_EQ(with_echo.size(), plain.size());
  for (std::size_t i = 0; i < plain.size(); ++i) {
    EXPECT_NEAR(with_echo[i].sample_pos, plain[i].sample_pos + 1000000, 1e-6);
    ASSERT_EQ(with_echo[i].echo_envelope.size(), 11520u);
    ASSERT_EQ(with_echo[i].echo_raw.size(), 11520u);
    // index 0 of the envelope is the direct-path peak
    EXPECT_NEAR(with_echo[i].echo_envelope[0] / with_echo[i].noise_floor,
      std::pow(10.0, with_echo[i].snr_db / 20.0), 1e-3 * std::pow(10.0, with_echo[i].snr_db / 20));
  }
}

TEST(PingDetector, AfterGapFlag)
{
  const auto tpl = th::ping_template();
  const auto x = th::recording(tpl, starts(2), 2.2);
  const auto cfg = th::config();
  p7_chirp_detector::PingDetector det(cfg.detection, tpl);
  det.mark_after_gap();
  auto d = det.process(x.data(), x.size());
  auto rest = det.flush();
  d.insert(d.end(), rest.begin(), rest.end());
  ASSERT_EQ(d.size(), 2u);
  EXPECT_TRUE(d[0].flags & p7_chirp_detector::AFTER_GAP);
  EXPECT_FALSE(d[1].flags & p7_chirp_detector::AFTER_GAP);
}

TEST(PingDetector, RealRecordingQuiet1s)
{
  const std::string path = std::string(P7_REPO_DIR) + "/recordings/quiet_1s.wav";
  if (!std::filesystem::exists(path)) {
    GTEST_SKIP() << "dataset not present";
  }
  p7_chirp_detector::WavReader wav(path);
  std::vector<double> x(static_cast<std::size_t>(wav.frames()));
  ASSERT_EQ(wav.read(x.data(), x.size()), x.size());
  const auto d = th::detect(x, 7680);
  ASSERT_EQ(d.size(), 60u);
  for (std::size_t i = 0; i < d.size(); ++i) {
    EXPECT_EQ(d[i].flags, 0) << i;
    if (i > 0) {
      EXPECT_NEAR(*d[i].interval_samples, kFs, 0.002 * kFs);
    }
  }
}
