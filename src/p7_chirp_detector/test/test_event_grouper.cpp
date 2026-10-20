// Grouping detections of the same ping from several mics.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "p7_chirp_detector/event_grouper.hpp"

namespace
{
struct Item
{
  uint32_t ping_id = 0;
  int value = 0;
};
constexpr int64_t ms = 1'000'000;
}  // namespace

TEST(EventGrouper, CompleteEventInMicOrder)
{
  p7_chirp_detector::EventGrouper<Item> g(20 * ms, 200 * ms);
  g.set_expected({"mic0", "mic1", "mic2"});
  const auto a = g.add("mic2", 1000 * ms, 0, Item{0, 2});
  const auto b = g.add("mic0", 1002 * ms, 0, Item{0, 0});
  EXPECT_TRUE(g.pop_ready(1 * ms).empty());
  const auto c = g.add("mic1", 999 * ms, 0, Item{0, 1});
  EXPECT_EQ(a, b);
  EXPECT_EQ(a, c);
  const auto ready = g.pop_ready(1 * ms);
  ASSERT_EQ(ready.size(), 1u);
  EXPECT_EQ(ready[0].stamp_ns, 999 * ms);
  ASSERT_EQ(ready[0].members.size(), 3u);
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(ready[0].members[i].first, "mic" + std::to_string(i));
    EXPECT_EQ(ready[0].members[i].second.value, i);
    EXPECT_EQ(ready[0].members[i].second.ping_id, a);
  }
}

TEST(EventGrouper, TimeoutAndLateDetection)
{
  p7_chirp_detector::EventGrouper<Item> g(20 * ms, 200 * ms);
  g.set_expected({"mic0", "mic1"});
  const auto id = g.add("mic0", 5000 * ms, 0, Item{});
  EXPECT_TRUE(g.pop_ready(100 * ms).empty());
  const auto ready = g.pop_ready(250 * ms);       // mic1 never came
  ASSERT_EQ(ready.size(), 1u);
  EXPECT_EQ(ready[0].members.size(), 1u);
  EXPECT_EQ(g.add("mic1", 5003 * ms, 300 * ms, Item{}), id);   // late, same id
  EXPECT_EQ(g.late_count(), 1u);
  EXPECT_EQ(g.open_count(), 0u);
}

TEST(EventGrouper, DifferentPingsGetDifferentIds)
{
  p7_chirp_detector::EventGrouper<Item> g(20 * ms, 200 * ms);
  g.set_expected({"mic0"});
  const auto a = g.add("mic0", 1000 * ms, 0, Item{});
  const auto b = g.add("mic0", 2000 * ms, 0, Item{});
  EXPECT_NE(a, b);
  EXPECT_EQ(g.pop_ready(0).size(), 2u);
}
