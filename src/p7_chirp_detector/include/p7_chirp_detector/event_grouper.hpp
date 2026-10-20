// Groups the detections of the same physical ping from all microphones.
//
// All mics hear a ping within a few milliseconds, and pings are ~1 s apart,
// so detections whose ROS times are within `tolerance` belong together. An
// event is finished when every expected mic has reported, or `timeout` after
// it was opened (so one deaf mic does not block it). A detection that
// arrives after its event was finished still gets that event's ping_id.
//
// Payload: any type with a `ping_id` member (PingDetection in the node).

#ifndef P7_CHIRP_DETECTOR__EVENT_GROUPER_HPP_
#define P7_CHIRP_DETECTOR__EVENT_GROUPER_HPP_

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace p7_chirp_detector
{

template<typename Payload>
class EventGrouper
{
public:
  struct Event
  {
    uint32_t ping_id = 0;
    int64_t stamp_ns = 0;           // earliest member stamp
    int64_t opened_ns = 0;          // processing time when opened (steady clock)
    std::vector<std::pair<std::string, Payload>> members;
  };

  EventGrouper(int64_t tolerance_ns, int64_t timeout_ns, std::size_t history = 32)
  : tolerance_ns_(tolerance_ns), timeout_ns_(timeout_ns), history_(history) {}

  void set_expected(std::vector<std::string> mics) {expected_ = std::move(mics);}
  const std::vector<std::string> & expected() const {return expected_;}

  // Assigns payload.ping_id and returns it.
  uint32_t add(const std::string & mic, int64_t stamp_ns, int64_t now_ns, Payload payload)
  {
    for (Event & e : open_) {
      if (near(e.stamp_ns, stamp_ns) && !has(e, mic)) {
        payload.ping_id = e.ping_id;
        e.stamp_ns = std::min(e.stamp_ns, stamp_ns);
        e.members.emplace_back(mic, std::move(payload));
        return e.ping_id;
      }
    }
    for (Closed & c : closed_) {
      if (near(c.stamp_ns, stamp_ns) && c.mics.count(mic) == 0) {
        c.mics.insert(mic);
        ++late_;
        return c.ping_id;       // too late for its event, but the id still matches
      }
    }
    Event e;
    e.ping_id = next_id_++;
    e.stamp_ns = stamp_ns;
    e.opened_ns = now_ns;
    payload.ping_id = e.ping_id;
    e.members.emplace_back(mic, std::move(payload));
    open_.push_back(std::move(e));
    return open_.back().ping_id;
  }

  // Events that are complete or timed out, members in the expected mic order.
  std::vector<Event> pop_ready(int64_t now_ns, bool all = false)
  {
    std::vector<Event> ready;
    for (auto it = open_.begin(); it != open_.end(); ) {
      const bool complete = !expected_.empty() && it->members.size() >= expected_.size();
      if (all || complete || now_ns - it->opened_ns >= timeout_ns_) {
        sort_members(*it);
        Closed c{it->ping_id, it->stamp_ns, {}};
        for (const auto & m : it->members) {
          c.mics.insert(m.first);
        }
        closed_.push_back(std::move(c));
        while (closed_.size() > history_) {
          closed_.pop_front();
        }
        ready.push_back(std::move(*it));
        it = open_.erase(it);
      } else {
        ++it;
      }
    }
    return ready;
  }

  std::size_t open_count() const {return open_.size();}
  uint64_t late_count() const {return late_;}

private:
  struct Closed
  {
    uint32_t ping_id;
    int64_t stamp_ns;
    std::set<std::string> mics;
  };

  bool near(int64_t a, int64_t b) const {return std::llabs(a - b) <= tolerance_ns_;}

  static bool has(const Event & e, const std::string & mic)
  {
    for (const auto & m : e.members) {
      if (m.first == mic) {
        return true;
      }
    }
    return false;
  }

  void sort_members(Event & e) const
  {
    auto rank = [this](const std::string & mic) {
        const auto it = std::find(expected_.begin(), expected_.end(), mic);
        return static_cast<std::size_t>(it - expected_.begin());
      };
    std::stable_sort(
      e.members.begin(), e.members.end(),
      [&rank](const auto & a, const auto & b) {return rank(a.first) < rank(b.first);});
  }

  int64_t tolerance_ns_;
  int64_t timeout_ns_;
  std::size_t history_;
  std::vector<std::string> expected_;
  std::deque<Event> open_;
  std::deque<Closed> closed_;
  uint32_t next_id_ = 0;
  uint64_t late_ = 0;
};

}  // namespace p7_chirp_detector

#endif  // P7_CHIRP_DETECTOR__EVENT_GROUPER_HPP_
