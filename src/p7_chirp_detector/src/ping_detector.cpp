#include "p7_chirp_detector/ping_detector.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace p7_chirp_detector
{

namespace
{

// int(round(ms * 1e-3 * fs)) in Python; nearbyint rounds halves to even like Python
int64_t ms_to_samples(double ms, double fs)
{
  return static_cast<int64_t>(std::nearbyint(ms * 1e-3 * fs));
}

// numpy.median: the middle value, or the mean of the two middle values
double median(std::vector<double> & v)
{
  const std::size_t mid = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + mid, v.end());
  const double hi = v[mid];
  if (v.size() % 2 == 1) {
    return hi;
  }
  const double lo = *std::max_element(v.begin(), v.begin() + mid);
  return (lo + hi) / 2.0;
}

template<typename T>
void drop_front(std::deque<T> & d, int64_t n)
{
  const auto k = static_cast<std::size_t>(std::min<int64_t>(n, static_cast<int64_t>(d.size())));
  d.erase(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(k));
}

}  // namespace

std::string flags_to_string(uint16_t flags)
{
  static const char * names[] = {
    "low_snr", "low_match", "clipped", "low_pslr", "near_edge",
    "missed_before", "interval_short", "interval_long", "after_gap"};
  if (flags == 0) {
    return "ok";
  }
  std::string s;
  for (int i = 0; i < 9; ++i) {
    if (flags & (1u << i)) {
      if (!s.empty()) {
        s += ';';
      }
      s += names[i];
    }
  }
  return s;
}

PingDetector::PingDetector(
  const DetectionParams & params, const PingTemplate & tpl,
  int64_t stream_offset, EchoWindow echo, std::size_t fft_size)
: p_(params),
  offset_(stream_offset),
  fs_(static_cast<double>(params.sample_rate)),
  prefilter_(tpl.sos, tpl.zi),
  matched_(tpl.samples, tpl.analytic_imag, fft_size),
  L_(static_cast<int64_t>(tpl.samples.size())),
  echo_(echo)
{
  if (tpl.sample_rate != params.sample_rate) {
    throw std::invalid_argument("template and detector have different sample rates");
  }
  n_search_ = std::max<int64_t>(1, ms_to_samples(p_.search_ms, fs_));
  n_side0_ = ms_to_samples(p_.sidelobe_start_ms, fs_);
  n_side1_ = ms_to_samples(p_.sidelobe_end_ms, fs_);
  // decide a ping only when the whole search window AND the sidelobe window
  // after the latest possible peak are in: results never depend on blocks
  lookahead_ = n_search_ + n_side1_ + 2;
  n_hold_ = static_cast<int64_t>(std::nearbyint(p_.holdoff_s * fs_));
  n_win_ = std::max<int64_t>(1, static_cast<int64_t>(std::nearbyint(p_.noise_window_s * fs_)));
  n_clip_pre_ = ms_to_samples(p_.clip_pre_ms, fs_);
  period_ = p_.expected_period_s * fs_;
  tol_ = p_.period_tolerance_ms * 1e-3 * fs_;
  ratio_ = std::pow(10.0, p_.threshold_db / 20.0);
  onset_offset_ = tpl.onset_index - tpl.filter_delay_samples;
  if (echo_.enabled()) {
    echo_i0_ = ms_to_samples(echo_.start_ms, fs_);
    echo_n_ = ms_to_samples(echo_.end_ms, fs_) - echo_i0_;
    if (echo_i0_ < -n_clip_pre_) {
      throw std::invalid_argument("the echo window may start at most clip_pre_ms before the ping");
    }
  }
}

std::vector<Detection> PingDetector::process(const double * x, std::size_t n)
{
  std::vector<Detection> out;
  if (n == 0) {
    return out;
  }
  tmp_y_.resize(n);
  prefilter_.process(x, tmp_y_.data(), n);
  tmp_mf_.clear();
  tmp_en_.clear();
  matched_.process(tmp_y_.data(), n, tmp_mf_, tmp_en_);
  mf_.insert(mf_.end(), tmp_mf_.begin(), tmp_mf_.end());
  en_.insert(en_.end(), tmp_en_.begin(), tmp_en_.end());
  raw_.insert(raw_.end(), x, x + n);
  n_in_ += static_cast<int64_t>(n);
  update_floors(false);
  scan(false);
  finish_echo_windows(false, out);
  trim();
  return out;
}

std::vector<Detection> PingDetector::flush()
{
  std::vector<Detection> out;
  tmp_mf_.clear();
  tmp_en_.clear();
  matched_.flush(tmp_mf_, tmp_en_);
  mf_.insert(mf_.end(), tmp_mf_.begin(), tmp_mf_.end());
  en_.insert(en_.end(), tmp_en_.begin(), tmp_en_.end());
  update_floors(true);
  scan(true);
  finish_echo_windows(true, out);
  return out;
}

void PingDetector::update_floors(bool final)
{
  const int64_t end = mf_end();
  int64_t w = floors_.empty() ? 0 : floors_.rbegin()->first + 1;
  std::vector<double> values;
  while ((w + 1) * n_win_ <= end || (final && w * n_win_ < end)) {
    const int64_t a = std::max(w * n_win_, mf0_);
    const int64_t b = std::min((w + 1) * n_win_, end);
    if (b > a) {
      values.resize(static_cast<std::size_t>(b - a));
      for (int64_t k = a; k < b; ++k) {
        values[static_cast<std::size_t>(k - a)] = env(k);
      }
      floors_[w] = median(values);
    }
    ++w;
  }
}

std::optional<double> PingDetector::floor_at(int64_t k) const
{
  const int64_t w = k / n_win_;
  auto it = floors_.find(w - 1);
  if (it != floors_.end()) {
    return it->second;
  }
  it = floors_.find(w);
  if (it != floors_.end()) {
    return it->second;
  }
  return std::nullopt;
}

int64_t PingDetector::known_until() const
{
  return floors_.empty() ? 0 : (floors_.rbegin()->first + 2) * n_win_;
}

void PingDetector::scan(bool final)
{
  const int64_t end = mf_end();
  while (true) {
    const int64_t k0 = std::max({scan_, hold_until_, mf0_});
    const int64_t limit = std::min(end, known_until());
    if (k0 >= limit) {
      scan_ = std::max(scan_, std::min(k0, limit));
      break;
    }
    // first point above the threshold (each noise window has its own threshold)
    int64_t c = -1;
    for (int64_t k = k0; k < limit && c < 0; ) {
      const int64_t w = k / n_win_;
      const int64_t wend = std::min(limit, (w + 1) * n_win_);
      const double thr = ratio_ * floor_at(w * n_win_).value();
      for (; k < wend; ++k) {
        if (env(k) > thr) {
          c = k;
          break;
        }
      }
    }
    if (c < 0) {
      scan_ = limit;
      break;
    }
    if (!final && c + lookahead_ > end) {
      scan_ = c;          // wait for more data
      break;
    }
    make_detection(c, final);
  }
}

bool PingDetector::make_detection(int64_t c, bool final)
{
  const int64_t end = mf_end();
  const int64_t stop = std::min(c + n_search_, end);
  int64_t p = c;
  double peak = env(c);
  for (int64_t k = c + 1; k < stop; ++k) {
    const double e = env(k);
    if (e > peak) {
      peak = e;
      p = k;
    }
  }
  std::optional<double> fl = floor_at(p);
  if (!fl || *fl == 0.0) {
    fl = floor_at(c);
  }
  const double floor = fl.value();
  const double snr_db = 20.0 * std::log10(peak / std::max(floor, 1e-300));
  const double match = peak / std::sqrt(std::max(en_[static_cast<std::size_t>(p - mf0_)], 1e-300));
  if (match < p_.min_match) {
    // loud, but does not look like the ping: skip it and keep looking
    scan_ = stop;
    return false;
  }

  // sub-sample refinement: top of the parabola through the peak and its neighbours
  double delta = 0.0;
  if (mf0_ < p && p < end - 1) {
    const double a = env(p - 1);
    const double b = env(p);
    const double cc = env(p + 1);
    const double denom = a - 2 * b + cc;
    if (denom < 0) {
      delta = std::clamp(0.5 * (a - cc) / denom, -0.5, 0.5);
    }
  }
  const double pos = static_cast<double>(p) + delta + onset_offset_;

  const int64_t s0 = p + n_side0_;
  const int64_t s1 = std::min(p + n_side1_, end);
  double pslr_db = std::numeric_limits<double>::quiet_NaN();
  if (s1 > s0) {
    double side = 0.0;
    for (int64_t k = s0; k < s1; ++k) {
      side = std::max(side, env(k));
    }
    pslr_db = 20.0 * std::log10(peak / side);
  }

  const auto onset = static_cast<int64_t>(std::nearbyint(pos));
  const int64_t raw_end = raw0_ + static_cast<int64_t>(raw_.size());
  const int64_t r0 = std::max(onset - n_clip_pre_, raw0_);
  const int64_t r1 = std::min(onset + L_, raw_end);
  int n_clip = 0;
  for (int64_t k = r0; k < r1; ++k) {
    if (std::abs(raw_[static_cast<std::size_t>(k - raw0_)]) >= p_.clip_level) {
      ++n_clip;
    }
  }
  const bool clipped = n_clip >= p_.clip_min_samples;

  uint16_t flags = 0;
  if (snr_db < p_.min_snr_db) {
    flags |= LOW_SNR;
  }
  if (match < p_.good_match) {
    flags |= LOW_MATCH;
  }
  if (clipped) {
    flags |= CLIPPED;
  }
  if (pslr_db < p_.min_pslr_db) {      // false for NaN, like Python
    flags |= LOW_PSLR;
  }
  const bool near_start = c == 0 || onset - n_clip_pre_ < 0;
  const bool near_end = final && (p + n_side1_ > end || onset + L_ > n_in_);
  if (near_start || near_end) {
    flags |= NEAR_EDGE;
  }
  Detection d;
  if (last_pos_) {
    const double interval = pos - *last_pos_;
    const auto n = static_cast<int64_t>(std::nearbyint(interval / period_));
    if (n >= 2 && std::abs(interval - n * period_) <= n * tol_) {
      d.missed_before = static_cast<int>(n - 1);
      flags |= MISSED_BEFORE;
    } else if (interval < period_ - tol_) {
      flags |= INTERVAL_SHORT;
    } else if (interval > period_ + tol_) {
      flags |= INTERVAL_LONG;
    }
    d.interval_samples = interval;
  }
  if (after_gap_) {
    flags |= AFTER_GAP;
    after_gap_ = false;
  }

  d.ping_index = count_;
  d.sample_index = offset_ + onset;
  d.sample_pos = static_cast<double>(offset_) + pos;
  d.time_s = d.sample_pos / fs_;
  d.snr_db = snr_db;
  d.match = match;
  d.pslr_db = pslr_db;
  d.clipped = clipped;
  d.clipped_samples = n_clip;
  d.flags = flags;
  d.peak_index = offset_ + p;
  d.noise_floor = floor;
  waiting_.push_back(std::move(d));

  ++count_;
  last_pos_ = pos;
  hold_until_ = p + n_hold_;
  scan_ = hold_until_;
  return true;
}

void PingDetector::finish_echo_windows(bool final, std::vector<Detection> & out)
{
  while (!waiting_.empty()) {
    Detection & d = waiting_.front();
    if (echo_.enabled()) {
      const int64_t p = d.peak_index - offset_;
      const int64_t onset = d.sample_index - offset_;
      const int64_t raw_end = raw0_ + static_cast<int64_t>(raw_.size());
      const bool ready =
        (!echo_.envelope || p + echo_i0_ + echo_n_ <= mf_end()) &&
        (!echo_.raw || onset + echo_i0_ + echo_n_ <= raw_end);
      if (!ready && !final) {
        break;
      }
      if (echo_.envelope) {
        d.echo_envelope.reserve(static_cast<std::size_t>(echo_n_));
        for (int64_t k = p + echo_i0_; k < p + echo_i0_ + echo_n_ && k < mf_end(); ++k) {
          d.echo_envelope.push_back(k >= mf0_ ? static_cast<float>(env(k)) : 0.0f);
        }
      }
      if (echo_.raw) {
        d.echo_raw.reserve(static_cast<std::size_t>(echo_n_));
        for (int64_t k = onset + echo_i0_; k < onset + echo_i0_ + echo_n_ && k < raw_end; ++k) {
          const double v = k >= raw0_ ? raw_[static_cast<std::size_t>(k - raw0_)] * 32768.0 : 0.0;
          const double clamped = std::clamp(std::nearbyint(v), -32768.0, 32767.0);
          d.echo_raw.push_back(static_cast<int16_t>(clamped));
        }
      }
    }
    out.push_back(std::move(d));
    waiting_.pop_front();
  }
}

void PingDetector::trim()
{
  // drop buffered data that can no longer be needed (keeps memory constant)
  const int64_t first_open_window = floors_.empty() ? 0 : (floors_.rbegin()->first + 1) * n_win_;
  int64_t keep_mf = std::min(scan_ - 2 + std::min<int64_t>(0, echo_i0_), first_open_window);
  int64_t keep_raw = scan_ + static_cast<int64_t>(std::floor(onset_offset_)) -
    std::max(n_clip_pre_, -echo_i0_) - 2;
  for (const Detection & d : waiting_) {     // echo windows still being filled
    keep_mf = std::min(keep_mf, d.peak_index - offset_ + echo_i0_);
    keep_raw = std::min(keep_raw, d.sample_index - offset_ + echo_i0_);
  }
  // never move the start past the data we actually have (the next block must
  // still line up with its true stream index)
  keep_mf = std::min(keep_mf, mf_end());
  keep_raw = std::min(keep_raw, raw0_ + static_cast<int64_t>(raw_.size()));
  if (keep_mf > mf0_) {
    drop_front(mf_, keep_mf - mf0_);
    drop_front(en_, keep_mf - mf0_);
    mf0_ = keep_mf;
  }
  if (keep_raw > raw0_) {
    drop_front(raw_, keep_raw - raw0_);
    raw0_ = keep_raw;
  }
}

}  // namespace p7_chirp_detector
