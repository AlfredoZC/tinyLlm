#include "server/metrics.h"

#include <algorithm>
#include <cmath>

namespace tinyllm {

double percentile(std::vector<double> values, double fraction) {
  if (values.empty()) {
    return 0.0;
  }
  fraction = std::min(1.0, std::max(0.0, fraction));
  std::sort(values.begin(), values.end());
  const double position = fraction * static_cast<double>(values.size() - 1);
  const size_t below = static_cast<size_t>(std::floor(position));
  const size_t above = std::min(below + 1, values.size() - 1);
  const double weight = position - static_cast<double>(below);
  return values[below] + weight * (values[above] - values[below]);
}

void LatencyLog::add(double milliseconds) {
  std::lock_guard<std::mutex> lock(mutex_);
  values_.push_back(milliseconds);
}

std::vector<double> LatencyLog::samples() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return values_;
}

}  // namespace tinyllm
