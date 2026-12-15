#pragma once

// Command-line numbers for the apps. std::atoi and strtol without a check turn "abc" into 0 and
// silently wrap "-1" into a huge unsigned value, so every number is parsed with an end pointer, an
// errno check and an explicit range, and a bad value stops the program with a message that names
// the option.

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace cli {

// A mistake in the command line: the apps print it with the usage and exit with code 2.
struct UsageError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

inline long parseInteger(const std::string& option, const std::string& text, long minimum, long maximum) {
  char* end = nullptr;
  errno = 0;
  const long value = std::strtol(text.c_str(), &end, 10);
  if (text.empty() || end != text.c_str() + text.size() || errno == ERANGE) {
    throw UsageError(option + ": \"" + text + "\" is not an integer");
  }
  if (value < minimum || value > maximum) {
    throw UsageError(option + ": " + text + " is outside " + std::to_string(minimum) + " ... " +
                     std::to_string(maximum));
  }
  return value;
}

// strtoul accepts a leading minus sign and wraps it around, so a negative number is rejected first.
inline uint32_t parseUnsigned(const std::string& option, const std::string& text, uint32_t maximum) {
  if (text.empty() || text[0] == '-' || text[0] == '+') {
    throw UsageError(option + ": \"" + text + "\" is not a non-negative integer");
  }
  char* end = nullptr;
  errno = 0;
  const unsigned long value = std::strtoul(text.c_str(), &end, 10);
  if (end != text.c_str() + text.size() || errno == ERANGE) {
    throw UsageError(option + ": \"" + text + "\" is not a non-negative integer");
  }
  if (value > maximum) {
    throw UsageError(option + ": " + text + " is larger than " + std::to_string(maximum));
  }
  return static_cast<uint32_t>(value);
}

// A finite number inside [minimum, maximum]; "nan" and "inf" are rejected.
inline float parseFloat(const std::string& option, const std::string& text, float minimum, float maximum) {
  char* end = nullptr;
  errno = 0;
  const float value = std::strtof(text.c_str(), &end);
  if (text.empty() || end != text.c_str() + text.size() || errno == ERANGE || !std::isfinite(value)) {
    throw UsageError(option + ": \"" + text + "\" is not a number");
  }
  if (value < minimum || value > maximum) {
    throw UsageError(option + ": " + text + " is outside " + std::to_string(minimum) + " ... " +
                     std::to_string(maximum));
  }
  return value;
}

}  // namespace cli
