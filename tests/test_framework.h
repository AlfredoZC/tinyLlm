#pragma once

// Minimal test harness with no external dependencies.
// Usage:
//   TEST(vector_add_matches_cpu) { EXPECT_NEAR(a, b, 1e-6); }
//   int main() { return RUN_ALL_TESTS(); }
//
// Assertions are non-fatal: a failing EXPECT_* is reported and the test goes on,
// so one run shows every broken check. The macros are named EXPECT_* because
// cuda_compat.h already defines CHECK for CUDA error codes.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace testing {

struct TestCase {
  std::string name;
  std::function<void()> body;
};

// Function-local statics avoid the static initialization order problem:
// TEST() registers from a global constructor, possibly before any other global exists.
inline std::vector<TestCase>& registeredTests() {
  static std::vector<TestCase> tests;
  return tests;
}

inline int& failedCheckCount() {
  static int count = 0;
  return count;
}

struct Registrar {
  Registrar(const char* name, std::function<void()> body) {
    registeredTests().push_back({name, std::move(body)});
  }
};

inline void reportFailure(const char* file, int line, const std::string& message) {
  ++failedCheckCount();
  std::fprintf(stderr, "    FAILED %s:%d: %s\n", file, line, message.c_str());
}

inline int runAllTests() {
  int failedTests = 0;
  for (const TestCase& test : registeredTests()) {
    const int failuresBefore = failedCheckCount();
    std::printf("[ RUN  ] %s\n", test.name.c_str());
    const auto begin = std::chrono::steady_clock::now();
    test.body();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    const bool passed = failedCheckCount() == failuresBefore;
    // The time of each test shows which ones dominate a run (the emulated GPU tests are the slow ones).
    std::printf("[ %s ] %s (%.2f s)\n", passed ? " OK " : "FAIL", test.name.c_str(), seconds);
    if (!passed) {
      ++failedTests;
    }
  }
  std::printf("%zu tests, %d failed\n", registeredTests().size(), failedTests);
  return failedTests == 0 ? 0 : 1;
}

}  // namespace testing

#define TEST(test_name)                                                              \
  static void test_name##_body();                                                    \
  static const testing::Registrar test_name##_registrar(#test_name, test_name##_body); \
  static void test_name##_body()

#define RUN_ALL_TESTS() testing::runAllTests()

#define EXPECT_TRUE(condition)                                                \
  do {                                                                        \
    if (!(condition)) {                                                       \
      testing::reportFailure(__FILE__, __LINE__, "expected true: " #condition); \
    }                                                                         \
  } while (0)

#define EXPECT_EQ(actual, expected)                                                    \
  do {                                                                                 \
    if (!((actual) == (expected))) {                                                   \
      testing::reportFailure(__FILE__, __LINE__, #actual " == " #expected);            \
    }                                                                                  \
  } while (0)

// Absolute tolerance; NaN never passes.
#define EXPECT_NEAR(actual, expected, tolerance)                                       \
  do {                                                                                 \
    const double actual_value_ = static_cast<double>(actual);                          \
    const double expected_value_ = static_cast<double>(expected);                      \
    if (!(std::fabs(actual_value_ - expected_value_) <= static_cast<double>(tolerance))) { \
      testing::reportFailure(__FILE__, __LINE__,                                       \
                             std::string(#actual " ~= " #expected ": got ") +          \
                                 std::to_string(actual_value_) + ", expected " +       \
                                 std::to_string(expected_value_));                     \
    }                                                                                  \
  } while (0)
