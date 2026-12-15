#include "test_framework.h"

TEST(framework_counts_passing_checks) {
  EXPECT_TRUE(1 + 1 == 2);
  EXPECT_EQ(2 * 3, 6);
  EXPECT_NEAR(0.1 + 0.2, 0.3, 1e-12);
}

TEST(framework_nan_never_matches_near) {
  const double not_a_number = std::nan("");
  // NaN must fail EXPECT_NEAR, otherwise a broken kernel could pass its test.
  EXPECT_TRUE(!(std::fabs(not_a_number - 1.0) <= 1e-3));
}

int main() {
  return RUN_ALL_TESTS();
}
