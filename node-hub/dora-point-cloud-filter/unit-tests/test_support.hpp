#pragma once

#include <cmath>
#include <cstdio>

namespace test_support {

inline int& failureCount() {
    static int count = 0;
    return count;
}

inline void report(bool condition, const char* expression, const char* file, int line) {
    if (!condition) {
        std::fprintf(stderr, "FAIL %s:%d: %s\n", file, line, expression);
        ++failureCount();
    }
}

inline void reportNear(double actual, double expected, double tolerance,
                       const char* expression, const char* file, int line) {
    if (!(std::fabs(actual - expected) <= tolerance)) {
        std::fprintf(stderr, "FAIL %s:%d: %s (actual %.6f, expected %.6f, tolerance %.6f)\n",
                     file, line, expression, actual, expected, tolerance);
        ++failureCount();
    }
}

inline int finish(const char* name) {
    if (failureCount() == 0) {
        std::printf("%s: OK\n", name);
        return 0;
    }
    std::printf("%s: %d failure(s)\n", name, failureCount());
    return 1;
}

}  // namespace test_support

#define CHECK(condition) \
    test_support::report((condition), #condition, __FILE__, __LINE__)

#define CHECK_NEAR(actual, expected, tolerance) \
    test_support::reportNear(static_cast<double>(actual), static_cast<double>(expected), \
                             (tolerance), #actual, __FILE__, __LINE__)
