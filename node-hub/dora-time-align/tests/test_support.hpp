#pragma once

#include <cstdio>
#include <cstdlib>

namespace test_support {

inline void check(bool condition, const char* expression, const char* file, int line) {
    if (!condition) {
        std::fprintf(stderr, "%s:%d: %s\n", file, line, expression);
        std::exit(EXIT_FAILURE);
    }
}

}  // namespace test_support

#define CHECK(condition) \
    test_support::check((condition), #condition, __FILE__, __LINE__)
