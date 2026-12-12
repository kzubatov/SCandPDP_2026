// #pragma once

#ifndef HELPERS_H
#define HELPERS_H

#include <stdio.h>

#define G_UNUSED(x) ((void)(x))

#ifdef TEST_CORRECTNESS
#define PRINT_TIME(...) ((void)0)
#else
#define PRINT_TIME(...) printf(__VA_ARGS__)
#endif

#if defined(VERBOSE) && !defined(TEST_CORRECTNESS)
#define PRINT_VERBOSE(...) printf(__VA_ARGS__)
#else
#define PRINT_VERBOSE(...) ((void)0)
#endif

#ifndef G_DEBUG_LEVEL
#define G_DEBUG_LEVEL 0
#endif

#if G_DEBUG_LEVEL > 0
#include <assert.h>
#define G_ASSERT(x) assert(!!(x))
#define G_ASSERTF(x, FMT, ...)                                                                     \
  {                                                                                                \
    const int expression = !!(x);                                                                  \
    if (!expression)                                                                               \
    {                                                                                              \
      fprintf(stderr, FMT "\n", __VA_ARGS__);                                                      \
      assert(expression);                                                                          \
    }                                                                                              \
  }
#else
#define G_ASSERT(x) G_UNUSED((x))
#define G_ASSERTF(x, ...) G_UNUSED((x))
#endif

#endif
