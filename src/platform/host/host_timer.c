/**
 * @file host_timer.c
 * @brief Host-only monotonic high-resolution timer implementation.
 */

#include "host_timer.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

uint64_t obcml_host_time_ns(void)
{
    LARGE_INTEGER freq;
    LARGE_INTEGER now;
    uint64_t ticks;
    uint64_t hz;
    uint64_t sec;
    uint64_t rem;

    if ((QueryPerformanceFrequency(&freq) == 0) || (QueryPerformanceCounter(&now) == 0)) {
        return 0ULL;
    }
    if ((freq.QuadPart <= 0) || (now.QuadPart < 0)) {
        return 0ULL;
    }

    ticks = (uint64_t)now.QuadPart;
    hz = (uint64_t)freq.QuadPart;
    sec = ticks / hz;
    rem = ticks % hz;
    return (sec * 1000000000ULL) + ((rem * 1000000000ULL) / hz);
}
#else
#include <time.h>

uint64_t obcml_host_time_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return ((uint64_t)ts.tv_sec * 1000000000ULL) + (uint64_t)ts.tv_nsec;
}
#endif

