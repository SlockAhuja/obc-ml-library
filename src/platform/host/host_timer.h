/**
 * @file host_timer.h
 * @brief Host-only monotonic high-resolution timer for benchmarking.
 */

#ifndef OBCML_HOST_TIMER_H
#define OBCML_HOST_TIMER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Return current monotonic timestamp in nanoseconds (host platform).
 */
uint64_t obcml_host_time_ns(void);

#ifdef __cplusplus
}
#endif

#endif /* OBCML_HOST_TIMER_H */

