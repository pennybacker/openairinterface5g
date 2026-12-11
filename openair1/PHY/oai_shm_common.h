/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 *
 * Shared POSIX SHM helpers (futex wait/wake, stale-PID slot reaping) used by
 * FD-SHM (/oai_oru_fd), Polar GPU SHM (/oai_polar_gpu), and LDPC GPU SHM (/oai_ldpc_gpu).
 */
#ifndef OAI_SHM_COMMON_H
#define OAI_SHM_COMMON_H

#include <errno.h>
#include <limits.h>
#include <linux/futex.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline void oai_shm_futex_wake_all(uint32_t *addr)
{
  syscall(SYS_futex, addr, FUTEX_WAKE, INT32_MAX, NULL, NULL, 0);
}

static inline void oai_shm_futex_wake_one(uint32_t *addr)
{
  syscall(SYS_futex, addr, FUTEX_WAKE, 1, NULL, NULL, 0);
}

static inline void oai_shm_futex_wait(uint32_t *addr, uint32_t expected, long timeout_ns)
{
  struct timespec ts;
  ts.tv_sec = timeout_ns / 1000000000L;
  ts.tv_nsec = timeout_ns % 1000000000L;
  syscall(SYS_futex, addr, FUTEX_WAIT, expected, &ts, NULL, 0);
}

static inline bool oai_shm_reap_if_dead(uint32_t *state, uint32_t active_val, uint32_t free_val, uint32_t pid)
{
  uint32_t st = __atomic_load_n(state, __ATOMIC_ACQUIRE);
  if (st == active_val && pid > 0U && kill((pid_t)pid, 0) != 0 && errno == ESRCH) {
    return __atomic_compare_exchange_n(state, &st, free_val, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
  }
  return false;
}

static inline uint64_t oai_shm_align_up(uint64_t val, uint64_t align)
{
  return (val + align - 1ULL) & ~(align - 1ULL);
}

#ifdef __cplusplus
}
#endif

#endif /* OAI_SHM_COMMON_H */
