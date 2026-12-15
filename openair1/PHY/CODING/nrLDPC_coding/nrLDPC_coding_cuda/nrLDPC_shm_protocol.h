/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef __NR_LDPC_SHM_PROTOCOL__H__
#define __NR_LDPC_SHM_PROTOCOL__H__

#include <stdint.h>
#include <time.h>
#include <unistd.h>
#include <linux/futex.h>
#include <sys/syscall.h>

#define LDPC_SHM_NAME "/oai_ldpc_gpu"
#define LDPC_SHM_MAGIC 0x4C44504347505530ULL  // "LDPCGPU0"
#define LDPC_SHM_VERSION 1
#define LDPC_SHM_MAX_UES 1280
#define LDPC_SHM_MAX_HARQ 512
#define LDPC_SHM_MAX_C 40
#define LDPC_SHM_MAX_LLR 327680
#define LDPC_SHM_MAX_OUT_BYTES (LDPC_SHM_MAX_C * 1056)  // 40 * (8448/8)

enum LdpcSlotState {
  LDPC_SLOT_FREE = 0,
  LDPC_SLOT_IDLE = 1,
  LDPC_SLOT_SUBMITTED = 2,
  LDPC_SLOT_DONE = 3,
};

typedef struct __attribute__((aligned(64))) {
  uint32_t state;           // atomic LdpcSlotState
  uint32_t pid;
  uint32_t done_futex;
  int32_t status;           // 0 = ok, <0 = error
  uint8_t BG;
  uint8_t R;
  uint8_t Qm;
  uint8_t rv_index;
  uint8_t d_to_be_cleared;
  uint8_t max_iter;
  uint16_t Z;
  uint16_t C;
  uint16_t harq_pid;
  uint32_t K;
  uint32_t F;
  uint32_t Kprime;
  uint32_t E1;
  uint32_t E2;
  uint32_t r_firstE2;
  uint32_t tbslbrm;
  uint32_t total_llrs;
  uint32_t out_bytes;
  int16_t llrs[LDPC_SHM_MAX_LLR];
  uint8_t out_bits[LDPC_SHM_MAX_OUT_BYTES];
} LdpcShmUeSlot;

typedef struct {
  uint64_t magic;
  uint32_t version;
  uint32_t max_ues;
  uint32_t running;
  uint32_t doorbell;
  LdpcShmUeSlot slots[LDPC_SHM_MAX_UES];
} LdpcShmRegion;

static inline void ldpc_futex_wake_one(uint32_t *addr)
{
  syscall(SYS_futex, addr, FUTEX_WAKE, 1, NULL, NULL, 0);
}

static inline void ldpc_futex_wait(uint32_t *addr, uint32_t expected, long timeout_ns)
{
  struct timespec ts;
  ts.tv_sec = timeout_ns / 1000000000L;
  ts.tv_nsec = timeout_ns % 1000000000L;
  syscall(SYS_futex, addr, FUTEX_WAIT, expected, &ts, NULL, 0);
}

#endif
