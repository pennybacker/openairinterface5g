/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef __NR_POLAR_SHM_PROTOCOL__H__
#define __NR_POLAR_SHM_PROTOCOL__H__

#include <stdint.h>
#include <limits.h>
#include <time.h>
#include <unistd.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include "PHY/CODING/nrPolar_tools/nrPolar_coding_interface.h"

#define POLAR_SHM_NAME "/oai_polar_gpu"
#define POLAR_SHM_MAGIC 0x504F4C4152475055ULL  // "POLARGPU"
#define POLAR_SHM_VERSION 5
#define POLAR_SHM_MAX_UES 192

#define POLAR_GPU_MAX_N 512
#define POLAR_GPU_MAX_K 128
#define POLAR_GPU_MAX_PARAMS 64
#define POLAR_GPU_MAX_OPS 768
#define POLAR_GPU_MAX_SC 3276
#define POLAR_GPU_GOLD_WORDS ((POLAR_GPU_MAX_E + 31) / 32)
#define POLAR_GPU_MAX_GOLD_CACHE 512

enum PolarOpCode {
  POLAR_OP_F = 0,
  POLAR_OP_G = 1,
  POLAR_OP_BETA = 2,
  POLAR_OP_REP = 3,    // Repetition node: info[0..sz-2]==0, info[sz-1]==1 (level >= 1)
  POLAR_OP_RATE1 = 4,  // Rate-1 node: info[0..sz-1]==1 (level >= 1)
  POLAR_OP_SPC = 5,    // SPC node: info[0]==0, info[1..sz-1]==1 (level >= 2)
};

typedef struct {
  uint8_t op;          // PolarOpCode
  uint8_t level;       // node level (1..9), sz = 1 << (level - 1)
  uint8_t flags;       // bit0: left_all_frozen, bit1: dst_is_right
  uint8_t pad;
  uint16_t first_leaf;
  uint16_t pad2;
} PolarOp;

typedef struct {
  uint16_t N;
  uint16_t E;
  uint16_t K;
  uint16_t payloadBits;
  uint8_t n;
  uint8_t shortening;
  uint16_t num_ops;
  uint16_t rmp[POLAR_GPU_MAX_E];
  uint8_t info_pat[POLAR_GPU_MAX_N];
  uint16_t il_pat[POLAR_GPU_MAX_K];
  PolarOp ops[POLAR_GPU_MAX_OPS];
} PolarDciParamGpu;

enum PolarSlotState {
  POLAR_SLOT_FREE = 0,
  POLAR_SLOT_IDLE = 1,
  POLAR_SLOT_DONE = 3,
  POLAR_SLOT_INFLIGHT = 4,
  POLAR_SLOT_SUBMITTED_FUSED = 5,
};

typedef struct {
  uint32_t ready;
  uint16_t ofdm_symbol_size;
  uint16_t n_rb_dl;
  uint16_t symbols_per_slot;
  uint16_t slots_per_subframe;
  int16_t symbol_rotation[56][2];
  int16_t timeshift_rotation[POLAR_GPU_MAX_SC][2];
} PolarCellFepConfig;

typedef struct __attribute__((aligned(64))) {
  uint32_t state;           // atomic PolarSlotState
  uint32_t pid;
  uint32_t done_futex;
  polar_fused_pdcch_req_t fused;
} PolarShmUeSlot;

typedef struct {
  uint64_t magic;
  uint32_t version;
  uint32_t max_ues;
  uint32_t running;
  uint32_t param_lock;      // simple spinlock for param table registration
  uint32_t num_params;
  uint32_t doorbell;
  uint32_t daemon_sleeping; // 1 only while daemon is blocked in doorbell futex_wait
  uint32_t param_keys[POLAR_GPU_MAX_PARAMS];
  PolarCellFepConfig fep_cfg;
  PolarDciParamGpu params[POLAR_GPU_MAX_PARAMS];
  PolarShmUeSlot slots[POLAR_SHM_MAX_UES];
} PolarShmRegion;

static inline void polar_futex_wake_one(uint32_t *addr)
{
  syscall(SYS_futex, addr, FUTEX_WAKE, 1, NULL, NULL, 0);
}

static inline void polar_futex_wait(uint32_t *addr, uint32_t expected, long timeout_ns)
{
  struct timespec ts;
  ts.tv_sec = timeout_ns / 1000000000L;
  ts.tv_nsec = timeout_ns % 1000000000L;
  syscall(SYS_futex, addr, FUTEX_WAIT, expected, &ts, NULL, 0);
}

static inline int polar_subtree_all_frozen(const uint8_t *info_pat, int first_leaf, int len)
{
  for (int i = 0; i < len; ++i) {
    if (info_pat[first_leaf + i] != 0) return 0;
  }
  return 1;
}

static inline int polar_subtree_all_info(const uint8_t *info_pat, int first_leaf, int len)
{
  for (int i = 0; i < len; ++i) {
    if (info_pat[first_leaf + i] == 0) return 0;
  }
  return 1;
}

static inline int polar_subtree_is_rep(const uint8_t *info_pat, int first_leaf, int len)
{
  if (len < 2 || info_pat[first_leaf + len - 1] == 0) return 0;
  for (int i = 0; i < len - 1; ++i) {
    if (info_pat[first_leaf + i] != 0) return 0;
  }
  return 1;
}

static inline int polar_subtree_is_spc(const uint8_t *info_pat, int first_leaf, int len)
{
  if (len < 4 || info_pat[first_leaf] != 0) return 0;
  for (int i = 1; i < len; ++i) {
    if (info_pat[first_leaf + i] == 0) return 0;
  }
  return 1;
}

static inline int polar_emit_child_fast_ssc(const uint8_t *info_pat,
                                            int child_level,
                                            int first_leaf,
                                            int is_right_child,
                                            PolarOp *ops,
                                            int *num_ops)
{
  const int sz = 1 << child_level;
  const uint8_t rflag = (uint8_t)(is_right_child ? 2 : 0);
  if (polar_subtree_is_rep(info_pat, first_leaf, sz)) {
    if (*num_ops >= POLAR_GPU_MAX_OPS) return -1;
    PolarOp op = {POLAR_OP_REP, (uint8_t)child_level, rflag, 0, (uint16_t)first_leaf, 0};
    ops[(*num_ops)++] = op;
    return 1;
  }
  if (polar_subtree_all_info(info_pat, first_leaf, sz)) {
    if (*num_ops >= POLAR_GPU_MAX_OPS) return -1;
    PolarOp op = {POLAR_OP_RATE1, (uint8_t)child_level, rflag, 0, (uint16_t)first_leaf, 0};
    ops[(*num_ops)++] = op;
    return 1;
  }
  if (polar_subtree_is_spc(info_pat, first_leaf, sz)) {
    if (*num_ops >= POLAR_GPU_MAX_OPS) return -1;
    PolarOp op = {POLAR_OP_SPC, (uint8_t)child_level, rflag, 0, (uint16_t)first_leaf, 0};
    ops[(*num_ops)++] = op;
    return 1;
  }
  return 0;
}

static inline int polar_build_pruned_ops(const uint8_t *info_pat,
                                         int level,
                                         int first_leaf,
                                         int is_right_child,
                                         PolarOp *ops,
                                         int *num_ops)
{
  const int sz = 1 << (level - 1);
  const int left_frozen = polar_subtree_all_frozen(info_pat, first_leaf, sz);
  const int right_frozen = polar_subtree_all_frozen(info_pat, first_leaf + sz, sz);

  if (!left_frozen) {
    if (*num_ops >= POLAR_GPU_MAX_OPS) return 0;
    PolarOp op = {POLAR_OP_F, (uint8_t)level, 0, 0, (uint16_t)first_leaf, 0};
    ops[(*num_ops)++] = op;
    if (level > 1) {
      int special = polar_emit_child_fast_ssc(info_pat, level - 1, first_leaf, 0, ops, num_ops);
      if (special < 0) return 0;
      if (special == 0) {
        if (!polar_build_pruned_ops(info_pat, level - 1, first_leaf, 0, ops, num_ops)) return 0;
      }
    }
  }

  if (!right_frozen) {
    if (*num_ops >= POLAR_GPU_MAX_OPS) return 0;
    PolarOp op = {POLAR_OP_G, (uint8_t)level, (uint8_t)(left_frozen ? 1 : 0), 0, (uint16_t)first_leaf, 0};
    ops[(*num_ops)++] = op;
    if (level > 1) {
      int special = polar_emit_child_fast_ssc(info_pat, level - 1, first_leaf + sz, 1, ops, num_ops);
      if (special < 0) return 0;
      if (special == 0) {
        if (!polar_build_pruned_ops(info_pat, level - 1, first_leaf + sz, 1, ops, num_ops)) return 0;
      }
    }
  }

  if (level > 0 && !right_frozen) {
    if (*num_ops >= POLAR_GPU_MAX_OPS) return 0;
    uint8_t flags = (uint8_t)((left_frozen ? 1 : 0) | (is_right_child ? 2 : 0));
    PolarOp op = {POLAR_OP_BETA, (uint8_t)level, flags, 0, (uint16_t)first_leaf, 0};
    ops[(*num_ops)++] = op;
  }
  return 1;
}

#endif
