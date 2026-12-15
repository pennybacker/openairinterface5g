/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef __NR_POLAR_SHM_PROTOCOL__H__
#define __NR_POLAR_SHM_PROTOCOL__H__

#include <stdint.h>
#include <string.h>
#include <limits.h>
#include <time.h>
#include <unistd.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include "PHY/CODING/nrPolar_tools/nrPolar_coding_interface.h"

#define POLAR_SHM_NAME "/oai_polar_gpu"
#define POLAR_SHM_MAGIC 0x504F4C4152475055ULL  // "POLARGPU"
#define POLAR_SHM_VERSION 5
#define POLAR_SHM_MAX_UES 1280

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

#define POLAR_SHM_CACHE_RING 8
#define POLAR_SHM_CACHE_SIZE 512

typedef struct {
  uint64_t abs_slot;
  uint64_t h1;
  uint64_t h2;
  uint64_t meta;
} PolarShmCandSig;

typedef struct __attribute__((aligned(64))) {
  uint64_t seq;      // atomic seqlock: 0=empty, odd=writing, even=valid
  PolarShmCandSig sig;
  uint64_t payload;
  uint32_t crc_xor;
  uint32_t pad;
} PolarShmCandCacheEntry;

typedef struct {
  PolarShmCandCacheEntry entries[POLAR_SHM_CACHE_SIZE];
} PolarShmSlotCache;

typedef struct {
  uint64_t magic;
  uint32_t version;
  uint32_t max_ues;
  uint32_t running;
  uint32_t param_lock;      // simple spinlock for param table registration
  uint32_t num_params;
  uint32_t doorbell;
  uint32_t daemon_sleeping; // 1 only while daemon is blocked in doorbell futex_wait
  uint32_t slot_cache_enabled; // 1 when CHANMOD=0 (cell-common FD grid)
  uint32_t param_keys[POLAR_GPU_MAX_PARAMS];
  PolarCellFepConfig fep_cfg;
  PolarDciParamGpu params[POLAR_GPU_MAX_PARAMS];
  PolarShmSlotCache slot_cache[POLAR_SHM_CACHE_RING];
  PolarShmUeSlot slots[POLAR_SHM_MAX_UES];
} PolarShmRegion;

static inline uint64_t polar_shm_mix1(uint64_t h, uint64_t v)
{
  h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  return h;
}

static inline uint64_t polar_shm_mix2(uint64_t h, uint64_t v)
{
  h ^= v;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 31;
  return h;
}

static inline PolarShmCandSig polar_shm_compute_cand_sig(const polar_fused_pdcch_req_t *req,
                                                         const polar_fused_cand_desc_t *fc)
{
  const polar_fused_ss_desc_t *sd = &req->ss[fc->ss_idx];
  const uint32_t dur = sd->duration;
  const uint16_t llr_sz = (dur > 1U) ? sd->llr_size_symbol : 0U;
  const uint64_t k0 = ((uint64_t)sd->n_rb)
                      | ((uint64_t)sd->rb_offset << 16)
                      | ((uint64_t)sd->dmrs_ref << 32)
                      | ((uint64_t)sd->bwp_start << 48);
  const uint64_t k1 = ((uint64_t)llr_sz)
                      | ((uint64_t)sd->scrambling_id << 16)
                      | ((uint64_t)dur << 32)
                      | ((uint64_t)sd->start_symbs[fc->occ] << 40)
                      | ((uint64_t)req->slot_rx << 48);
  uint64_t fd6 = 0ULL;
  memcpy(&fd6, sd->freq_dom, 6);
  const uint64_t cmeta = ((uint64_t)fc->param_idx)
                         | ((uint64_t)fc->num_regs << 16)
                         | ((uint64_t)(fc->num_regs ? (fc->reg_llr_offset[0] & 0xfffU) : 0U) << 24)
                         | ((uint64_t)(fc->num_regs ? (fc->reg_llr_offset[fc->num_regs - 1] & 0xfffU) : 0U) << 36)
                         | ((uint64_t)(fc->c_init & 0xffffU) << 48);
  uint64_t h1 = 14695981039346656037ULL;
  uint64_t h2 = 0x517cc1b727220a95ULL;
  h1 = polar_shm_mix1(polar_shm_mix1(polar_shm_mix1(polar_shm_mix1(h1, req->fd_abs_slot), k0), k1), fd6);
  h2 = polar_shm_mix2(polar_shm_mix2(polar_shm_mix2(polar_shm_mix2(h2, req->fd_abs_slot), k0), k1), fd6);
  h1 = polar_shm_mix1(polar_shm_mix1(h1, (uint64_t)fc->c_init), cmeta);
  h2 = polar_shm_mix2(polar_shm_mix2(h2, (uint64_t)fc->c_init), cmeta);
  for (int r = 0; r < (int)fc->num_regs; r += 4) {
    uint64_t pack = 0ULL;
    int rem = (int)fc->num_regs - r;
    if (rem >= 4) {
      memcpy(&pack, &fc->reg_llr_offset[r], 8);
    } else {
      memcpy(&pack, &fc->reg_llr_offset[r], (size_t)rem * sizeof(uint16_t));
    }
    h1 = polar_shm_mix1(h1, pack);
    h2 = polar_shm_mix2(h2, pack);
  }
  PolarShmCandSig sig = {req->fd_abs_slot, h1, h2, cmeta};
  return sig;
}

static inline int polar_shm_cache_lookup(const PolarShmRegion *reg,
                                         const PolarShmCandSig *sig,
                                         uint64_t *out_payload,
                                         uint32_t *out_crc_xor)
{
  const PolarShmSlotCache *tbl = &reg->slot_cache[sig->abs_slot & (POLAR_SHM_CACHE_RING - 1)];
  const uint32_t mask = POLAR_SHM_CACHE_SIZE - 1;
  const uint32_t idx = (uint32_t)sig->h1 & mask;
  for (int probe = 0; probe < 16; ++probe) {
    const PolarShmCandCacheEntry *e = &tbl->entries[(idx + (uint32_t)probe) & mask];
    uint64_t s1 = __atomic_load_n(&e->seq, __ATOMIC_ACQUIRE);
    if (s1 == 0ULL) return 0;
    if (s1 & 1ULL) continue;
    PolarShmCandSig esig = e->sig;
    uint64_t epay = e->payload;
    uint32_t ecrc = e->crc_xor;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    uint64_t s2 = __atomic_load_n(&e->seq, __ATOMIC_RELAXED);
    if (s1 != s2) continue;
    if (esig.abs_slot != sig->abs_slot) continue;
    if (esig.h1 == sig->h1 && esig.h2 == sig->h2 && esig.meta == sig->meta) {
      *out_payload = epay;
      *out_crc_xor = ecrc;
      return 1;
    }
  }
  return 0;
}

static inline void polar_shm_cache_insert(PolarShmRegion *reg,
                                          const PolarShmCandSig *sig,
                                          uint64_t payload,
                                          uint32_t crc_xor)
{
  PolarShmSlotCache *tbl = &reg->slot_cache[sig->abs_slot & (POLAR_SHM_CACHE_RING - 1)];
  const uint32_t mask = POLAR_SHM_CACHE_SIZE - 1;
  const uint32_t idx = (uint32_t)sig->h1 & mask;
  for (int probe = 0; probe < 16; ++probe) {
    PolarShmCandCacheEntry *e = &tbl->entries[(idx + (uint32_t)probe) & mask];
    uint64_t s = __atomic_load_n(&e->seq, __ATOMIC_RELAXED);
    if (s == 0ULL || e->sig.abs_slot != sig->abs_slot ||
        (e->sig.h1 == sig->h1 && e->sig.h2 == sig->h2 && e->sig.meta == sig->meta)) {
      __atomic_store_n(&e->seq, s + 1ULL, __ATOMIC_RELEASE);
      __atomic_thread_fence(__ATOMIC_RELEASE);
      e->sig = *sig;
      e->payload = payload;
      e->crc_xor = crc_xor;
      __atomic_store_n(&e->seq, s + 2ULL, __ATOMIC_RELEASE);
      return;
    }
  }
}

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
