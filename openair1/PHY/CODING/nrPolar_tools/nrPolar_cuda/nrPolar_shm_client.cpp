/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "PHY/CODING/nrPolar_tools/nrPolar_coding_interface.h"
#include "PHY/CODING/nrPolar_tools/nrPolar_cuda/nrPolar_shm_protocol.h"

namespace {

#define POLAR_CLIENT_MAX_LOCAL_UES 32

struct PolarDaemonClient {
  pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
  bool initialized = false;
  int shm_fd = -1;
  PolarShmRegion *shm_region = nullptr;
  int shm_slot = -1;
  int ue_shm_slots[POLAR_CLIENT_MAX_LOCAL_UES];
  uint32_t ue_wait_seq[POLAR_CLIENT_MAX_LOCAL_UES];
  int8_t param_lut[65][17];
};

static int claim_polar_shm_slot(PolarShmRegion *reg)
{
  for (uint32_t i = 0; i < POLAR_SHM_MAX_UES; ++i) {
    uint32_t cur = __atomic_load_n(&reg->slots[i].state, __ATOMIC_ACQUIRE);
    if (cur != POLAR_SLOT_FREE) {
      pid_t old_pid = (pid_t)reg->slots[i].pid;
      if (old_pid > 0 && kill(old_pid, 0) != 0 && errno == ESRCH) {
        __atomic_compare_exchange_n(&reg->slots[i].state, &cur, POLAR_SLOT_FREE,
                                    false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
      }
    }
    uint32_t expected = POLAR_SLOT_FREE;
    if (__atomic_compare_exchange_n(&reg->slots[i].state, &expected, POLAR_SLOT_IDLE,
                                    false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
      reg->slots[i].pid = (uint32_t)getpid();
      return (int)i;
    }
  }
  return -1;
}

static PolarDaemonClient g_state;

static bool try_connect_polar_daemon(PolarDaemonClient &st)
{
  const char *name = getenv("OAI_POLAR_SHM_NAME");
  if (!name || name[0] == '\0') name = POLAR_SHM_NAME;

  int fd = shm_open(name, O_RDWR, 0);
  if (fd < 0) return false;

  void *ptr = mmap(nullptr, sizeof(PolarShmRegion), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (ptr == MAP_FAILED) {
    close(fd);
    return false;
  }
  auto *reg = static_cast<PolarShmRegion *>(ptr);
  if (reg->magic != POLAR_SHM_MAGIC || reg->version != POLAR_SHM_VERSION ||
      __atomic_load_n(&reg->running, __ATOMIC_ACQUIRE) != 1U) {
    munmap(reg, sizeof(PolarShmRegion));
    close(fd);
    return false;
  }

  int slot = -1;
  for (uint32_t i = 0; i < POLAR_SHM_MAX_UES; ++i) {
    uint32_t cur = __atomic_load_n(&reg->slots[i].state, __ATOMIC_ACQUIRE);
    if (cur != POLAR_SLOT_FREE) {
      pid_t old_pid = (pid_t)reg->slots[i].pid;
      if (old_pid > 0 && kill(old_pid, 0) != 0 && errno == ESRCH) {
        __atomic_compare_exchange_n(&reg->slots[i].state, &cur, POLAR_SLOT_FREE,
                                    false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
      }
    }
    uint32_t expected = POLAR_SLOT_FREE;
    if (__atomic_compare_exchange_n(&reg->slots[i].state, &expected, POLAR_SLOT_IDLE,
                                    false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
      reg->slots[i].pid = (uint32_t)getpid();
      slot = (int)i;
      break;
    }
  }
  if (slot < 0) {
    munmap(reg, sizeof(PolarShmRegion));
    close(fd);
    return false;
  }

  st.shm_fd = fd;
  st.shm_region = reg;
  st.shm_slot = slot;
  printf("CUDA Polar DCI decoder connected to shared GPU daemon (%s, slot %d).\n", name, slot + 1);
  return true;
}

}  // namespace

extern "C" {

int32_t polar_cuda_init_impl(void)
{
  pthread_mutex_lock(&g_state.lock);
  if (g_state.initialized) {
    pthread_mutex_unlock(&g_state.lock);
    return 0;
  }
  if (!try_connect_polar_daemon(g_state)) {
    pthread_mutex_unlock(&g_state.lock);
    return -1;
  }
  memset(g_state.param_lut, -1, sizeof(g_state.param_lut));
  for (int i = 0; i < POLAR_CLIENT_MAX_LOCAL_UES; ++i) g_state.ue_shm_slots[i] = -1;
  g_state.ue_shm_slots[0] = g_state.shm_slot;
  g_state.initialized = true;
  pthread_mutex_unlock(&g_state.lock);
  return 0;
}

int32_t polar_cuda_shutdown_impl(void)
{
  pthread_mutex_lock(&g_state.lock);
  if (!g_state.initialized) {
    pthread_mutex_unlock(&g_state.lock);
    return 0;
  }
  if (g_state.shm_region) {
    for (int i = 0; i < POLAR_CLIENT_MAX_LOCAL_UES; ++i) {
      int s = g_state.ue_shm_slots[i];
      if (s >= 0) {
        g_state.shm_region->slots[s].pid = 0;
        __atomic_store_n(&g_state.shm_region->slots[s].state, POLAR_SLOT_FREE, __ATOMIC_RELEASE);
        g_state.ue_shm_slots[i] = -1;
      }
    }
    g_state.shm_slot = -1;
    munmap(g_state.shm_region, sizeof(PolarShmRegion));
    g_state.shm_region = nullptr;
  }
  if (g_state.shm_fd >= 0) {
    close(g_state.shm_fd);
    g_state.shm_fd = -1;
  }
  g_state.initialized = false;
  pthread_mutex_unlock(&g_state.lock);
  return 0;
}

int polar_cuda_find_param_idx_impl(uint16_t dci_length, uint8_t agg_level)
{
  if (!g_state.initialized || dci_length > 64 || agg_level > 16) return -1;
  int8_t cached = g_state.param_lut[dci_length][agg_level];
  if (cached >= 0) return (int)cached;
  uint32_t key = ((uint32_t)dci_length << 8) | agg_level;
  uint32_t n = __atomic_load_n(&g_state.shm_region->num_params, __ATOMIC_ACQUIRE);
  for (uint32_t i = 0; i < n; ++i) {
    if (g_state.shm_region->param_keys[i] == key) {
      g_state.param_lut[dci_length][agg_level] = (int8_t)i;
      return (int)i;
    }
  }
  return -1;
}

int polar_cuda_register_param_impl(uint16_t dci_length,
                                   uint8_t agg_level,
                                   uint16_t N,
                                   uint16_t E,
                                   uint16_t K,
                                   uint16_t payloadBits,
                                   uint8_t n,
                                   uint8_t shortening,
                                   const uint16_t *rmp,
                                   const uint8_t *info_pat,
                                   const uint16_t *il_pat)
{
  if (!g_state.initialized) return -1;
  uint32_t key = ((uint32_t)dci_length << 8) | agg_level;
  PolarShmRegion *reg = g_state.shm_region;

  uint32_t expected = 0;
  while (!__atomic_compare_exchange_n(&reg->param_lock, &expected, 1U, false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
    expected = 0;
  }
  uint32_t cur = __atomic_load_n(&reg->num_params, __ATOMIC_ACQUIRE);
  for (uint32_t i = 0; i < cur; ++i) {
    if (reg->param_keys[i] == key) {
      __atomic_store_n(&reg->param_lock, 0U, __ATOMIC_RELEASE);
      return (int)i;
    }
  }
  if (cur >= POLAR_GPU_MAX_PARAMS) {
    __atomic_store_n(&reg->param_lock, 0U, __ATOMIC_RELEASE);
    return -1;
  }
  PolarDciParamGpu *dst = &reg->params[cur];
  dst->N = N;
  dst->E = E;
  dst->K = K;
  dst->payloadBits = payloadBits;
  dst->n = n;
  dst->shortening = shortening;
  memcpy(dst->rmp, rmp, E * sizeof(uint16_t));
  memcpy(dst->info_pat, info_pat, N * sizeof(uint8_t));
  memcpy(dst->il_pat, il_pat, K * sizeof(uint16_t));
  int num_ops = 0;
  if (!polar_build_pruned_ops(info_pat, n, 0, 0, dst->ops, &num_ops)) {
    __atomic_store_n(&reg->param_lock, 0U, __ATOMIC_RELEASE);
    return -1;
  }
  if (num_ops > 0 && dst->ops[num_ops - 1].op == POLAR_OP_BETA && dst->ops[num_ops - 1].level == n) {
    num_ops--;
  }
  dst->num_ops = (uint16_t)num_ops;
  reg->param_keys[cur] = key;
  __atomic_store_n(&reg->num_params, cur + 1U, __ATOMIC_RELEASE);
  __atomic_store_n(&reg->param_lock, 0U, __ATOMIC_RELEASE);
  if (dci_length <= 64 && agg_level <= 16)
    g_state.param_lut[dci_length][agg_level] = (int8_t)cur;
  return (int)cur;
}

int32_t polar_cuda_register_fep_impl(uint16_t ofdm_symbol_size,
                                     uint16_t n_rb_dl,
                                     uint16_t symbols_per_slot,
                                     uint16_t slots_per_subframe,
                                     const int16_t *symbol_rotation_dl,
                                     const int16_t *timeshift_rotation)
{
  if (!g_state.initialized) return -1;
  if (ofdm_symbol_size != 768 && ofdm_symbol_size != 512 && ofdm_symbol_size != 1024 &&
      ofdm_symbol_size != 1536 && ofdm_symbol_size != 2048 && ofdm_symbol_size != 4096) {
    return -1;
  }
  uint32_t nbins = (uint32_t)n_rb_dl * 12U;
  uint32_t nrot = (uint32_t)symbols_per_slot * slots_per_subframe;
  if (nbins > POLAR_GPU_MAX_SC || nrot > 56U) return -1;

  PolarShmRegion *reg = g_state.shm_region;
  if (__atomic_load_n(&reg->fep_cfg.ready, __ATOMIC_ACQUIRE) != 0U) {
    return (reg->fep_cfg.ofdm_symbol_size == ofdm_symbol_size && reg->fep_cfg.n_rb_dl == n_rb_dl) ? 0 : -1;
  }

  uint32_t expected = 0;
  while (!__atomic_compare_exchange_n(&reg->param_lock, &expected, 1U, false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
    expected = 0;
  }
  if (__atomic_load_n(&reg->fep_cfg.ready, __ATOMIC_ACQUIRE) == 0U) {
    reg->fep_cfg.ofdm_symbol_size = ofdm_symbol_size;
    reg->fep_cfg.n_rb_dl = n_rb_dl;
    reg->fep_cfg.symbols_per_slot = symbols_per_slot;
    reg->fep_cfg.slots_per_subframe = slots_per_subframe;
    memcpy(reg->fep_cfg.symbol_rotation, symbol_rotation_dl, nrot * 2U * sizeof(int16_t));
    memcpy(reg->fep_cfg.timeshift_rotation, timeshift_rotation, nbins * 2U * sizeof(int16_t));
    __atomic_store_n(&reg->fep_cfg.ready, 1U, __ATOMIC_RELEASE);
  }
  __atomic_store_n(&reg->param_lock, 0U, __ATOMIC_RELEASE);
  return 0;
}

polar_fused_pdcch_req_t *polar_cuda_get_fused_buffer_impl(void)
{
  if (!g_state.initialized) return nullptr;
  return &g_state.shm_region->slots[g_state.shm_slot].fused;
}

int32_t polar_cuda_decode_pdcch_fused_impl(void)
{
  if (!g_state.initialized) return -1;
  PolarShmRegion *reg = g_state.shm_region;
  PolarShmUeSlot *slot = &reg->slots[g_state.shm_slot];
  uint32_t seq = __atomic_load_n(&slot->done_futex, __ATOMIC_ACQUIRE);
  __atomic_store_n(&slot->state, POLAR_SLOT_SUBMITTED_FUSED, __ATOMIC_SEQ_CST);
  if (__atomic_load_n(&reg->daemon_sleeping, __ATOMIC_SEQ_CST) != 0U) {
    __atomic_fetch_add(&reg->doorbell, 1U, __ATOMIC_ACQ_REL);
    polar_futex_wake_one(&reg->doorbell);
  }
  while (__atomic_load_n(&slot->state, __ATOMIC_ACQUIRE) != POLAR_SLOT_DONE) {
    if (__atomic_load_n(&reg->running, __ATOMIC_ACQUIRE) == 0U) return -1;
    polar_futex_wait(&slot->done_futex, seq, 5000000L);
    seq = __atomic_load_n(&slot->done_futex, __ATOMIC_ACQUIRE);
  }
  __atomic_store_n(&slot->state, POLAR_SLOT_IDLE, __ATOMIC_RELEASE);
  return 0;
}

polar_fused_pdcch_req_t *polar_cuda_get_fused_buffer_for_ue_impl(int ue_idx)
{
  if (!g_state.initialized || ue_idx < 0 || ue_idx >= POLAR_CLIENT_MAX_LOCAL_UES) return nullptr;
  int s = g_state.ue_shm_slots[ue_idx];
  if (s < 0) {
    s = claim_polar_shm_slot(g_state.shm_region);
    if (s < 0) return nullptr;
    g_state.ue_shm_slots[ue_idx] = s;
  }
  return &g_state.shm_region->slots[s].fused;
}

int32_t polar_cuda_submit_pdcch_fused_async_impl(int ue_idx)
{
  if (!g_state.initialized || ue_idx < 0 || ue_idx >= POLAR_CLIENT_MAX_LOCAL_UES) return -1;
  int s = g_state.ue_shm_slots[ue_idx];
  if (s < 0) return -1;
  PolarShmRegion *reg = g_state.shm_region;
  PolarShmUeSlot *slot = &reg->slots[s];
  // Lock-free CHANMOD=0 shared slot-cache fast path: zero syscalls, zero daemon traffic!
  if (slot->fused.is_freq_domain == 2 &&
      __atomic_load_n(&reg->slot_cache_enabled, __ATOMIC_ACQUIRE) != 0U) {
    const int n = (int)slot->fused.num_candidates;
    if (n > 0 && n <= POLAR_GPU_MAX_CANDIDATES) {
      bool all_hit = true;
      for (int c = 0; c < n; ++c) {
        const polar_fused_cand_desc_t *fc = &slot->fused.cands[c];
        if (fc->ss_idx >= POLAR_GPU_MAX_SS || fc->occ >= 4) {
          all_hit = false;
          break;
        }
        PolarShmCandSig sig = polar_shm_compute_cand_sig(&slot->fused, fc);
        if (!polar_shm_cache_lookup(reg, &sig, &slot->fused.out_payload[c], &slot->fused.out_crc_xor[c])) {
          all_hit = false;
          break;
        }
      }
      if (all_hit) {
        __atomic_store_n(&slot->state, POLAR_SLOT_DONE, __ATOMIC_RELEASE);
        return 0;
      }
    }
  }
  g_state.ue_wait_seq[ue_idx] = __atomic_load_n(&slot->done_futex, __ATOMIC_ACQUIRE);
  __atomic_store_n(&slot->state, POLAR_SLOT_SUBMITTED_FUSED, __ATOMIC_SEQ_CST);
  return 0;
}

int32_t polar_cuda_kick_and_wait_pdcch_group_impl(const int *ue_idxs, int count)
{
  if (!g_state.initialized || count <= 0) return 0;
  PolarShmRegion *reg = g_state.shm_region;
  bool any_pending = false;
  for (int i = 0; i < count; ++i) {
    int u = ue_idxs[i];
    if (u < 0 || u >= POLAR_CLIENT_MAX_LOCAL_UES) continue;
    int s = g_state.ue_shm_slots[u];
    if (s < 0) continue;
    if (__atomic_load_n(&reg->slots[s].state, __ATOMIC_ACQUIRE) != POLAR_SLOT_DONE) {
      any_pending = true;
      break;
    }
  }
  if (any_pending && __atomic_load_n(&reg->daemon_sleeping, __ATOMIC_SEQ_CST) != 0U) {
    __atomic_fetch_add(&reg->doorbell, 1U, __ATOMIC_ACQ_REL);
    polar_futex_wake_one(&reg->doorbell);
  }
  // Wait for all submitted UEs (cache-hit UEs are already POLAR_SLOT_DONE -> 0 futex syscalls!)
  for (int i = count - 1; i >= 0; --i) {
    int u = ue_idxs[i];
    if (u < 0 || u >= POLAR_CLIENT_MAX_LOCAL_UES) continue;
    int s = g_state.ue_shm_slots[u];
    if (s < 0) continue;
    PolarShmUeSlot *slot = &reg->slots[s];
    uint32_t seq = g_state.ue_wait_seq[u];
    while (__atomic_load_n(&slot->state, __ATOMIC_ACQUIRE) != POLAR_SLOT_DONE) {
      if (__atomic_load_n(&reg->running, __ATOMIC_ACQUIRE) == 0U) return -1;
      polar_futex_wait(&slot->done_futex, seq, 5000000L);
      seq = __atomic_load_n(&slot->done_futex, __ATOMIC_ACQUIRE);
    }
    __atomic_store_n(&slot->state, POLAR_SLOT_IDLE, __ATOMIC_RELEASE);
  }
  return 0;
}

}  // extern "C"
