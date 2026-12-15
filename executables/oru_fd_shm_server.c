/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 *
 * O-RU side of the zero-FFT frequency-domain POSIX SHM v3 bridge (OAI_ORU_FD_SHM=1).
 * Kept in its own translation unit so executables/nr-oru.c has only minimal hook calls.
 */
#define _GNU_SOURCE
#include "executables/oru_fd_shm_server.h"
#include "openair1/PHY/oai_oru_fd_shm.h"
#include "common/utils/LOG/log.h"
#include "common/utils/assertions.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static int g_fd_shm_mode = -1;
static int g_fd_shm_fd = -1;
static oai_fd_shm_header_t *g_fd_shm = NULL;

static inline int16_t fd_sat16(int32_t v)
{
  if (v > 32767) return 32767;
  if (v < -32768) return -32768;
  return (int16_t)v;
}

bool oru_fd_shm_enabled(void)
{
  if (g_fd_shm_mode < 0) {
    const char *env = getenv("OAI_ORU_FD_SHM");
    g_fd_shm_mode = (env && env[0] == '1') ? 1 : 0;
  }
  return g_fd_shm_mode == 1;
}

void oru_fd_shm_server_init(const NR_DL_FRAME_PARMS *fp, int prach_msg1_freq)
{
  const uint32_t n_sc_dl = fp->N_RB_DL * NR_NB_SC_PER_RB;
  const uint32_t n_sc_ul = fp->N_RB_UL * NR_NB_SC_PER_RB;
  const uint32_t max_sc = (n_sc_dl > n_sc_ul) ? n_sc_dl : n_sc_ul;
  const char *max_ues_env = getenv("OAI_FD_MAX_UES");
  uint32_t max_ues = (max_ues_env && atoi(max_ues_env) > 0) ? (uint32_t)atoi(max_ues_env) : OAI_FD_SHM_DEFAULT_MAX_UES;
  if (max_ues > OAI_FD_SHM_MAX_UES) max_ues = OAI_FD_SHM_MAX_UES;

  oai_fd_shm_header_t tmp_hdr;
  memset(&tmp_hdr, 0, sizeof(tmp_hdr));
  const uint64_t total_size = oai_fd_shm_compute_layout(&tmp_hdr, max_sc, max_ues);

  shm_unlink(OAI_FD_SHM_NAME);
  g_fd_shm_fd = shm_open(OAI_FD_SHM_NAME, O_CREAT | O_RDWR, 0666);
  AssertFatal(g_fd_shm_fd >= 0, "[ORU_FD_SHM] shm_open(%s) failed: %s\n", OAI_FD_SHM_NAME, strerror(errno));
  AssertFatal(ftruncate(g_fd_shm_fd, (off_t)total_size) == 0,
              "[ORU_FD_SHM] ftruncate(%lu) failed: %s\n",
              (unsigned long)total_size,
              strerror(errno));
  fchmod(g_fd_shm_fd, 0666);

  void *ptr = mmap(NULL, (size_t)total_size, PROT_READ | PROT_WRITE, MAP_SHARED, g_fd_shm_fd, 0);
  AssertFatal(ptr != MAP_FAILED, "[ORU_FD_SHM] mmap failed: %s\n", strerror(errno));
  memset(ptr, 0, (size_t)total_size);

  g_fd_shm = (oai_fd_shm_header_t *)ptr;
  *g_fd_shm = tmp_hdr;
  g_fd_shm->magic = OAI_FD_SHM_MAGIC;
  g_fd_shm->version = OAI_FD_SHM_VERSION;
  g_fd_shm->epoch = 1;
  g_fd_shm->n_rb_dl = fp->N_RB_DL;
  g_fd_shm->n_rb_ul = fp->N_RB_UL;
  g_fd_shm->n_sc_dl = n_sc_dl;
  g_fd_shm->n_sc_ul = n_sc_ul;
  g_fd_shm->ofdm_symbol_size = fp->ofdm_symbol_size;
  g_fd_shm->first_carrier_offset = fp->first_carrier_offset;
  g_fd_shm->slots_per_frame = fp->slots_per_frame;
  g_fd_shm->symbols_per_slot = fp->symbols_per_slot;
  g_fd_shm->prach_msg1_start = (uint32_t)prach_msg1_freq;

  const char *pci_env = getenv("OAI_FD_PCI");
  g_fd_shm->pci = (pci_env && atoi(pci_env) >= 0) ? (uint32_t)atoi(pci_env) : 1U;
  const char *cm = getenv("OAI_FD_CHANMOD");
  g_fd_shm->chanmod_enabled = (cm && cm[0] == '1') ? 1U : 0U;
  __atomic_store_n(&g_fd_shm->running, 1U, __ATOMIC_RELEASE);

  LOG_I(PHY,
        "[ORU_FD_SHM] Ready on %s (v%u, %.1f MiB, N_RB=%u/%u, n_sc=%u stride=%u, max_ues=%u, pci=%u, chanmod=%u)\n",
        OAI_FD_SHM_NAME,
        g_fd_shm->version,
        (double)total_size / (1024.0 * 1024.0),
        g_fd_shm->n_rb_dl,
        g_fd_shm->n_rb_ul,
        g_fd_shm->n_sc_dl,
        g_fd_shm->sc_stride,
        g_fd_shm->max_ues,
        g_fd_shm->pci,
        g_fd_shm->chanmod_enabled);
}

void oru_fd_shm_server_shutdown(void)
{
  if (g_fd_shm) {
    const uint64_t total_size = g_fd_shm->total_size;
    __atomic_store_n(&g_fd_shm->running, 0U, __ATOMIC_RELEASE);
    __atomic_fetch_add(&g_fd_shm->dl_futex, 1U, __ATOMIC_ACQ_REL);
    oai_fd_futex_wake_all(&g_fd_shm->dl_futex);
    munmap(g_fd_shm, (size_t)total_size);
    g_fd_shm = NULL;
  }
  if (g_fd_shm_fd >= 0) {
    close(g_fd_shm_fd);
    g_fd_shm_fd = -1;
  }
  shm_unlink(OAI_FD_SHM_NAME);
}

void oru_fd_shm_write_dl_symbol(uint64_t abs_slot, int symbol, const c16_t *tx_data_f)
{
  if (!g_fd_shm) return;
  const uint32_t ring_idx = (uint32_t)(abs_slot % g_fd_shm->dl_ring_slots);
  const uint32_t n_rb = g_fd_shm->n_rb_dl;
  uint64_t *slot_abs = oai_fd_dl_slot_abs(g_fd_shm, g_fd_shm);
  uint16_t *sym_mask = oai_fd_dl_sym_mask(g_fd_shm, g_fd_shm);

  if (slot_abs[ring_idx] != abs_slot) {
    __atomic_store_n(&sym_mask[ring_idx], 0U, __ATOMIC_RELEASE);
    memset(oai_fd_dl_rb_mask(g_fd_shm, g_fd_shm, ring_idx, 0),
           0,
           (size_t)OAI_FD_SHM_SYMS_PER_SLOT * OAI_FD_SHM_RB_WORDS * sizeof(uint64_t));
    slot_abs[ring_idx] = abs_slot;
  }

  uint64_t rb_bits[OAI_FD_SHM_RB_WORDS] = {0};
  uint32_t active_rbs = 0;
  oai_fd_c16_t *dst_sym = oai_fd_dl_grid(g_fd_shm, g_fd_shm, ring_idx, (uint32_t)symbol);
  const uint8_t *src_bytes = (const uint8_t *)tx_data_f;
  for (uint32_t rb = 0; rb < n_rb; ++rb) {
    const uint8_t *p = src_bytes + (size_t)rb * 48U;
    uint64_t w0, w1, w2, w3, w4, w5;
    memcpy(&w0, p, 8);
    memcpy(&w1, p + 8, 8);
    memcpy(&w2, p + 16, 8);
    memcpy(&w3, p + 24, 8);
    memcpy(&w4, p + 32, 8);
    memcpy(&w5, p + 40, 8);
    if ((w0 | w1 | w2 | w3 | w4 | w5) != 0ULL) {
      rb_bits[rb >> 6] |= (1ULL << (rb & 63U));
      memcpy(dst_sym + (size_t)rb * 12U, p, 48U);
      active_rbs++;
    }
  }
  if (active_rbs == 0U) {
    return;
  }
  memcpy(oai_fd_dl_rb_mask(g_fd_shm, g_fd_shm, ring_idx, (uint32_t)symbol), rb_bits, sizeof(rb_bits));
  __atomic_fetch_or(&sym_mask[ring_idx], (uint16_t)(1U << symbol), __ATOMIC_RELEASE);
}

void oru_fd_shm_publish_dl_slot(uint64_t abs_slot)
{
  if (!g_fd_shm) return;
  __atomic_store_n(&g_fd_shm->dl_raw_abs_slot, abs_slot, __ATOMIC_RELEASE);
  if (__atomic_load_n(&g_fd_shm->chanmod_enabled, __ATOMIC_ACQUIRE)
      && __atomic_load_n(&g_fd_shm->chanmod_daemon_ready, __ATOMIC_ACQUIRE)) {
    __atomic_fetch_add(&g_fd_shm->chanmod_doorbell, 1U, __ATOMIC_ACQ_REL);
    if (__atomic_load_n(&g_fd_shm->chanmod_sleeping, __ATOMIC_SEQ_CST))
      oai_fd_futex_wake_one(&g_fd_shm->chanmod_doorbell);
  } else {
    __atomic_store_n(&g_fd_shm->dl_pub_abs_slot, abs_slot, __ATOMIC_RELEASE);
    __atomic_fetch_add(&g_fd_shm->dl_futex, 1U, __ATOMIC_ACQ_REL);
    oai_fd_futex_wake_all(&g_fd_shm->dl_futex);
  }
}

void oru_fd_shm_read_prach(uint64_t fs_key, int nb_rx, int prach_len, c16_t rxdataF[][prach_len])
{
  if (!g_fd_shm) return;
  const uint32_t max_ues = g_fd_shm->max_ues;
  for (uint32_t u = 0; u < max_ues; u++) {
    oai_fd_ue_meta_t *us = oai_fd_ue_meta(g_fd_shm, g_fd_shm, u);
    if (__atomic_load_n(&us->state, __ATOMIC_ACQUIRE) != OAI_FD_UE_ACTIVE)
      continue;
    if (__atomic_load_n(&us->prach_valid, __ATOMIC_ACQUIRE) && us->prach_abs_slot == fs_key) {
      for (uint32_t k = 0; k < OAI_FD_SHM_PRACH_LEN && (int)k < prach_len; k++) {
        rxdataF[0][k].r = fd_sat16((int32_t)rxdataF[0][k].r + (int32_t)us->prach_re[k].r);
        rxdataF[0][k].i = fd_sat16((int32_t)rxdataF[0][k].i + (int32_t)us->prach_re[k].i);
      }
    }
  }
  for (int aarx = 1; aarx < nb_rx; aarx++) {
    memcpy(rxdataF[aarx], rxdataF[0], (size_t)OAI_FD_SHM_PRACH_LEN * sizeof(c16_t));
  }
}

void oru_fd_shm_read_ul_symbol(uint64_t fs_key, int symbol, int nb_rx, int n_sc_stride, const bool *used, c16_t *ant_fft)
{
  if (!g_fd_shm) return;
  const uint32_t ul_idx = (uint32_t)(fs_key % g_fd_shm->ul_ring_slots);
  const uint32_t n_sc = g_fd_shm->n_sc_ul;
  const uint16_t sym_bit = (uint16_t)(1U << symbol);
  c16_t *out = &ant_fft[0];
  uint64_t *comb_abs = oai_fd_ul_comb_abs(g_fd_shm, g_fd_shm);

  bool gpu_ul_ok = false;
  if (__atomic_load_n(&g_fd_shm->ul_chanmod_ready, __ATOMIC_ACQUIRE)) {
    if (__atomic_load_n(&comb_abs[ul_idx], __ATOMIC_ACQUIRE) != fs_key) {
      __atomic_store_n(&g_fd_shm->ul_chanmod_req_slot, fs_key, __ATOMIC_RELEASE);
      __atomic_fetch_add(&g_fd_shm->ul_chanmod_doorbell, 1U, __ATOMIC_ACQ_REL);
      if (__atomic_load_n(&g_fd_shm->ul_chanmod_sleeping, __ATOMIC_SEQ_CST))
        oai_fd_futex_wake_one(&g_fd_shm->ul_chanmod_doorbell);
      struct timespec tw0, tw1;
      clock_gettime(CLOCK_MONOTONIC, &tw0);
      while (__atomic_load_n(&g_fd_shm->ul_chanmod_done_slot, __ATOMIC_ACQUIRE) != fs_key) {
        clock_gettime(CLOCK_MONOTONIC, &tw1);
        long el_ns = (tw1.tv_sec - tw0.tv_sec) * 1000000000L + (tw1.tv_nsec - tw0.tv_nsec);
        if (el_ns > 250000L)
          break;
      }
    }
    if (__atomic_load_n(&comb_abs[ul_idx], __ATOMIC_ACQUIRE) == fs_key) {
      memcpy(out, oai_fd_ul_comb_grid(g_fd_shm, g_fd_shm, ul_idx, (uint32_t)symbol), (size_t)n_sc * sizeof(c16_t));
      gpu_ul_ok = true;
    }
  }
  if (!gpu_ul_ok) {
    memset(out, 0, (size_t)n_sc * sizeof(c16_t));
    const uint32_t max_ues = g_fd_shm->max_ues;
    for (uint32_t u = 0; u < max_ues; u++) {
      oai_fd_ue_meta_t *us = oai_fd_ue_meta(g_fd_shm, g_fd_shm, u);
      if (__atomic_load_n(&us->state, __ATOMIC_ACQUIRE) != OAI_FD_UE_ACTIVE)
        continue;
      if (us->ul_abs_slot[ul_idx] != fs_key)
        continue;
      if ((__atomic_load_n(&us->ul_sym_mask[ul_idx], __ATOMIC_ACQUIRE) & sym_bit) == 0)
        continue;
      const oai_fd_c16_t *src = oai_fd_ue_ul_grid(g_fd_shm, g_fd_shm, u, ul_idx, (uint32_t)symbol);
      const uint32_t n_rb = g_fd_shm->n_rb_ul;
      const uint64_t *rb_mask = us->ul_rb_mask[ul_idx][symbol];
      for (uint32_t w = 0; w < OAI_FD_SHM_RB_WORDS; ++w) {
        uint64_t bits = rb_mask[w];
        while (bits) {
          uint32_t b = (uint32_t)__builtin_ctzll(bits);
          bits &= bits - 1ULL;
          uint32_t rb = (w << 6) + b;
          if (rb >= n_rb) continue;
          uint32_t k0 = rb * 12U;
          for (uint32_t k = k0; k < k0 + 12U; k++) {
            out[k].r = fd_sat16((int32_t)out[k].r + (int32_t)src[k].r);
            out[k].i = fd_sat16((int32_t)out[k].i + (int32_t)src[k].i);
          }
        }
      }
    }
  }
  for (int a = 1; a < nb_rx; a++) {
    if (used[a])
      memcpy(&ant_fft[a * n_sc_stride], out, (size_t)n_sc * sizeof(c16_t));
  }
}
