/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 *
 * Zero-FFT Frequency-Domain POSIX SHM v3 UE client and multi-UE group thread.
 * Kept in its own translation unit so executables/nr-ue-fd.c stays close to upstream.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "PHY/defs_nr_UE.h"
#include "PHY/INIT/nr_phy_init.h"
#include "PHY/NR_UE_TRANSPORT/nr_transport_proto_ue.h"
#include "SCHED_NR_UE/defs.h"
#include "LAYER2/NR_MAC_UE/mac_proto.h"
#include "NR_UE_PHY_INTERFACE/NR_IF_Module.h"
#include "RRC/NR_UE/rrc_proto.h"
#include "RRC/NR_UE/L2_interface_ue.h"
#include "nr_phy_common.h"
#include "executables/nr-uesoftmodem.h"
#include "executables/softmodem-common.h"
#include "executables/nr-ue-fd.h"
#include "common/utils/LOG/log.h"
#include "common/utils/actor/actor.h"
#include "common/utils/barrier/barrier.h"
#include "common/utils/threadPool/notified_fifo.h"
#include "common/utils/time_manager/time_manager.h"
#include "common/utils/system.h"
#include "common/utils/threadPool/pthread_utils.h"
#include "openair1/PHY/oai_oru_fd_shm.h"

extern void UE_dl_processing(void *arg);
extern int UE_dl_preprocessing(PHY_VARS_NR_UE *UE,
                               const UE_nr_rxtx_proc_t *proc,
                               int *tx_wait_for_dlsch,
                               nr_phy_data_t *phy_data,
                               bool *stats_printed,
                               bool *sl_stats_printed);
extern int nr_ue_slot_select(const fapi_nr_config_request_t *cfg, int nr_slot);
extern int determine_N_TA_offset(PHY_VARS_NR_UE *ue);
extern void processSlotTX(void *arg);
extern void start_process_slot_tx(void *arg);
extern void init_ue_actors(Actor_t *sync_actor, Actor_t *dl_actors, Actor_t *ul_actors);

/* ============================================================================
 * Zero-FFT Frequency-Domain SHM UE (connects directly to OAI nr-oru via /oai_oru_fd)
 * ============================================================================ */

typedef struct {
  PHY_VARS_NR_UE *UE;
  nr_ue_fd_ifdevice_t dev;
  int shm_fd;
  oai_fd_shm_header_t *shm;
  int ue_slot;
  uint64_t cur_abs_slot;
  Actor_t *dl_actors;
  Actor_t *ul_actors;
} fd_shm_ue_t;

bool nrue_fd_shm_enabled(void)
{
  const char *env = getenv("OAI_ORU_FD_SHM");
  return (env && env[0] == '1');
}

static bool fd_shm_get_slot(nr_ue_fd_ifdevice_t *dev, uint16_t *ue_slot, uint64_t *abs_slot)
{
  fd_shm_ue_t *f = (fd_shm_ue_t *)dev->priv;
  if (!f || !f->shm || f->ue_slot < 0)
    return false;
  if (!__atomic_load_n(&f->shm->chanmod_daemon_ready, __ATOMIC_ACQUIRE))
    return false;
  *ue_slot = (uint16_t)f->ue_slot;
  *abs_slot = f->cur_abs_slot;
  return true;
}

static uint16_t fd_shm_get_dl_sym_mask(nr_ue_fd_ifdevice_t *dev)
{
  fd_shm_ue_t *f = (fd_shm_ue_t *)dev->priv;
  if (!f || !f->shm || f->ue_slot < 0)
    return 0x3FFFU;
  oai_fd_shm_header_t *shm = f->shm;
  const uint64_t abs_slot = f->cur_abs_slot;
  if (__atomic_load_n(&shm->chanmod_enabled, __ATOMIC_ACQUIRE)
      && __atomic_load_n(&shm->chanmod_daemon_ready, __ATOMIC_ACQUIRE)) {
    const oai_fd_ue_meta_t *us = oai_fd_ue_meta(shm, shm, (uint32_t)f->ue_slot);
    const uint32_t u_idx = (uint32_t)(abs_slot % shm->ue_dl_slots);
    if (us->dl_abs_slot[u_idx] == abs_slot) {
      return __atomic_load_n(&us->dl_sym_mask[u_idx], __ATOMIC_ACQUIRE);
    }
    return 0U;
  }
  const uint32_t r_idx = (uint32_t)(abs_slot % shm->dl_ring_slots);
  const uint64_t *slot_abs = oai_fd_dl_slot_abs(shm, shm);
  if (slot_abs[r_idx] == abs_slot) {
    return __atomic_load_n(&oai_fd_dl_sym_mask(shm, shm)[r_idx], __ATOMIC_ACQUIRE);
  }
  return 0U;
}

static const uint64_t *fd_shm_get_dl_rb_mask(nr_ue_fd_ifdevice_t *dev, int symbol)
{
  fd_shm_ue_t *f = (fd_shm_ue_t *)dev->priv;
  oai_fd_shm_header_t *shm = f->shm;
  if (!shm || symbol < 0 || symbol >= OAI_FD_SHM_SYMS_PER_SLOT)
    return NULL;
  if (__atomic_load_n(&shm->chanmod_enabled, __ATOMIC_ACQUIRE) != 0U)
    return NULL;
  const uint64_t abs_slot = f->cur_abs_slot;
  const uint32_t r_idx = (uint32_t)(abs_slot % shm->dl_ring_slots);
  const uint64_t *slot_abs = oai_fd_dl_slot_abs(shm, shm);
  if (slot_abs[r_idx] != abs_slot)
    return NULL;
  return oai_fd_dl_rb_mask(shm, shm, r_idx, (uint32_t)symbol);
}

static bool fd_shm_read_symbol(nr_ue_fd_ifdevice_t *dev, int frame, int slot, int symbol, c16_t *const *dst)
{
  fd_shm_ue_t *f = (fd_shm_ue_t *)dev->priv;
  oai_fd_shm_header_t *shm = f->shm;
  const NR_DL_FRAME_PARMS *fp = &f->UE->frame_parms;
  if (!shm || symbol < 0 || symbol >= OAI_FD_SHM_SYMS_PER_SLOT)
    return false;

  const uint64_t abs_slot = f->cur_abs_slot;
  const oai_fd_c16_t *src = NULL;
  if (__atomic_load_n(&shm->chanmod_enabled, __ATOMIC_ACQUIRE)
      && __atomic_load_n(&shm->chanmod_daemon_ready, __ATOMIC_ACQUIRE)) {
    const oai_fd_ue_meta_t *us = oai_fd_ue_meta(shm, shm, (uint32_t)f->ue_slot);
    const uint32_t u_idx = (uint32_t)(abs_slot % shm->ue_dl_slots);
    if (us->dl_abs_slot[u_idx] == abs_slot && (us->dl_sym_mask[u_idx] & (1U << symbol))) {
      src = oai_fd_ue_dl_grid(shm, shm, (uint32_t)f->ue_slot, u_idx, (uint32_t)symbol);
    }
  } else {
    const uint32_t r_idx = (uint32_t)(abs_slot % shm->dl_ring_slots);
    const uint64_t *slot_abs = oai_fd_dl_slot_abs(shm, shm);
    const uint16_t *sym_mask = oai_fd_dl_sym_mask(shm, shm);
    if (slot_abs[r_idx] == abs_slot && (sym_mask[r_idx] & (1U << symbol))) {
      src = oai_fd_dl_grid(shm, shm, r_idx, (uint32_t)symbol);
    }
  }

  const uint32_t fft_sz = fp->ofdm_symbol_size;
  const uint32_t n_rb = shm->n_rb_dl;
  const uint32_t r_idx = (uint32_t)(abs_slot % shm->dl_ring_slots);
  const uint64_t *slot_abs = oai_fd_dl_slot_abs(shm, shm);
  memset(dst[0], 0, fft_sz * sizeof(c16_t));
  if (!src || slot_abs[r_idx] != abs_slot) {
    return true;
  }

  // Copy only active PRBs (per-PRB non-zero bitmask avoids stale data and cuts SHM read bandwidth)
  const uint64_t *rb_mask = oai_fd_dl_rb_mask(shm, shm, r_idx, (uint32_t)symbol);
  for (uint32_t w = 0; w < OAI_FD_SHM_RB_WORDS; ++w) {
    uint64_t bits = rb_mask[w];
    while (bits) {
      uint32_t b = (uint32_t)__builtin_ctzll(bits);
      bits &= bits - 1ULL;
      uint32_t rb = (w << 6) + b;
      if (rb < n_rb) {
        memcpy(dst[0] + (size_t)rb * 12U, src + (size_t)rb * 12U, 12U * sizeof(c16_t));
      }
    }
  }
  return true;
}

static void fd_shm_write_slot(nr_ue_fd_ifdevice_t *dev,
                              int hfn,
                              int frame,
                              int slot,
                              int nb_ant_tx,
                              c16_t **txdataF,
                              const bool *was_symbol_used)
{
  (void)hfn;
  (void)nb_ant_tx;
  fd_shm_ue_t *f = (fd_shm_ue_t *)dev->priv;
  oai_fd_shm_header_t *shm = f->shm;
  if (!shm || f->ue_slot < 0)
    return;

  const NR_DL_FRAME_PARMS *fp = &f->UE->frame_parms;
  const uint32_t fft_sz = fp->ofdm_symbol_size;
  const uint32_t n_rb = shm->n_rb_ul;

  const uint64_t fs_key = (uint64_t)frame * (uint64_t)fp->slots_per_frame + (uint64_t)slot;
  const uint32_t ul_idx = (uint32_t)(fs_key % shm->ul_ring_slots);
  oai_fd_ue_meta_t *us = oai_fd_ue_meta(shm, shm, (uint32_t)f->ue_slot);

  uint16_t mask = 0;
  for (int sym = 0; sym < fp->symbols_per_slot; sym++) {
    if (!was_symbol_used[sym])
      continue;
    const uint8_t *src_bytes = (const uint8_t *)&txdataF[0][sym * fft_sz];
    oai_fd_c16_t *dst = oai_fd_ue_ul_grid(shm, shm, (uint32_t)f->ue_slot, ul_idx, (uint32_t)sym);
    uint64_t rb_bits[OAI_FD_SHM_RB_WORDS] = {0};
    uint32_t active_rbs = 0;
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
        memcpy(dst + (size_t)rb * 12U, p, 48U);
        active_rbs++;
      }
    }
    if (active_rbs > 0U) {
      memcpy(us->ul_rb_mask[ul_idx][sym], rb_bits, sizeof(rb_bits));
      mask |= (uint16_t)(1U << sym);
    }
  }
  if (mask) {
    us->ul_abs_slot[ul_idx] = fs_key;
    __atomic_store_n(&us->ul_sym_mask[ul_idx], mask, __ATOMIC_RELEASE);
    us->telem.ul_tx_slots++;
  }
}

static void fd_shm_write_prach(nr_ue_fd_ifdevice_t *dev,
                               int frame,
                               int slot,
                               const c16_t *prachF,
                               int dftlen,
                               int Ncp,
                               int prach_start,
                               int repetitions)
{
  (void)Ncp;
  (void)repetitions;
  fd_shm_ue_t *f = (fd_shm_ue_t *)dev->priv;
  oai_fd_shm_header_t *shm = f->shm;
  if (!shm || f->ue_slot < 0 || !prachF || dftlen <= 0)
    return;

  const NR_DL_FRAME_PARMS *fp = &f->UE->frame_parms;
  oai_fd_ue_meta_t *us = oai_fd_ue_meta(shm, shm, (uint32_t)f->ue_slot);
  // prach_start is a time-domain sample offset; locate the actual start bin of the 139 non-zero
  // PRACH subcarriers in prachF[0..dftlen-1] (0->non-zero transition, wrapping mod dftlen).
  (void)prach_start;
  int k = -1;
  for (int i = 0; i < dftlen; i++) {
    int prev = (i == 0) ? (dftlen - 1) : (i - 1);
    if ((prachF[i].r != 0 || prachF[i].i != 0) && (prachF[prev].r == 0 && prachF[prev].i == 0)) {
      k = i;
      break;
    }
  }
  if (k < 0)
    return;
  for (int i = 0; i < OAI_FD_SHM_PRACH_LEN; i++) {
    us->prach_re[i].r = prachF[k].r;
    us->prach_re[i].i = prachF[k].i;
    if (++k == dftlen) k = 0;
  }
  us->prach_len = OAI_FD_SHM_PRACH_LEN;
  us->prach_abs_slot = (uint64_t)frame * (uint64_t)fp->slots_per_frame + (uint64_t)slot;
  __atomic_store_n(&us->prach_valid, 1U, __ATOMIC_RELEASE);
}

typedef struct {
  int num_ues;
  int shm_fd;
  oai_fd_shm_header_t *shm;
  pthread_t group_thread;
  fd_shm_ue_t ues[MAX_NUM_NR_UE_INST];
} fd_shm_group_t;

static fd_shm_group_t *g_fd_shm_group = NULL;

extern __thread bool g_pdcch_deferred_ok;

extern bool nr_ue_pdcch_gpu_submit_async(int ue_idx, PHY_VARS_NR_UE *ue, const UE_nr_rxtx_proc_t *proc, nr_phy_data_t *phy_data);
extern int nr_ue_pdcch_gpu_kick_and_wait(const int *ue_idxs, int count);
extern void nr_ue_pdcch_gpu_complete(int ue_idx, PHY_VARS_NR_UE *ue, const UE_nr_rxtx_proc_t *proc, nr_phy_data_t *phy_data);

static void *UE_fd_shm_group_thread(void *arg)
{
  fd_shm_group_t *grp = (fd_shm_group_t *)arg;
  oai_fd_shm_header_t *shm = grp->shm;
  const int num_ues = grp->num_ues;
  const NR_DL_FRAME_PARMS *fp0 = &grp->ues[0].UE->frame_parms;
  const int nb_slot_frame = fp0->slots_per_frame;
  const int rx2tx = get_nrUE_params()->ue_capability_rx2tx;
  const int num_dl_actors = get_nrUE_params()->num_dl_actors;
  const int num_ul_actors = get_nrUE_params()->num_ul_actors;

  InitSinLUT();

  nr_rxtx_thread_data_t *inline_rxMsgs = calloc(num_ues, sizeof(*inline_rxMsgs));
  AssertFatal(inline_rxMsgs != NULL, "OOM\n");
  int (*tx_wait_for_dlsch)[NR_MAX_SLOTS_PER_FRAME] = calloc(num_ues, sizeof(*tx_wait_for_dlsch));
  bool *stats_printed = calloc(num_ues, sizeof(bool));
  bool *sl_stats_printed = calloc(num_ues, sizeof(bool));
  enum stream_status_e *stream_status = calloc(num_ues, sizeof(*stream_status));
  uint64_t *ue_start_slot = calloc(num_ues, sizeof(uint64_t));

  for (int u = 0; u < num_ues; u++) {
    PHY_VARS_NR_UE *UE = grp->ues[u].UE;
    for (int i = 0; i < NUM_PROCESS_SLOT_TX_BARRIERS; i++)
      dynamic_barrier_init(&UE->process_slot_tx_barriers[i]);
    stream_status[u] = STREAM_STATUS_UNSYNC;
  }

  // Wait until nr-oru publishes at least one slot, then align to the next even-frame slot 0 (SSB)
  while (!oai_exit && __atomic_load_n(&shm->dl_pub_abs_slot, __ATOMIC_ACQUIRE) == 0) {
    uint32_t seq = __atomic_load_n(&shm->dl_futex, __ATOMIC_ACQUIRE);
    if (__atomic_load_n(&shm->dl_pub_abs_slot, __ATOMIC_ACQUIRE) > 0) break;
    oai_fd_futex_wait(&shm->dl_futex, seq, 20000000L);
  }

  uint64_t cur = __atomic_load_n(&shm->dl_pub_abs_slot, __ATOMIC_ACQUIRE);
  uint64_t next_slot = ((cur / (uint64_t)nb_slot_frame) + 1ULL) * (uint64_t)nb_slot_frame;
  if (((next_slot / (uint64_t)nb_slot_frame) % 2ULL) != 0ULL)
    next_slot += (uint64_t)nb_slot_frame;

  for (int u = 0; u < num_ues; u++) {
    PHY_VARS_NR_UE *UE = grp->ues[u].UE;
    NR_DL_FRAME_PARMS *fp = &UE->frame_parms;
    fp->Nid_cell = shm->pci;
    fp->ssb_index = 0;
    fp->half_frame_bit = 0;
    UE->symbol_offset = 2;
    UE->is_synchronized = 1;
    UE->timing_advance = 0;
    UE->N_TA_offset = determine_N_TA_offset(UE);
    // Stagger intra-process UEs by 4 frames (80 ms) on even-frame boundaries so PRACH occasions don't collide
    ue_start_slot[u] = next_slot + (uint64_t)u * 4ULL * (uint64_t)nb_slot_frame;
    LOG_A(NR_PHY, "[FD_SHM_UE] inst %d (SHM slot %d) synchronized in FD (PCI %u, start abs_slot %lu)\n",
          UE->Mod_id, grp->ues[u].ue_slot, fp->Nid_cell, (unsigned long)ue_start_slot[u]);
  }

  while (!oai_exit && __atomic_load_n(&shm->running, __ATOMIC_ACQUIRE)) {
    uint64_t pub = __atomic_load_n(&shm->dl_pub_abs_slot, __ATOMIC_ACQUIRE);
    while (pub < next_slot && !oai_exit && __atomic_load_n(&shm->running, __ATOMIC_ACQUIRE)) {
      uint32_t seq = __atomic_load_n(&shm->dl_futex, __ATOMIC_ACQUIRE);
      pub = __atomic_load_n(&shm->dl_pub_abs_slot, __ATOMIC_ACQUIRE);
      if (pub >= next_slot) break;
      oai_fd_futex_wait(&shm->dl_futex, seq, 20000000L);
      pub = __atomic_load_n(&shm->dl_pub_abs_slot, __ATOMIC_ACQUIRE);
    }
    if (oai_exit || !__atomic_load_n(&shm->running, __ATOMIC_ACQUIRE))
      break;
    if (pub > next_slot + 32) {
      for (int u = 0; u < num_ues; u++) {
        PHY_VARS_NR_UE *UE = grp->ues[u].UE;
        for (int i = 0; i < NUM_PROCESS_SLOT_TX_BARRIERS; i++)
          dynamic_barrier_reset(&UE->process_slot_tx_barriers[i]);
        memset(tx_wait_for_dlsch[u], 0, sizeof(tx_wait_for_dlsch[u]));
        stream_status[u] = STREAM_STATUS_UNSYNC;
      }
      next_slot = pub;
    }

    const uint64_t absolute_slot = next_slot++;
    // Advance process-wide OAI time manager ONCE per slot regardless of num_ues
    time_manager_iq_samples(1, nb_slot_frame * 100);

    const int slot_nr = (int)(absolute_slot % (uint64_t)nb_slot_frame);
    const uint64_t abs_frame_rx = absolute_slot / (uint64_t)nb_slot_frame;
    const uint64_t abs_slot_tx = absolute_slot + (uint64_t)rx2tx;
    const uint64_t abs_frame_tx = abs_slot_tx / (uint64_t)nb_slot_frame;

    UE_nr_rxtx_proc_t base_proc = {0};
    base_proc.nr_slot_rx = slot_nr;
    base_proc.nr_slot_tx = (int)(abs_slot_tx % (uint64_t)nb_slot_frame);
    base_proc.frame_rx = (int)(abs_frame_rx % MAX_FRAME_NUMBER);
    base_proc.frame_tx = (int)(abs_frame_tx % MAX_FRAME_NUMBER);
    base_proc.hfn_rx = (int)(abs_frame_rx / MAX_FRAME_NUMBER);
    base_proc.hfn_tx = (int)(abs_frame_tx / MAX_FRAME_NUMBER);

    if (num_dl_actors == 0 && num_ul_actors == 0 && num_ues > 1) {
      // 2-phase pipelined multi-UE fast path:
      // Pass 1: preprocess all active UEs and submit their PDCCH to GPU non-blocking
      int pdcch_sub_ues[32];
      int n_pdcch_sub = 0;
      bool ue_active[MAX_NUM_NR_UE_INST];
      bool ue_pdcch_sub[MAX_NUM_NR_UE_INST];
      for (int u = 0; u < num_ues; u++) {
        ue_active[u] = (absolute_slot >= ue_start_slot[u]);
        ue_pdcch_sub[u] = false;
        if (!ue_active[u])
          continue;
        fd_shm_ue_t *f = &grp->ues[u];
        PHY_VARS_NR_UE *UE = f->UE;
        f->cur_abs_slot = absolute_slot;

        UE_nr_rxtx_proc_t cur_proc = base_proc;
        if (UE->received_config_request) {
          cur_proc.rx_slot_type = nr_ue_slot_select(&UE->nrUE_config, cur_proc.nr_slot_rx);
          cur_proc.tx_slot_type = nr_ue_slot_select(&UE->nrUE_config, cur_proc.nr_slot_tx);
        } else {
          cur_proc.rx_slot_type = NR_DOWNLINK_SLOT;
          cur_proc.tx_slot_type = NR_DOWNLINK_SLOT;
        }
        if (cur_proc.nr_slot_rx == 0)
          nr_ue_rrc_timer_trigger(UE->Mod_id, cur_proc.hfn_rx, cur_proc.frame_rx, cur_proc.gNB_id);

        nr_rxtx_thread_data_t *rxm = &inline_rxMsgs[u];
        rxm->proc = cur_proc;
        rxm->UE = UE;
        rxm->phy_data.phy_pdcch_config.nb_search_space = 0;
        rxm->phy_data.n_dlsch_codewords = 0;
        rxm->phy_data.dlsch[0].active = false;
        rxm->phy_data.dlsch[1].active = false;
        rxm->phy_data.sl_rx_action = 0;
        for (int c = 0; c < rxm->phy_data.num_csirs; c++)
          rxm->phy_data.csirs_vars[c].active = false;
        rxm->phy_data.num_csirs = 0;
        rxm->phy_data.csiim_vars.active = false;
        if (u < 32 && n_pdcch_sub < 32) {
          rxm->proc.pdcch_defer_active = 1;
          rxm->proc.pdcch_defer_ue_idx = (uint8_t)u;
        } else {
          rxm->proc.pdcch_defer_active = 0;
        }
        g_pdcch_deferred_ok = false;
        UE_dl_preprocessing(UE, &rxm->proc, tx_wait_for_dlsch[u], &rxm->phy_data, &stats_printed[u], &sl_stats_printed[u]);
        rxm->proc.pdcch_defer_active = 0;

        if (g_pdcch_deferred_ok) {
          pdcch_sub_ues[n_pdcch_sub++] = u;
          ue_pdcch_sub[u] = true;
        }
      }

      // Single GPU doorbell + single wait for all K UEs in this process!
      bool group_ok = (n_pdcch_sub == 0) || (nr_ue_pdcch_gpu_kick_and_wait(pdcch_sub_ues, n_pdcch_sub) == 0);

      // Pass 2: complete PDCCH, run remaining DL (PBCH/PDSCH/CSI-RS), and run inline TX
      for (int u = 0; u < num_ues; u++) {
        if (!ue_active[u])
          continue;
        fd_shm_ue_t *f = &grp->ues[u];
        PHY_VARS_NR_UE *UE = f->UE;
        nr_rxtx_thread_data_t *rxm = &inline_rxMsgs[u];
        if (ue_pdcch_sub[u] && group_ok) {
          nr_ue_pdcch_gpu_complete(u, UE, &rxm->proc, &rxm->phy_data);
        }
        UE_dl_processing(rxm);

        const int slot_tx = rxm->proc.nr_slot_tx;
        nr_tx_thread_data_t inline_txMsg = {
            .proc = rxm->proc,
            .UE = UE,
            .writeBlockSize = 0,
            .next_barrier = NULL,
            .absolute_deadline_us = 0,
            .ul_actors = f->ul_actors,
        };
        processSlotTX(&inline_txMsg);
        stream_status[u] = STREAM_STATUS_SYNCED;
        tx_wait_for_dlsch[u][slot_tx] = 0;
        if ((absolute_slot % 100ULL) == 0ULL && f->ue_slot >= 0) {
          oai_fd_ue_telemetry_t *tm = &oai_fd_ue_meta(shm, shm, (uint32_t)f->ue_slot)->telem;
          NR_UE_MAC_INST_t *mac = get_mac_inst(UE->Mod_id);
          if (mac) {
            tm->crnti = (uint32_t)mac->crnti;
            tm->mac_state = (uint32_t)mac->state;
          }
          tm->ssb_rsrp_dbm = (int32_t)UE->measurements.ssb_rsrp_dBm[0];
          tm->ssb_sinr_db = (float)UE->measurements.ssb_sinr_dB[0];
          tm->dlsch_rx = (uint32_t)UE->dlsch_received[0];
          tm->dlsch_err = (uint32_t)UE->dlsch_errors[0];
          tm->dlsch_fer = (uint32_t)UE->dlsch_fer[0];
          tm->timing_advance = (int32_t)UE->timing_advance;
          struct timespec ts_now;
          clock_gettime(CLOCK_MONOTONIC, &ts_now);
          tm->last_update_ns = (uint64_t)ts_now.tv_sec * 1000000000ULL + (uint64_t)ts_now.tv_nsec;
          __atomic_fetch_add(&tm->seq, 1U, __ATOMIC_RELEASE);
        }
      }
      continue;
    }

    for (int u = 0; u < num_ues; u++) {
      if (absolute_slot < ue_start_slot[u])
        continue;
      fd_shm_ue_t *f = &grp->ues[u];
      PHY_VARS_NR_UE *UE = f->UE;
      f->cur_abs_slot = absolute_slot;

      UE_nr_rxtx_proc_t cur_proc = base_proc;
      if (UE->received_config_request) {
        cur_proc.rx_slot_type = nr_ue_slot_select(&UE->nrUE_config, cur_proc.nr_slot_rx);
        cur_proc.tx_slot_type = nr_ue_slot_select(&UE->nrUE_config, cur_proc.nr_slot_tx);
      } else {
        cur_proc.rx_slot_type = NR_DOWNLINK_SLOT;
        cur_proc.tx_slot_type = NR_DOWNLINK_SLOT;
      }

      if (cur_proc.nr_slot_rx == 0)
        nr_ue_rrc_timer_trigger(UE->Mod_id, cur_proc.hfn_rx, cur_proc.frame_rx, cur_proc.gNB_id);

      if (num_dl_actors > 0) {
        notifiedFIFO_elt_t *newRx = newNotifiedFIFO_elt(sizeof(nr_rxtx_thread_data_t), cur_proc.nr_slot_tx, NULL, UE_dl_processing);
        nr_rxtx_thread_data_t *curMsgRx = (nr_rxtx_thread_data_t *)NotifiedFifoData(newRx);
        *curMsgRx = (nr_rxtx_thread_data_t){.proc = cur_proc, .UE = UE};
        UE_dl_preprocessing(UE, &curMsgRx->proc, tx_wait_for_dlsch[u], &curMsgRx->phy_data, &stats_printed[u], &sl_stats_printed[u]);
        pushNotifiedFIFO(&f->dl_actors[cur_proc.nr_slot_rx % num_dl_actors].fifo, newRx);
      } else {
        nr_rxtx_thread_data_t *rxm = &inline_rxMsgs[u];
        rxm->proc = cur_proc;
        rxm->UE = UE;
        rxm->phy_data.phy_pdcch_config.nb_search_space = 0;
        rxm->phy_data.n_dlsch_codewords = 0;
        rxm->phy_data.dlsch[0].active = false;
        rxm->phy_data.dlsch[1].active = false;
        rxm->phy_data.sl_rx_action = 0;
        for (int c = 0; c < rxm->phy_data.num_csirs; c++)
          rxm->phy_data.csirs_vars[c].active = false;
        rxm->phy_data.num_csirs = 0;
        rxm->phy_data.csiim_vars.active = false;
        UE_dl_preprocessing(UE, &rxm->proc, tx_wait_for_dlsch[u], &rxm->phy_data, &stats_printed[u], &sl_stats_printed[u]);
        UE_dl_processing(rxm);
      }

      const int slot_tx = cur_proc.nr_slot_tx;
      if (num_dl_actors == 0 && num_ul_actors == 0) {
        nr_tx_thread_data_t inline_txMsg = {
            .proc = cur_proc,
            .UE = UE,
            .writeBlockSize = 0,
            .next_barrier = NULL,
            .absolute_deadline_us = 0,
            .ul_actors = f->ul_actors,
        };
        processSlotTX(&inline_txMsg);
      } else {
        notifiedFIFO_elt_t *newTx = newNotifiedFIFO_elt(sizeof(nr_tx_thread_data_t), 0, 0, processSlotTX);
        nr_tx_thread_data_t *curMsgTx = (nr_tx_thread_data_t *)NotifiedFifoData(newTx);
        curMsgTx->proc = cur_proc;
        curMsgTx->writeBlockSize = 0;
        curMsgTx->UE = UE;
        curMsgTx->ul_actors = f->ul_actors;
        curMsgTx->absolute_deadline_us = 0;

        const int slot_and_frame = slot_tx + cur_proc.frame_tx * nb_slot_frame;
        const uint64_t next_tx_saf = absolute_slot + (uint64_t)rx2tx + 1ULL;
        const int wait_for_prev = (stream_status[u] == STREAM_STATUS_SYNCED) ? 1 : 0;
        curMsgTx->next_barrier = &UE->process_slot_tx_barriers[next_tx_saf % NUM_PROCESS_SLOT_TX_BARRIERS];
        dynamic_barrier_update(&UE->process_slot_tx_barriers[slot_and_frame % NUM_PROCESS_SLOT_TX_BARRIERS],
                               tx_wait_for_dlsch[u][slot_tx] + wait_for_prev,
                               start_process_slot_tx,
                               newTx);
      }
      stream_status[u] = STREAM_STATUS_SYNCED;
      tx_wait_for_dlsch[u][slot_tx] = 0;
    }
  }

  for (int u = 0; u < num_ues; u++) {
    for (int i = 0; i < num_ul_actors; i++)
      shutdown_actor(&grp->ues[u].ul_actors[i]);
    for (int i = 0; i < num_dl_actors; i++)
      shutdown_actor(&grp->ues[u].dl_actors[i]);
  }
  free(inline_rxMsgs);
  free(tx_wait_for_dlsch);
  free(stats_printed);
  free(sl_stats_printed);
  free(stream_status);
  free(ue_start_slot);
  return NULL;
}

void init_NR_UE_fd_shm(PHY_VARS_NR_UE **UE_list, int num_ues)
{
  AssertFatal(num_ues >= 1 && num_ues <= MAX_NUM_NR_UE_INST, "[FD_SHM_UE] invalid num_ues %d\n", num_ues);
  int fd = shm_open(OAI_FD_SHM_NAME, O_RDWR, 0);
  AssertFatal(fd >= 0, "[FD_SHM_UE] shm_open(%s) failed: %s (is nr-oru running with OAI_ORU_FD_SHM=1?)\n",
              OAI_FD_SHM_NAME, strerror(errno));
  struct stat st_shm;
  AssertFatal(fstat(fd, &st_shm) == 0 && (size_t)st_shm.st_size >= sizeof(oai_fd_shm_header_t),
              "[FD_SHM_UE] invalid SHM size\n");
  void *ptr = mmap(NULL, (size_t)st_shm.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  AssertFatal(ptr != MAP_FAILED, "[FD_SHM_UE] mmap failed: %s\n", strerror(errno));
  oai_fd_shm_header_t *shm = (oai_fd_shm_header_t *)ptr;
  AssertFatal(shm->magic == OAI_FD_SHM_MAGIC && shm->version == OAI_FD_SHM_VERSION && shm->total_size == (uint64_t)st_shm.st_size,
              "[FD_SHM_UE] invalid SHM header (got v%u, expected v%u)\n", shm->version, OAI_FD_SHM_VERSION);

  fd_shm_group_t *grp = calloc(1, sizeof(*grp));
  AssertFatal(grp != NULL, "OOM\n");
  grp->num_ues = num_ues;
  grp->shm_fd = fd;
  grp->shm = shm;

  const uint32_t my_pid = (uint32_t)getpid();
  const char *cm_env = getenv("OAI_FD_CHAN_MODEL");
  const char *snr_env = getenv("OAI_FD_SNR_DB");
  const char *pl_env = getenv("OAI_FD_PATHLOSS_DB");
  const char *ds_env = getenv("OAI_FD_DS_NS");
  const char *dop_env = getenv("OAI_FD_DOPPLER_HZ");
  const char *mix_env = getenv("OAI_FD_CHAN_MIX");
  const char *ul_mix_env = getenv("OAI_FD_UL_CHAN_MIX");
  const char *ul_cm_env = getenv("OAI_FD_UL_CHAN_MODEL");
  const char *ul_snr_env = getenv("OAI_FD_UL_SNR_DB");
  const char *ul_pl_env = getenv("OAI_FD_UL_PATHLOSS_DB");
  const char *ul_ta_env = getenv("OAI_FD_UL_TA_NS");
  const char *ul_cfo_env = getenv("OAI_FD_UL_CFO_HZ");
  const bool chan_mix = (mix_env && mix_env[0] == '1');
  const bool ul_chan_mix = chan_mix && (!ul_mix_env || ul_mix_env[0] != '0');
  const int num_dl_actors = get_nrUE_params()->num_dl_actors;
  const int num_ul_actors = get_nrUE_params()->num_ul_actors;

  for (int u = 0; u < num_ues; u++) {
    PHY_VARS_NR_UE *UE = UE_list[u];
    int slot = -1;
    for (uint32_t i = 0; i < shm->max_ues; i++) {
      oai_fd_ue_meta_t *um = oai_fd_ue_meta(shm, shm, i);
      oai_shm_reap_if_dead(&um->state, OAI_FD_UE_ACTIVE, OAI_FD_UE_FREE, um->pid);
      uint32_t expected = OAI_FD_UE_FREE;
      if (__atomic_compare_exchange_n(&um->state, &expected, OAI_FD_UE_ACTIVE, false,
                                      __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        um->pid = my_pid;
        um->prach_valid = 0;
        memset(&um->chan, 0, sizeof(um->chan));
        memset(&um->telem, 0, sizeof(um->telem));
        snprintf(um->telem.imsi, sizeof(um->telem.imsi), "ue-%u", i);
        for (uint32_t s = 0; s < shm->ul_ring_slots; s++)
          um->ul_sym_mask[s] = 0;
        if (chan_mix) {
          um->chan.chan_model = (uint32_t)((i % 4) + 1);
          um->chan.snr_db = (float)(18 + (i % 10));
          um->chan.pathloss_db = (float)((i % 3) * 2);
          um->chan.delay_spread_ns = (float)(30 + (i % 4) * 50);
          um->chan.doppler_hz = (float)(5 + (i % 5) * 10);
          if (ul_chan_mix) {
            // TDD reciprocity: match DL multipath model, pathloss, and SNR on UL
            um->chan.ul_chan_model = um->chan.chan_model;
            um->chan.ul_snr_db = um->chan.snr_db;
            um->chan.ul_pathloss_db = um->chan.pathloss_db;
          }
        } else {
          um->chan.chan_model = cm_env ? (uint32_t)atoi(cm_env) : OAI_FD_CHAN_NONE;
          um->chan.snr_db = snr_env ? (float)atof(snr_env) : 30.0f;
          um->chan.pathloss_db = pl_env ? (float)atof(pl_env) : 0.0f;
          um->chan.delay_spread_ns = ds_env ? (float)atof(ds_env) : 30.0f;
          um->chan.doppler_hz = dop_env ? (float)atof(dop_env) : 5.0f;
        }
        if (ul_cm_env) um->chan.ul_chan_model = (uint32_t)atoi(ul_cm_env);
        if (ul_snr_env) um->chan.ul_snr_db = (float)atof(ul_snr_env);
        if (ul_pl_env) um->chan.ul_pathloss_db = (float)atof(ul_pl_env);
        if (ul_ta_env) um->chan.ul_timing_offset_ns = (float)atof(ul_ta_env);
        if (ul_cfo_env) um->chan.ul_cfo_hz = (float)atof(ul_cfo_env);
        um->chan.rng_seed = 0x9E3779B9U ^ (i + 1U) * 2654435761U;
        slot = (int)i;
        break;
      }
    }
    AssertFatal(slot >= 0, "[FD_SHM_UE] no free UE slots in %s (max %d)\n", OAI_FD_SHM_NAME, OAI_FD_SHM_MAX_UES);

    fd_shm_ue_t *f = &grp->ues[u];
    f->UE = UE;
    f->shm_fd = fd;
    f->shm = shm;
    f->ue_slot = slot;
    f->dl_actors = calloc(num_dl_actors > 0 ? num_dl_actors : 1, sizeof(*f->dl_actors));
    f->ul_actors = calloc(num_ul_actors > 0 ? num_ul_actors : 1, sizeof(*f->ul_actors));
    init_ue_actors(NULL, f->dl_actors, f->ul_actors);
    f->dev = (nr_ue_fd_ifdevice_t){
        .read_symbol = fd_shm_read_symbol,
        .write_slot = fd_shm_write_slot,
        .write_prach = fd_shm_write_prach,
        .get_fd_shm_slot = fd_shm_get_slot,
        .get_fd_shm_dl_sym_mask = fd_shm_get_dl_sym_mask,
        .get_fd_shm_dl_rb_mask = fd_shm_get_dl_rb_mask,
        .priv = f,
    };
    UE->fd_ifdevice = &f->dev;

    /* SHM v3 telemetry replaces per-UE nrL1_UE_stats-*.log threads in FD-SHM mode */
  }

  g_fd_shm_group = grp;
  threadCreate(&grp->group_thread, UE_fd_shm_group_thread, grp, "UEfdshm_grp", -1, OAI_PRIORITY_RT_MAX);
}

void term_NR_UE_fd_shm(PHY_VARS_NR_UE **UE_list, int num_ues)
{
  fd_shm_group_t *grp = g_fd_shm_group;
  if (!grp)
    return;
  if (grp->group_thread) {
    pthread_join(grp->group_thread, NULL);
    grp->group_thread = 0;
  }
  for (int u = 0; u < num_ues && u < grp->num_ues; u++) {
    PHY_VARS_NR_UE *UE = UE_list[u];
    if (UE && !IS_SOFTMODEM_NOSTATS && UE->stat_thread) {
      pthread_join(UE->stat_thread, NULL);
      UE->stat_thread = 0;
    }
    fd_shm_ue_t *f = &grp->ues[u];
    if (grp->shm && f->ue_slot >= 0) {
      oai_fd_ue_meta_t *um = oai_fd_ue_meta(grp->shm, grp->shm, (uint32_t)f->ue_slot);
      um->pid = 0;
      __atomic_store_n(&um->state, OAI_FD_UE_FREE, __ATOMIC_RELEASE);
    }
    if (UE)
      UE->fd_ifdevice = NULL;
    free(f->dl_actors);
    free(f->ul_actors);
  }
  if (grp->shm)
    munmap(grp->shm, (size_t)grp->shm->total_size);
  if (grp->shm_fd >= 0)
    close(grp->shm_fd);
  free(grp);
  g_fd_shm_group = NULL;
}
