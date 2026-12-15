/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 *
 * Zero-FFT Frequency-Domain POSIX SHM v3 bridge between OAI nr-oru, oai_gpu_daemon,
 * and N x nr-uesoftmodem (FD-UE).
 *
 * Layout: Fixed header (oai_fd_shm_header_t) + dynamically sized, 64-byte-aligned
 * tables/grids computed at startup from (n_sc, max_ues, ring depths).
 */
#ifndef OAI_ORU_FD_SHM_H
#define OAI_ORU_FD_SHM_H

#include <stddef.h>
#include <stdint.h>
#include "oai_shm_common.h"

#ifdef __CUDACC__
#define OAI_FD_HD __host__ __device__
#else
#define OAI_FD_HD
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define OAI_FD_SHM_NAME          "/oai_oru_fd"
#define OAI_FD_SHM_MAGIC         0x4F414946U /* "OAIF" */
#define OAI_FD_SHM_VERSION       3U

#define OAI_FD_SHM_DEFAULT_MAX_UES 1280U
#define OAI_FD_SHM_MAX_UES         1280U /* Upper bound for stack/static scratch arrays */
#define OAI_FD_SHM_DL_RING_SLOTS   64U  /* 32 ms at 30 kHz SCS */
#define OAI_FD_SHM_UE_DL_SLOTS     8U   /* 4 ms per-UE faded DL ring */
#define OAI_FD_SHM_UL_RING_SLOTS   8U   /* 4 ms per-UE UL ring */
#define OAI_FD_SHM_SYMS_PER_SLOT   14U
#define OAI_FD_SHM_RB_WORDS        5U   /* 320 bits >= 275 PRBs */
#define OAI_FD_SHM_PRACH_LEN       139U /* Short PRACH format B4 */

#define OAI_FD_UE_FREE           0U
#define OAI_FD_UE_ACTIVE         1U

#define OAI_FD_CHAN_NONE          0U
#define OAI_FD_CHAN_AWGN          1U
#define OAI_FD_CHAN_TDL_A         2U
#define OAI_FD_CHAN_TDL_B         3U
#define OAI_FD_CHAN_TDL_C         4U

typedef struct {
  int16_t r;
  int16_t i;
} oai_fd_c16_t;

typedef struct {
  /* Per-UE channel configuration (live-updatable by coordinator; read every slot by GPU daemon) */
  uint32_t chan_model;        /* DL OAI_FD_CHAN_* */
  float snr_db;               /* DL target SNR in dB */
  float pathloss_db;          /* DL pathloss in dB (0 = unity gain) */
  float delay_spread_ns;      /* RMS delay spread in ns */
  float doppler_hz;           /* max Doppler shift in Hz */
  uint32_t rng_seed;          /* deterministic per-UE seed */
  /* UL channel emulation & live control fields */
  uint32_t ul_chan_model;     /* UL OAI_FD_CHAN_* (0 = ideal unity gain) */
  float ul_snr_db;            /* UL AWGN SNR in dB (<= 0 disables extra UL noise) */
  float ul_pathloss_db;       /* UL pathloss in dB (0 = unity gain) */
  float ul_timing_offset_ns;  /* Fractional UL timing offset in ns */
  float ul_cfo_hz;            /* UL carrier frequency offset in Hz */
  uint32_t dl_sleep;          /* 1 = DRX/idle sleep (skip GPU DL chanmod) */
  uint32_t cfg_seq;           /* Monotonic version bumped on live updates */
  uint32_t reserved[3];
} oai_fd_chan_cfg_t;

typedef struct {
  /* Per-UE live telemetry (written by nr_ue_fd_shm every ~50 ms; read by coordinator/UI) */
  uint32_t seq;
  uint32_t crnti;
  uint32_t mac_state;
  int32_t  ssb_rsrp_dbm;
  float    ssb_sinr_db;
  uint32_t dlsch_rx;
  uint32_t dlsch_err;
  uint32_t dlsch_fer;
  int32_t  timing_advance;
  uint32_t ul_tx_slots;
  uint64_t last_update_ns;
  char     imsi[16];
} oai_fd_ue_telemetry_t;

typedef struct {
  /* GPU daemon aggregate telemetry (written every ~1s by oai_gpu_daemon) */
  uint32_t active_ues;
  float    chanmod_dl_gpu_us;
  float    chanmod_dl_tot_us;
  float    chanmod_ul_gpu_us;
  float    pdcch_gpu_us;
  float    pdcch_avg_ues;
  uint32_t pdcch_batches_sec;
  float    ldpc_avg_us;
  uint32_t ldpc_cbs_sec;
  uint32_t pad0;
  uint64_t last_update_ns;
} oai_fd_daemon_telemetry_t;

typedef struct {
  /* Compact per-UE metadata (separated from bulk IQ grids for cache locality & ABI stability) */
  uint32_t state;
  uint32_t pid;
  oai_fd_chan_cfg_t chan;
  oai_fd_ue_telemetry_t telem;

  uint64_t dl_abs_slot[OAI_FD_SHM_UE_DL_SLOTS];
  uint16_t dl_sym_mask[OAI_FD_SHM_UE_DL_SLOTS];
  uint64_t ul_abs_slot[OAI_FD_SHM_UL_RING_SLOTS];
  uint16_t ul_sym_mask[OAI_FD_SHM_UL_RING_SLOTS];
  uint64_t ul_rb_mask[OAI_FD_SHM_UL_RING_SLOTS][OAI_FD_SHM_SYMS_PER_SLOT][OAI_FD_SHM_RB_WORDS];

  uint64_t prach_abs_slot;
  uint32_t prach_len;
  uint32_t prach_valid;
  oai_fd_c16_t prach_re[OAI_FD_SHM_PRACH_LEN];
  uint32_t pad_end;
} oai_fd_ue_meta_t;

typedef struct {
  uint32_t magic;
  uint32_t version;
  uint32_t running;
  uint32_t epoch;
  uint64_t total_size;

  /* Cell geometry & dynamic capacities */
  uint32_t n_rb_dl;
  uint32_t n_rb_ul;
  uint32_t n_sc_dl;
  uint32_t n_sc_ul;
  uint32_t sc_stride;             /* 16-byte aligned >= max(n_sc_dl, n_sc_ul) */
  uint32_t ofdm_symbol_size;
  uint32_t first_carrier_offset;
  uint32_t slots_per_frame;
  uint32_t symbols_per_slot;
  uint32_t prach_msg1_start;
  uint32_t pci;
  uint32_t max_ues;
  uint32_t dl_ring_slots;
  uint32_t ue_dl_slots;
  uint32_t ul_ring_slots;
  uint32_t pad_cfg;

  /* Dynamic byte offsets from start of SHM region */
  uint64_t off_dl_slot_abs;       /* uint64_t[dl_ring_slots] */
  uint64_t off_dl_sym_mask;       /* uint16_t[dl_ring_slots] */
  uint64_t off_dl_rb_mask;        /* uint64_t[dl_ring_slots][14][OAI_FD_SHM_RB_WORDS] */
  uint64_t off_dl_grid;           /* oai_fd_c16_t[dl_ring_slots][14][sc_stride] */
  uint64_t off_ul_comb_abs;       /* uint64_t[ul_ring_slots] */
  uint64_t off_ul_comb_grid;      /* oai_fd_c16_t[ul_ring_slots][14][sc_stride] */
  uint64_t off_ue_meta;           /* oai_fd_ue_meta_t[max_ues] */
  uint64_t off_ue_dl_grids;       /* oai_fd_c16_t[max_ues][ue_dl_slots][14][sc_stride] */
  uint64_t off_ue_ul_grids;       /* oai_fd_c16_t[max_ues][ul_ring_slots][14][sc_stride] */

  /* DL publication & futex pacing */
  uint64_t dl_raw_abs_slot;
  uint64_t dl_pub_abs_slot;
  uint32_t dl_futex;
  uint32_t pad0;

  /* GPU DL channel emulation handoff */
  uint32_t chanmod_enabled;
  uint32_t chanmod_daemon_ready;
  uint32_t chanmod_doorbell;
  uint32_t chanmod_sleeping;
  uint64_t chanmod_batches;
  uint64_t chanmod_last_ns;

  /* GPU UL channel emulation + combiner handoff */
  uint32_t ul_chanmod_ready;
  uint32_t ul_chanmod_doorbell;
  uint32_t ul_chanmod_sleeping;
  uint32_t ul_chanmod_pad;
  uint64_t ul_chanmod_req_slot;
  uint64_t ul_chanmod_done_slot;

  /* Live GPU daemon telemetry */
  oai_fd_daemon_telemetry_t daemon_telem;
} oai_fd_shm_header_t;

/* Compute dynamic layout offsets & total byte size for (sc_stride, max_ues) */
static inline uint64_t oai_fd_shm_compute_layout(oai_fd_shm_header_t *hdr, uint32_t n_sc, uint32_t max_ues)
{
  const uint32_t stride = (uint32_t)oai_shm_align_up((uint64_t)n_sc, 16ULL);
  hdr->sc_stride = stride;
  hdr->max_ues = max_ues;
  hdr->dl_ring_slots = OAI_FD_SHM_DL_RING_SLOTS;
  hdr->ue_dl_slots = OAI_FD_SHM_UE_DL_SLOTS;
  hdr->ul_ring_slots = OAI_FD_SHM_UL_RING_SLOTS;

  uint64_t off = oai_shm_align_up(sizeof(oai_fd_shm_header_t), 64ULL);
  hdr->off_dl_slot_abs = off;
  off = oai_shm_align_up(off + (uint64_t)hdr->dl_ring_slots * sizeof(uint64_t), 64ULL);
  hdr->off_dl_sym_mask = off;
  off = oai_shm_align_up(off + (uint64_t)hdr->dl_ring_slots * sizeof(uint16_t), 64ULL);
  hdr->off_dl_rb_mask = off;
  off = oai_shm_align_up(off + (uint64_t)hdr->dl_ring_slots * OAI_FD_SHM_SYMS_PER_SLOT * OAI_FD_SHM_RB_WORDS * sizeof(uint64_t), 64ULL);
  hdr->off_dl_grid = off;
  off = oai_shm_align_up(off + (uint64_t)hdr->dl_ring_slots * OAI_FD_SHM_SYMS_PER_SLOT * stride * sizeof(oai_fd_c16_t), 64ULL);
  hdr->off_ul_comb_abs = off;
  off = oai_shm_align_up(off + (uint64_t)hdr->ul_ring_slots * sizeof(uint64_t), 64ULL);
  hdr->off_ul_comb_grid = off;
  off = oai_shm_align_up(off + (uint64_t)hdr->ul_ring_slots * OAI_FD_SHM_SYMS_PER_SLOT * stride * sizeof(oai_fd_c16_t), 64ULL);
  hdr->off_ue_meta = off;
  off = oai_shm_align_up(off + (uint64_t)max_ues * sizeof(oai_fd_ue_meta_t), 64ULL);
  hdr->off_ue_dl_grids = off;
  off = oai_shm_align_up(off + (uint64_t)max_ues * hdr->ue_dl_slots * OAI_FD_SHM_SYMS_PER_SLOT * stride * sizeof(oai_fd_c16_t), 64ULL);
  hdr->off_ue_ul_grids = off;
  off = oai_shm_align_up(off + (uint64_t)max_ues * hdr->ul_ring_slots * OAI_FD_SHM_SYMS_PER_SLOT * stride * sizeof(oai_fd_c16_t), 64ULL);
  hdr->total_size = off;
  return off;
}

/* Zero-overhead host/device pointer accessors */
OAI_FD_HD static inline uint64_t *oai_fd_dl_slot_abs(void *base, const oai_fd_shm_header_t *h)
{
  return (uint64_t *)((uint8_t *)base + h->off_dl_slot_abs);
}
OAI_FD_HD static inline uint16_t *oai_fd_dl_sym_mask(void *base, const oai_fd_shm_header_t *h)
{
  return (uint16_t *)((uint8_t *)base + h->off_dl_sym_mask);
}
OAI_FD_HD static inline uint64_t *oai_fd_dl_rb_mask(void *base, const oai_fd_shm_header_t *h, uint32_t r_idx, uint32_t sym)
{
  return (uint64_t *)((uint8_t *)base + h->off_dl_rb_mask)
         + ((size_t)r_idx * OAI_FD_SHM_SYMS_PER_SLOT + sym) * OAI_FD_SHM_RB_WORDS;
}
OAI_FD_HD static inline oai_fd_c16_t *oai_fd_dl_grid(void *base, const oai_fd_shm_header_t *h, uint32_t r_idx, uint32_t sym)
{
  return (oai_fd_c16_t *)((uint8_t *)base + h->off_dl_grid)
         + ((size_t)r_idx * OAI_FD_SHM_SYMS_PER_SLOT + sym) * h->sc_stride;
}
OAI_FD_HD static inline uint64_t *oai_fd_ul_comb_abs(void *base, const oai_fd_shm_header_t *h)
{
  return (uint64_t *)((uint8_t *)base + h->off_ul_comb_abs);
}
OAI_FD_HD static inline oai_fd_c16_t *oai_fd_ul_comb_grid(void *base, const oai_fd_shm_header_t *h, uint32_t ul_idx, uint32_t sym)
{
  return (oai_fd_c16_t *)((uint8_t *)base + h->off_ul_comb_grid)
         + ((size_t)ul_idx * OAI_FD_SHM_SYMS_PER_SLOT + sym) * h->sc_stride;
}
OAI_FD_HD static inline oai_fd_ue_meta_t *oai_fd_ue_meta(void *base, const oai_fd_shm_header_t *h, uint32_t ue_id)
{
  return (oai_fd_ue_meta_t *)((uint8_t *)base + h->off_ue_meta) + ue_id;
}
OAI_FD_HD static inline oai_fd_c16_t *oai_fd_ue_dl_grid(void *base, const oai_fd_shm_header_t *h, uint32_t ue_id, uint32_t u_idx, uint32_t sym)
{
  return (oai_fd_c16_t *)((uint8_t *)base + h->off_ue_dl_grids)
         + (((size_t)ue_id * h->ue_dl_slots + u_idx) * OAI_FD_SHM_SYMS_PER_SLOT + sym) * h->sc_stride;
}
OAI_FD_HD static inline oai_fd_c16_t *oai_fd_ue_ul_grid(void *base, const oai_fd_shm_header_t *h, uint32_t ue_id, uint32_t ul_idx, uint32_t sym)
{
  return (oai_fd_c16_t *)((uint8_t *)base + h->off_ue_ul_grids)
         + (((size_t)ue_id * h->ul_ring_slots + ul_idx) * OAI_FD_SHM_SYMS_PER_SLOT + sym) * h->sc_stride;
}

#define oai_fd_futex_wake_all oai_shm_futex_wake_all
#define oai_fd_futex_wake_one oai_shm_futex_wake_one
#define oai_fd_futex_wait     oai_shm_futex_wait

#ifdef __cplusplus
}
#endif

#endif /* OAI_ORU_FD_SHM_H */
