/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 *
 * Zero-FFT Frequency-Domain POSIX SHM bridge between OAI nr-oru and N x nr-uesoftmodem (FD-UE),
 * with hooks for batched GPU per-UE frequency-domain channel emulation in oai_gpu_daemon.
 */
#ifndef OAI_ORU_FD_SHM_H
#define OAI_ORU_FD_SHM_H

#include <stdint.h>
#include <stddef.h>
#include <errno.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <linux/futex.h>
#include <time.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OAI_FD_SHM_NAME          "/oai_oru_fd"
#define OAI_FD_SHM_MAGIC         0x4F414946U /* "OAIF" */
#define OAI_FD_SHM_VERSION       2U

#define OAI_FD_SHM_MAX_UES       384
#define OAI_FD_SHM_DL_RING_SLOTS 64   /* 32 ms at 30 kHz SCS */
#define OAI_FD_SHM_UE_DL_SLOTS   8    /* 4 ms per-UE faded DL ring (when chanmod_enabled) */
#define OAI_FD_SHM_UL_RING_SLOTS 8    /* 4 ms per-UE UL ring */
#define OAI_FD_SHM_SYMS_PER_SLOT 14
#define OAI_FD_SHM_MAX_SC        3280 /* >= 273 PRB * 12 = 3276 (100 MHz), 16-byte aligned */
#define OAI_FD_SHM_PRACH_LEN     139  /* Short PRACH format B4 */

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
  float snr_db;               /* DL target SNR in dB (relative to signal power) */
  float pathloss_db;          /* DL pathloss in dB (0 = unity gain) */
  float delay_spread_ns;      /* RMS delay spread in ns (e.g. 30, 100, 300) */
  float doppler_hz;           /* max Doppler shift in Hz (e.g. 0, 5, 50, 200) */
  uint32_t rng_seed;          /* deterministic per-UE seed */
  /* UL channel emulation & live control fields */
  uint32_t ul_chan_model;     /* UL OAI_FD_CHAN_* (0 = ideal unity gain) */
  float ul_snr_db;            /* UL AWGN SNR in dB (<= 0 disables extra UL noise) */
  float ul_pathloss_db;       /* UL pathloss in dB (0 = unity gain) */
  float ul_timing_offset_ns;  /* Fractional UL timing offset in ns (phase ramp across SC) */
  float ul_cfo_hz;            /* UL carrier frequency offset in Hz */
  uint32_t dl_sleep;          /* 1 = DRX/idle sleep (skip GPU DL chanmod for this UE) */
  uint32_t cfg_seq;           /* Monotonic version bumped on live updates */
  uint32_t reserved[3];
} oai_fd_chan_cfg_t;

typedef struct {
  /* Per-UE live telemetry (written by nr-ue-fd every ~50 ms; read by coordinator/UI) */
  uint32_t seq;               /* Incremented on each publish */
  uint32_t crnti;             /* C-RNTI (0 if unattached) */
  uint32_t mac_state;         /* OAI NR_UE_MAC state */
  int32_t  ssb_rsrp_dbm;      /* SSB RSRP in dBm */
  float    ssb_sinr_db;       /* SSB SINR in dB */
  uint32_t dlsch_rx;          /* Cumulative DL TBs received */
  uint32_t dlsch_err;         /* Cumulative DL TB CRC errors */
  uint32_t dlsch_fer;         /* Recent DL FER (%) */
  int32_t  timing_advance;    /* Current N_TA */
  uint32_t ul_tx_slots;       /* Cumulative UL slots transmitted */
  uint64_t last_update_ns;    /* CLOCK_MONOTONIC timestamp */
  char     imsi[16];          /* Null-terminated IMSI string */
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
  uint32_t state;           /* OAI_FD_UE_FREE / OAI_FD_UE_ACTIVE */
  uint32_t pid;
  oai_fd_chan_cfg_t chan;
  oai_fd_ue_telemetry_t telem;

  /* Per-UE faded DL ring (written by GPU daemon when chanmod_enabled == 1) */
  uint64_t dl_abs_slot[OAI_FD_SHM_UE_DL_SLOTS];
  uint16_t dl_sym_mask[OAI_FD_SHM_UE_DL_SLOTS];
  oai_fd_c16_t dl_grid[OAI_FD_SHM_UE_DL_SLOTS][OAI_FD_SHM_SYMS_PER_SLOT][OAI_FD_SHM_MAX_SC];

  /* Per-UE UL frequency-domain ring (written by UE, summed/faded by GPU daemon or nr-oru) */
  uint64_t ul_abs_slot[OAI_FD_SHM_UL_RING_SLOTS];
  uint16_t ul_sym_mask[OAI_FD_SHM_UL_RING_SLOTS];
  oai_fd_c16_t ul_grid[OAI_FD_SHM_UL_RING_SLOTS][OAI_FD_SHM_SYMS_PER_SLOT][OAI_FD_SHM_MAX_SC];

  /* Per-UE PRACH frequency-domain slot (format B4, 139 REs) */
  uint64_t prach_abs_slot;
  uint32_t prach_len;
  uint32_t prach_valid;
  oai_fd_c16_t prach_re[OAI_FD_SHM_PRACH_LEN];
} oai_fd_ue_slot_t;

typedef struct {
  uint32_t magic;
  uint32_t version;
  uint32_t running;
  uint32_t epoch;

  /* Cell geometry (populated by nr-oru) */
  uint32_t n_rb_dl;
  uint32_t n_rb_ul;
  uint32_t n_sc_dl;
  uint32_t n_sc_ul;
  uint32_t ofdm_symbol_size;
  uint32_t first_carrier_offset;
  uint32_t slots_per_frame;
  uint32_t symbols_per_slot;
  uint32_t prach_msg1_start;
  uint32_t pci;

  /* DL publication & futex pacing (slot-paced) */
  uint64_t dl_raw_abs_slot;       /* latest slot written by nr-oru into dl_grid */
  uint64_t dl_pub_abs_slot;       /* latest slot visible to UEs (== dl_raw_abs_slot if !chanmod_enabled, else set by GPU daemon) */
  uint32_t dl_futex;              /* woken once per slot when dl_pub_abs_slot advances */
  uint32_t pad0;

  /* GPU DL channel emulation handoff (nr-oru -> oai_gpu_daemon -> UEs) */
  uint32_t chanmod_enabled;       /* 0 = direct broadcast dl_grid; 1 = GPU daemon writes per-UE dl_grid */
  uint32_t chanmod_daemon_ready;  /* set to 1 by oai_gpu_daemon when channel worker is active */
  uint32_t chanmod_doorbell;
  uint32_t chanmod_sleeping;
  uint64_t chanmod_batches;
  uint64_t chanmod_last_ns;

  /* GPU UL channel emulation + multi-UE combiner handoff (nr-oru <-> oai_gpu_daemon) */
  uint32_t ul_chanmod_ready;      /* set to 1 by oai_gpu_daemon when UL combiner worker is active */
  uint32_t ul_chanmod_doorbell;
  uint32_t ul_chanmod_sleeping;
  uint32_t ul_chanmod_pad;
  uint64_t ul_chanmod_req_slot;   /* requested fs_key (abs UL slot) */
  uint64_t ul_chanmod_done_slot;  /* completed fs_key */

  /* Live GPU daemon telemetry */
  oai_fd_daemon_telemetry_t daemon_telem;

  /* Broadcast DL frequency-domain ring (written by nr-oru in PRB order [0..n_sc_dl-1]) */
  uint64_t dl_slot_abs[OAI_FD_SHM_DL_RING_SLOTS];
  uint16_t dl_sym_mask[OAI_FD_SHM_DL_RING_SLOTS];
  oai_fd_c16_t dl_grid[OAI_FD_SHM_DL_RING_SLOTS][OAI_FD_SHM_SYMS_PER_SLOT][OAI_FD_SHM_MAX_SC];

  /* Combined UL frequency-domain ring (written by GPU UL chanmod kernel, read by nr-oru) */
  uint64_t ul_comb_abs_slot[OAI_FD_SHM_UL_RING_SLOTS];
  oai_fd_c16_t ul_comb_grid[OAI_FD_SHM_UL_RING_SLOTS][OAI_FD_SHM_SYMS_PER_SLOT][OAI_FD_SHM_MAX_SC];

  /* Per-UE slots */
  oai_fd_ue_slot_t ues[OAI_FD_SHM_MAX_UES];
} oai_fd_shm_region_t;

static inline void oai_fd_futex_wake_all(uint32_t *addr)
{
  syscall(SYS_futex, addr, FUTEX_WAKE, INT32_MAX, NULL, NULL, 0);
}

static inline void oai_fd_futex_wake_one(uint32_t *addr)
{
  syscall(SYS_futex, addr, FUTEX_WAKE, 1, NULL, NULL, 0);
}

static inline void oai_fd_futex_wait(uint32_t *addr, uint32_t expected, long timeout_ns)
{
  struct timespec ts;
  ts.tv_sec = timeout_ns / 1000000000L;
  ts.tv_nsec = timeout_ns % 1000000000L;
  syscall(SYS_futex, addr, FUTEX_WAIT, expected, &ts, NULL, 0);
}

#ifdef __cplusplus
}
#endif

#endif /* OAI_ORU_FD_SHM_H */
