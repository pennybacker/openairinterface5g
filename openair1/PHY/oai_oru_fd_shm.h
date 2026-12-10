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
#define OAI_FD_SHM_VERSION       1U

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
  /* Per-UE channel configuration (read by GPU daemon and UL combiner) */
  uint32_t chan_model;      /* OAI_FD_CHAN_* */
  float snr_db;             /* target SNR in dB (relative to signal power) */
  float pathloss_db;        /* pathloss in dB (0 = unity gain) */
  float delay_spread_ns;    /* RMS delay spread in ns (e.g. 30, 100, 300) */
  float doppler_hz;         /* max Doppler shift in Hz (e.g. 0, 5, 50, 200) */
  uint32_t rng_seed;        /* deterministic per-UE seed */
  uint32_t reserved[2];
} oai_fd_chan_cfg_t;

typedef struct {
  uint32_t state;           /* OAI_FD_UE_FREE / OAI_FD_UE_ACTIVE */
  uint32_t pid;
  oai_fd_chan_cfg_t chan;

  /* Per-UE faded DL ring (written by GPU daemon when chanmod_enabled == 1) */
  uint64_t dl_abs_slot[OAI_FD_SHM_UE_DL_SLOTS];
  uint16_t dl_sym_mask[OAI_FD_SHM_UE_DL_SLOTS];
  oai_fd_c16_t dl_grid[OAI_FD_SHM_UE_DL_SLOTS][OAI_FD_SHM_SYMS_PER_SLOT][OAI_FD_SHM_MAX_SC];

  /* Per-UE UL frequency-domain ring (written by UE, summed by nr-oru) */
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

  /* GPU channel emulation handoff (nr-oru -> oai_gpu_daemon -> UEs) */
  uint32_t chanmod_enabled;       /* 0 = direct broadcast dl_grid; 1 = GPU daemon writes per-UE dl_grid */
  uint32_t chanmod_daemon_ready;  /* set to 1 by oai_gpu_daemon when channel worker is active */
  uint32_t chanmod_doorbell;
  uint32_t chanmod_sleeping;
  uint64_t chanmod_batches;
  uint64_t chanmod_last_ns;

  /* Broadcast DL frequency-domain ring (written by nr-oru in PRB order [0..n_sc_dl-1]) */
  uint64_t dl_slot_abs[OAI_FD_SHM_DL_RING_SLOTS];
  uint16_t dl_sym_mask[OAI_FD_SHM_DL_RING_SLOTS];
  oai_fd_c16_t dl_grid[OAI_FD_SHM_DL_RING_SLOTS][OAI_FD_SHM_SYMS_PER_SLOT][OAI_FD_SHM_MAX_SC];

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
