/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef __NR_POLAR_CODING_INTERFACE__H__
#define __NR_POLAR_CODING_INTERFACE__H__

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define POLAR_GPU_MAX_E (16 * 108)
#define POLAR_GPU_MAX_CANDIDATES 64
#define POLAR_GPU_MAX_FFT 2048
#define POLAR_GPU_MAX_PDCCH_SYMBS 3
#define POLAR_GPU_MAX_SS 4
#define POLAR_GPU_MAX_REGS_PER_CAND 48
#define POLAR_GPU_NO_UNSCRAMBLE 0xFFFFFFFFU

typedef struct {
  uint16_t n_rb;
  uint16_t rb_offset;
  uint16_t dmrs_ref;
  uint16_t bwp_start;
  uint16_t scrambling_id;
  uint16_t llr_size_symbol;
  uint8_t duration;
  uint8_t num_mon_occ;
  uint8_t start_symbs[4];
  uint8_t freq_dom[6];
} polar_fused_ss_desc_t;

typedef struct {
  uint8_t ss_idx;
  uint8_t occ;
  uint8_t agg_level;
  uint8_t num_regs;
  uint16_t param_idx;
  uint16_t dci_length;
  uint32_t c_init;
  uint16_t reg_llr_offset[POLAR_GPU_MAX_REGS_PER_CAND];
} polar_fused_cand_desc_t;

typedef struct {
  uint16_t slot_rx;
  uint8_t start_symb;
  uint8_t num_symbs;
  uint8_t num_ss;
  uint16_t num_candidates;
  uint8_t is_freq_domain;   // 0=TD, 1=FD in rx_time, 2=zero-copy FD directly in /oai_oru_fd
  uint8_t pad;
  uint16_t fd_ue_slot;
  uint64_t fd_abs_slot;
  int16_t rx_time[POLAR_GPU_MAX_PDCCH_SYMBS][POLAR_GPU_MAX_FFT * 2];
  polar_fused_ss_desc_t ss[POLAR_GPU_MAX_SS];
  polar_fused_cand_desc_t cands[POLAR_GPU_MAX_CANDIDATES];
  uint64_t out_payload[POLAR_GPU_MAX_CANDIDATES];
  uint32_t out_crc_xor[POLAR_GPU_MAX_CANDIDATES];
} polar_fused_pdcch_req_t;

typedef int32_t(nrPolar_coding_init_t)(void);
typedef int32_t(nrPolar_coding_shutdown_t)(void);
typedef int(nrPolar_coding_get_param_idx_t)(uint16_t dci_length, uint8_t agg_level);
typedef int32_t(nrPolar_coding_register_fep_t)(uint16_t ofdm_symbol_size,
                                               uint16_t n_rb_dl,
                                               uint16_t symbols_per_slot,
                                               uint16_t slots_per_subframe,
                                               const int16_t *symbol_rotation_dl,
                                               const int16_t *timeshift_rotation);
typedef polar_fused_pdcch_req_t *(nrPolar_coding_get_fused_buffer_t)(void);
typedef int32_t(nrPolar_coding_decode_pdcch_fused_t)(void);
typedef polar_fused_pdcch_req_t *(nrPolar_coding_get_fused_buffer_for_ue_t)(int ue_idx);
typedef int32_t(nrPolar_coding_submit_pdcch_fused_async_t)(int ue_idx);
typedef int32_t(nrPolar_coding_kick_and_wait_pdcch_group_t)(const int *ue_idxs, int count);

typedef struct {
  nrPolar_coding_init_t *nrPolar_coding_init;
  nrPolar_coding_shutdown_t *nrPolar_coding_shutdown;
  nrPolar_coding_get_param_idx_t *nrPolar_coding_get_param_idx;
  nrPolar_coding_register_fep_t *nrPolar_coding_register_fep;
  nrPolar_coding_get_fused_buffer_t *nrPolar_coding_get_fused_buffer;
  nrPolar_coding_decode_pdcch_fused_t *nrPolar_coding_decode_pdcch_fused;
  nrPolar_coding_get_fused_buffer_for_ue_t *nrPolar_coding_get_fused_buffer_for_ue;
  nrPolar_coding_submit_pdcch_fused_async_t *nrPolar_coding_submit_pdcch_fused_async;
  nrPolar_coding_kick_and_wait_pdcch_group_t *nrPolar_coding_kick_and_wait_pdcch_group;
} nrPolar_coding_interface_t;

int load_nrPolar_coding_interface(char *version, nrPolar_coding_interface_t *itf);
int free_nrPolar_coding_interface(nrPolar_coding_interface_t *itf);

#ifdef __cplusplus
}
#endif

#endif
