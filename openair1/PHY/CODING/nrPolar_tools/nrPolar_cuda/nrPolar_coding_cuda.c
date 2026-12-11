/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#include <stdint.h>
#include "PHY/CODING/nrPolar_tools/nr_polar_defs.h"
#include "PHY/CODING/nrPolar_tools/nrPolar_coding_interface.h"

extern int32_t polar_cuda_init_impl(void);
extern int32_t polar_cuda_shutdown_impl(void);
extern int polar_cuda_find_param_idx_impl(uint16_t dci_length, uint8_t agg_level);
extern int polar_cuda_register_param_impl(uint16_t dci_length,
                                          uint8_t agg_level,
                                          uint16_t N,
                                          uint16_t E,
                                          uint16_t K,
                                          uint16_t payloadBits,
                                          uint8_t n,
                                          uint8_t shortening,
                                          const uint16_t *rmp,
                                          const uint8_t *info_pat,
                                          const uint16_t *il_pat);
extern int32_t polar_cuda_register_fep_impl(uint16_t ofdm_symbol_size,
                                            uint16_t n_rb_dl,
                                            uint16_t symbols_per_slot,
                                            uint16_t slots_per_subframe,
                                            const int16_t *symbol_rotation_dl,
                                            const int16_t *timeshift_rotation);
extern polar_fused_pdcch_req_t *polar_cuda_get_fused_buffer_impl(void);
extern int32_t polar_cuda_decode_pdcch_fused_impl(void);
extern polar_fused_pdcch_req_t *polar_cuda_get_fused_buffer_for_ue_impl(int ue_idx);
extern int32_t polar_cuda_submit_pdcch_fused_async_impl(int ue_idx);
extern int32_t polar_cuda_kick_and_wait_pdcch_group_impl(const int *ue_idxs, int count);

int32_t nrPolar_coding_init(void)
{
  return polar_cuda_init_impl();
}

int32_t nrPolar_coding_shutdown(void)
{
  return polar_cuda_shutdown_impl();
}

int nrPolar_coding_get_param_idx(uint16_t dci_length, uint8_t agg_level)
{
  int idx = polar_cuda_find_param_idx_impl(dci_length, agg_level);
  if (idx >= 0) {
    return idx;
  }
  if (dci_length > 64 || agg_level > 16) {
    return -1;
  }

  t_nrPolar_params *pp = nr_polar_params(NR_POLAR_DCI_MESSAGE_TYPE, dci_length, agg_level);
  if (!pp) {
    return -1;
  }
  if (pp->N > 512 || pp->K > 128 || pp->encoderLength > POLAR_GPU_MAX_E ||
      pp->i_bil != 0 || pp->n_pc != 0 || pp->crcParityBits != 24) {
    polarReturn(pp);
    return -1;
  }

  uint8_t shortening = (pp->encoderLength < pp->N && (pp->K / (double)pp->encoderLength) > (7.0 / 16.0)) ? 1 : 0;
  idx = polar_cuda_register_param_impl(dci_length,
                                       agg_level,
                                       pp->N,
                                       pp->encoderLength,
                                       pp->K,
                                       pp->payloadBits,
                                       pp->n,
                                       shortening,
                                       pp->rate_matching_pattern,
                                       pp->information_bit_pattern,
                                       pp->interleaving_pattern);
  polarReturn(pp);
  return idx;
}

int32_t nrPolar_coding_register_fep(uint16_t ofdm_symbol_size,
                                    uint16_t n_rb_dl,
                                    uint16_t symbols_per_slot,
                                    uint16_t slots_per_subframe,
                                    const int16_t *symbol_rotation_dl,
                                    const int16_t *timeshift_rotation)
{
  return polar_cuda_register_fep_impl(ofdm_symbol_size, n_rb_dl, symbols_per_slot,
                                      slots_per_subframe, symbol_rotation_dl, timeshift_rotation);
}

polar_fused_pdcch_req_t *nrPolar_coding_get_fused_buffer(void)
{
  return polar_cuda_get_fused_buffer_impl();
}

int32_t nrPolar_coding_decode_pdcch_fused(void)
{
  return polar_cuda_decode_pdcch_fused_impl();
}

polar_fused_pdcch_req_t *nrPolar_coding_get_fused_buffer_for_ue(int ue_idx)
{
  return polar_cuda_get_fused_buffer_for_ue_impl(ue_idx);
}

int32_t nrPolar_coding_submit_pdcch_fused_async(int ue_idx)
{
  return polar_cuda_submit_pdcch_fused_async_impl(ue_idx);
}

int32_t nrPolar_coding_kick_and_wait_pdcch_group(const int *ue_idxs, int count)
{
  return polar_cuda_kick_and_wait_pdcch_group_impl(ue_idxs, count);
}
