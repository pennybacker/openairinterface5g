/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#define _GNU_SOURCE
#include <stdlib.h>
#include "assertions.h"
#include "common/utils/LOG/log.h"
#include "common/utils/load_module_shlib.h"
#include "PHY/CODING/nrPolar_tools/nrPolar_coding_interface.h"

int load_nrPolar_coding_interface(char *version, nrPolar_coding_interface_t *itf)
{
  char libname[64] = "polar";
  loader_shlibfunc_t shlib_fdesc[] = {
      {.fname = "nrPolar_coding_init"},
      {.fname = "nrPolar_coding_shutdown"},
      {.fname = "nrPolar_coding_get_param_idx"},
      {.fname = "nrPolar_coding_register_fep"},
      {.fname = "nrPolar_coding_get_fused_buffer"},
      {.fname = "nrPolar_coding_decode_pdcch_fused"},
      {.fname = "nrPolar_coding_get_fused_buffer_for_ue"},
      {.fname = "nrPolar_coding_submit_pdcch_fused_async"},
      {.fname = "nrPolar_coding_kick_and_wait_pdcch_group"},
  };

  int ret = load_module_version_shlib(libname, version, shlib_fdesc, sizeofArray(shlib_fdesc), NULL);
  if (ret < 0) {
    LOG_D(PHY, "NR Polar GPU offload module unavailable, using CPU Polar decoder\n");
    return ret;
  }

  itf->nrPolar_coding_init = (nrPolar_coding_init_t *)shlib_fdesc[0].fptr;
  itf->nrPolar_coding_shutdown = (nrPolar_coding_shutdown_t *)shlib_fdesc[1].fptr;
  itf->nrPolar_coding_get_param_idx = (nrPolar_coding_get_param_idx_t *)shlib_fdesc[2].fptr;
  itf->nrPolar_coding_register_fep = (nrPolar_coding_register_fep_t *)shlib_fdesc[3].fptr;
  itf->nrPolar_coding_get_fused_buffer = (nrPolar_coding_get_fused_buffer_t *)shlib_fdesc[4].fptr;
  itf->nrPolar_coding_decode_pdcch_fused = (nrPolar_coding_decode_pdcch_fused_t *)shlib_fdesc[5].fptr;
  itf->nrPolar_coding_get_fused_buffer_for_ue = (nrPolar_coding_get_fused_buffer_for_ue_t *)shlib_fdesc[6].fptr;
  itf->nrPolar_coding_submit_pdcch_fused_async = (nrPolar_coding_submit_pdcch_fused_async_t *)shlib_fdesc[7].fptr;
  itf->nrPolar_coding_kick_and_wait_pdcch_group = (nrPolar_coding_kick_and_wait_pdcch_group_t *)shlib_fdesc[8].fptr;

  if (itf->nrPolar_coding_init() != 0) {
    LOG_W(PHY, "Failed to initialize Polar GPU offload library, falling back to CPU\n");
    return -1;
  }

  LOG_I(PHY, "Loaded NR Polar GPU offload module (libpolar_cuda.so)\n");
  return 0;
}

int free_nrPolar_coding_interface(nrPolar_coding_interface_t *itf)
{
  if (itf && itf->nrPolar_coding_shutdown) {
    return itf->nrPolar_coding_shutdown();
  }
  return -1;
}
