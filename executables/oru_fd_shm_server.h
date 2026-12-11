/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 *
 * O-RU side of the zero-FFT frequency-domain POSIX SHM v3 bridge (OAI_ORU_FD_SHM=1).
 */
#ifndef ORU_FD_SHM_SERVER_H
#define ORU_FD_SHM_SERVER_H

#include <stdbool.h>
#include <stdint.h>
#include "openair1/PHY/defs_nr_common.h"

#ifdef __cplusplus
extern "C" {
#endif

bool oru_fd_shm_enabled(void);
void oru_fd_shm_server_init(const NR_DL_FRAME_PARMS *fp, int prach_msg1_freq);
void oru_fd_shm_server_shutdown(void);

void oru_fd_shm_write_dl_symbol(uint64_t abs_slot, int symbol, const c16_t *tx_data_f);
void oru_fd_shm_publish_dl_slot(uint64_t abs_slot);
void oru_fd_shm_read_prach(uint64_t fs_key, int nb_rx, int prach_len, c16_t rxdataF[][prach_len]);
void oru_fd_shm_read_ul_symbol(uint64_t fs_key, int symbol, int nb_rx, int n_sc_stride, const bool *used, c16_t *ant_fft);

#ifdef __cplusplus
}
#endif

#endif /* ORU_FD_SHM_SERVER_H */
