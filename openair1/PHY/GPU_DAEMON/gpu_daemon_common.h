/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 *
 * Shared state and worker entrypoints for the unified OAI GPU daemon
 * (PDCCH Polar + PDSCH LDPC + Zero-Copy FD Channel Emulation).
 */
#ifndef OAI_GPU_DAEMON_COMMON_H
#define OAI_GPU_DAEMON_COMMON_H

#include <signal.h>
#include <string>
#include "PHY/oai_oru_fd_shm.h"

extern volatile sig_atomic_t g_stop;
extern oai_fd_shm_header_t *g_fd_shm_host;
extern oai_fd_shm_header_t *g_fd_shm_dev;

void ldpc_worker_main(std::string ldpc_shm_name);
void chanmod_worker_main(void);
void chanmod_ul_worker_main(void);

#endif /* OAI_GPU_DAEMON_COMMON_H */
