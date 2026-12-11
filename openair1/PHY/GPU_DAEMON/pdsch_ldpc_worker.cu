/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 *
 * PDSCH LDPC GPU worker thread for oai_gpu_daemon (/oai_ldpc_gpu).
 */
#include "PHY/gpu_compat.h"
#include "gpu_daemon_common.h"
#include "openair1/PHY/CODING/nrLDPC_decoder/nrLDPC_types.h"
#include "nrLDPC_CUDA_shared_param.h"
#include "nrLDPC_shm_protocol.h"
#include "PHY/gpu_alloc.h"

extern "C" {
void launch_deinterleave_i16(int Qm, int E1, int E2, int C, int r_firstE2, int16_t *e, const int16_t *f, gpuStream_t *s, int8_t sidx);
int nr_rate_matching_ldpc_rx_cuda(uint32_t Tbslbrm, uint8_t BG, uint16_t Z, int16_t *d, int16_t *soft_input,
                                  int8_t *llr_buffer, uint32_t K, uint8_t C, uint8_t rvidx, uint8_t clear,
                                  uint32_t E1, uint32_t E2, uint32_t r_firstE2, uint32_t F, uint32_t Foffset,
                                  gpuStream_t *s, int8_t sidx);
void nrLDPC_decoder_cuda_NormalExecute(ldpc_cuda_bridge_t *buffer, uint32_t numLLR, int8_t *cnProcBuf,
                                       int8_t *bnProcBuf, int8_t *llrRes, int8_t *llrProcBuf, uint32_t Z,
                                       uint32_t K, uint8_t BG, uint8_t R, uint8_t numMaxIter, uint8_t n_segments,
                                       e_nrLDPC_outMode outMode, gpuStream_t *streams, uint8_t CudaStreamIdx,
                                       gpuEvent_t *doneEvent);
}

#ifdef __HIP_PLATFORM_AMD__
#define polar_event_create(e)  hipEventCreateWithFlags((e), hipEventDisableTiming)
#define polar_event_destroy(e) hipEventDestroy((e))
#define polar_event_query(e)   hipEventQuery((e))
#define POLAR_ERR_NOT_READY    hipErrorNotReady
#else
#define polar_event_create(e)  cudaEventCreateWithFlags((e), cudaEventDisableTiming)
#define polar_event_destroy(e) cudaEventDestroy((e))
#define polar_event_query(e)   cudaEventQuery((e))
#define POLAR_ERR_NOT_READY    cudaErrorNotReady
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
#define gpuStream_t hipStream_t
#define gpuError_t hipError_t
#define gpuSuccess hipSuccess
#define gpuStreamNonBlocking hipStreamNonBlocking
#define gpuStreamCreateWithFlags hipStreamCreateWithFlags
#define gpuStreamDestroy hipStreamDestroy
#define gpuStreamSynchronize hipStreamSynchronize
#define gpuMalloc hipMalloc
#define gpuFree hipFree
#define gpuMemcpyAsync hipMemcpyAsync
#define gpuMemcpyHostToDevice hipMemcpyHostToDevice
#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#define gpuGetErrorString hipGetErrorString
#else
#include <cuda_runtime.h>
#define gpuStream_t cudaStream_t
#define gpuError_t cudaError_t
#define gpuSuccess cudaSuccess
#define gpuStreamNonBlocking cudaStreamNonBlocking
#define gpuStreamCreateWithFlags cudaStreamCreateWithFlags
#define gpuStreamDestroy cudaStreamDestroy
#define gpuStreamSynchronize cudaStreamSynchronize
#define gpuMalloc cudaMalloc
#define gpuFree cudaFree
#define gpuMemcpyAsync cudaMemcpyAsync
#define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define gpuGetErrorString cudaGetErrorString
#endif

void ldpc_worker_main(std::string ldpc_shm_name)
{
  shm_unlink(ldpc_shm_name.c_str());
  int fd = shm_open(ldpc_shm_name.c_str(), O_CREAT | O_RDWR | O_EXCL, 0666);
  if (fd < 0) {
    fprintf(stderr, "[LDPC_DAEMON] shm_open(%s) failed: %s\n", ldpc_shm_name.c_str(), strerror(errno));
    return;
  }
  fchmod(fd, 0666);
  if (ftruncate(fd, sizeof(LdpcShmRegion)) != 0) {
    fprintf(stderr, "[LDPC_DAEMON] ftruncate failed: %s\n", strerror(errno));
    close(fd);
    shm_unlink(ldpc_shm_name.c_str());
    return;
  }
  void *ptr = mmap(nullptr, sizeof(LdpcShmRegion), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (ptr == MAP_FAILED) {
    fprintf(stderr, "[LDPC_DAEMON] mmap failed: %s\n", strerror(errno));
    close(fd);
    shm_unlink(ldpc_shm_name.c_str());
    return;
  }
  auto *reg = static_cast<LdpcShmRegion *>(ptr);
  memset(reg, 0, sizeof(LdpcShmRegion));
  reg->magic = LDPC_SHM_MAGIC;
  reg->version = LDPC_SHM_VERSION;
  reg->max_ues = LDPC_SHM_MAX_UES;

  gpuStream_t ldpc_stream = nullptr;
  gpuEvent_t done_ev = nullptr;
  int8_t *cnProcBuf_dev = nullptr, *bnProcBuf_dev = nullptr;
  int8_t *llrRes_dev = nullptr, *llrProcBuf_dev = nullptr;
  int8_t *p_llr_dev = nullptr, *p_out_dev = nullptr;
  int16_t *harq_e_dev = nullptr, *harq_f_dev = nullptr;
  int16_t *h_llr = nullptr;
  uint8_t *h_out = nullptr;
  ldpc_cuda_bridge_t *bridge = nullptr;

  const size_t max_c = LDPC_SHM_MAX_C;
  gpuError_t err = gpuStreamCreateWithFlags(&ldpc_stream, gpuStreamNonBlocking);
  if (err == gpuSuccess) err = polar_event_create(&done_ev);
  if (err == gpuSuccess) err = gpuMalloc((void **)&cnProcBuf_dev, max_c * NR_LDPC_SIZE_CN_PROC_BUF);
  if (err == gpuSuccess) err = gpuMalloc((void **)&bnProcBuf_dev, max_c * NR_LDPC_SIZE_BN_PROC_BUF);
  if (err == gpuSuccess) err = gpuMalloc((void **)&llrRes_dev, max_c * NR_LDPC_MAX_NUM_LLR);
  if (err == gpuSuccess) err = gpuMalloc((void **)&llrProcBuf_dev, max_c * NR_LDPC_MAX_NUM_LLR);
  if (err == gpuSuccess) err = gpuMalloc((void **)&p_llr_dev, max_c * NR_LDPC_MAX_NUM_LLR);
  if (err == gpuSuccess) err = gpuMalloc((void **)&p_out_dev, max_c * NR_LDPC_MAX_NUM_LLR);
  if (err == gpuSuccess) err = gpuMalloc((void **)&harq_e_dev, LDPC_SHM_MAX_LLR * sizeof(int16_t));
  if (err == gpuSuccess) err = gpuMalloc((void **)&harq_f_dev, LDPC_SHM_MAX_LLR * sizeof(int16_t));
  if (err == gpuSuccess) err = gpuHostAlloc((void **)&h_llr, LDPC_SHM_MAX_LLR * sizeof(int16_t), gpuHostAllocDefault);
  if (err == gpuSuccess) err = gpuHostAlloc((void **)&h_out, LDPC_SHM_MAX_OUT_BYTES, gpuHostAllocDefault);
  if (err == gpuSuccess) err = gpuHostAlloc((void **)&bridge, sizeof(ldpc_cuda_bridge_t), gpuHostAllocMapped);
  if (err != gpuSuccess) {
    fprintf(stderr, "[LDPC_DAEMON] GPU init failed: %s\n", gpuGetErrorString(err));
    munmap(reg, sizeof(LdpcShmRegion));
    close(fd);
    shm_unlink(ldpc_shm_name.c_str());
    return;
  }
  bridge->p_llr_ptr = p_llr_dev;
  bridge->p_out_ptr = (int8_t *)p_out_dev;

  // Lazy per-UE HARQ soft-combining buffers in VRAM
  int16_t *ue_harq_d[LDPC_SHM_MAX_UES][LDPC_SHM_MAX_HARQ];
  memset(ue_harq_d, 0, sizeof(ue_harq_d));
  const size_t harq_d_bytes = max_c * 27000U * sizeof(int16_t);

  __atomic_store_n(&reg->running, 1U, __ATOMIC_RELEASE);
  fprintf(stdout, "[LDPC_DAEMON] Ready on %s (max %u UEs, max_C=%u, shm %.1f MiB)\n",
          ldpc_shm_name.c_str(), LDPC_SHM_MAX_UES, LDPC_SHM_MAX_C,
          sizeof(LdpcShmRegion) / (1024.0 * 1024.0));
  fflush(stdout);

  uint64_t total_tbs = 0, total_cbs = 0, sum_ns = 0;
  auto last_stat = std::chrono::steady_clock::now();

  while (!g_stop) {
    bool did_work = false;
    for (int u = 0; u < LDPC_SHM_MAX_UES; ++u) {
      if (__atomic_load_n(&reg->slots[u].state, __ATOMIC_ACQUIRE) != LDPC_SLOT_SUBMITTED) continue;
      did_work = true;
      auto &slot = reg->slots[u];
      auto t0 = std::chrono::steady_clock::now();

      uint16_t C = slot.C;
      uint16_t Z = slot.Z;
      uint16_t hpid = slot.harq_pid;
      if (C == 0 || C > LDPC_SHM_MAX_C || hpid >= LDPC_SHM_MAX_HARQ ||
          slot.total_llrs == 0 || slot.total_llrs > LDPC_SHM_MAX_LLR ||
          slot.out_bytes == 0 || slot.out_bytes > LDPC_SHM_MAX_OUT_BYTES) {
        slot.status = -1;
        __atomic_store_n(&slot.state, LDPC_SLOT_DONE, __ATOMIC_RELEASE);
        __atomic_fetch_add(&slot.done_futex, 1U, __ATOMIC_ACQ_REL);
        ldpc_futex_wake_one(&slot.done_futex);
        continue;
      }

      if (!ue_harq_d[u][hpid]) {
        if (gpuMalloc((void **)&ue_harq_d[u][hpid], harq_d_bytes) != gpuSuccess) {
          slot.status = -1;
          __atomic_store_n(&slot.state, LDPC_SLOT_DONE, __ATOMIC_RELEASE);
          __atomic_fetch_add(&slot.done_futex, 1U, __ATOMIC_ACQ_REL);
          ldpc_futex_wake_one(&slot.done_futex);
          continue;
        }
        gpuMemsetAsync(ue_harq_d[u][hpid], 0, harq_d_bytes, ldpc_stream);
      }

      memcpy(h_llr, slot.llrs, (size_t)slot.total_llrs * sizeof(int16_t));
      gpuMemcpyAsync(harq_f_dev, h_llr, (size_t)slot.total_llrs * sizeof(int16_t), gpuMemcpyHostToDevice, ldpc_stream);

      launch_deinterleave_i16(slot.Qm, (int)slot.E1, (int)slot.E2, (int)C, (int)slot.r_firstE2,
                              harq_e_dev, harq_f_dev, &ldpc_stream, 0);

      nr_rate_matching_ldpc_rx_cuda(slot.tbslbrm,
                                    slot.BG,
                                    Z,
                                    ue_harq_d[u][hpid],
                                    harq_e_dev,
                                    p_llr_dev,
                                    slot.K,
                                    (uint8_t)C,
                                    slot.rv_index,
                                    slot.d_to_be_cleared,
                                    slot.E1,
                                    slot.E2,
                                    slot.r_firstE2,
                                    slot.F,
                                    slot.Kprime - 2U * Z,
                                    &ldpc_stream,
                                    0);

      const size_t segLen = (size_t)(slot.BG == 2 ? 52U : 68U) * Z;
      for (uint16_t r = 0; r < C; ++r) {
        gpuMemsetAsync(p_llr_dev + (size_t)r * segLen, 0, sizeof(int8_t) * 2U * Z, ldpc_stream);
      }

      nrLDPC_decoder_cuda_NormalExecute(bridge,
                                        (uint32_t)segLen,
                                        cnProcBuf_dev,
                                        bnProcBuf_dev,
                                        llrRes_dev,
                                        llrProcBuf_dev,
                                        Z,
                                        slot.K,
                                        slot.BG,
                                        slot.R,
                                        slot.max_iter,
                                        (uint8_t)C,
                                        nrLDPC_outMode_BIT,
                                        &ldpc_stream,
                                        0,
                                        nullptr);

      gpuMemcpyAsync(h_out, p_out_dev, slot.out_bytes, gpuMemcpyDeviceToHost, ldpc_stream);
      gpuEventRecord(done_ev, ldpc_stream);
      while (polar_event_query(done_ev) == POLAR_ERR_NOT_READY) {
        // busy spin
      }

      memcpy(slot.out_bits, h_out, slot.out_bytes);
      slot.status = 0;
      __atomic_store_n(&slot.state, LDPC_SLOT_DONE, __ATOMIC_RELEASE);
      __atomic_fetch_add(&slot.done_futex, 1U, __ATOMIC_ACQ_REL);
      ldpc_futex_wake_one(&slot.done_futex);

      auto t1 = std::chrono::steady_clock::now();
      sum_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
      total_tbs++;
      total_cbs += C;
    }

    if (!did_work) {
      uint32_t seq = __atomic_load_n(&reg->doorbell, __ATOMIC_ACQUIRE);
      bool any_ready = false;
      for (int u = 0; u < LDPC_SHM_MAX_UES; ++u) {
        if (__atomic_load_n(&reg->slots[u].state, __ATOMIC_ACQUIRE) == LDPC_SLOT_SUBMITTED) {
          any_ready = true;
          break;
        }
      }
      if (!any_ready) {
        ldpc_futex_wait(&reg->doorbell, seq, 500000L);  // 500 us
      }
    }

    auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_stat).count() >= 2000) {
      int active_ues = 0;
      for (int u = 0; u < LDPC_SHM_MAX_UES; ++u) {
        uint32_t st = __atomic_load_n(&reg->slots[u].state, __ATOMIC_ACQUIRE);
        if (st != LDPC_SLOT_FREE) {
          uint32_t pid = reg->slots[u].pid;
          if (pid > 0 && kill((pid_t)pid, 0) == -1 && errno == ESRCH) {
            reg->slots[u].pid = 0;
            __atomic_store_n(&reg->slots[u].state, LDPC_SLOT_FREE, __ATOMIC_RELEASE);
            for (int h = 0; h < LDPC_SHM_MAX_HARQ; ++h) {
              if (ue_harq_d[u][h]) {
                gpuFree(ue_harq_d[u][h]);
                ue_harq_d[u][h] = nullptr;
              }
            }
            continue;
          }
          active_ues++;
        }
      }
      if (total_tbs > 0) {
        oai_fd_shm_header_t *fd_host = __atomic_load_n(&g_fd_shm_host, __ATOMIC_ACQUIRE);
        if (fd_host) {
          fd_host->daemon_telem.ldpc_avg_us = (float)(total_tbs ? (double)sum_ns / (1000.0 * total_tbs) : 0.0);
          fd_host->daemon_telem.ldpc_cbs_sec = (uint32_t)(total_cbs / 2ULL);
        }
        fprintf(stdout, "[LDPC_DAEMON] active_ues=%d tbs=%lu cbs=%lu avg=%.1fus\n",
                active_ues, (unsigned long)total_tbs, (unsigned long)total_cbs,
                (double)sum_ns / (1000.0 * total_tbs));
        fflush(stdout);
      }
      total_tbs = total_cbs = sum_ns = 0;
      last_stat = now;
    }
  }

  __atomic_store_n(&reg->running, 0U, __ATOMIC_RELEASE);
  for (int u = 0; u < LDPC_SHM_MAX_UES; ++u) {
    for (int h = 0; h < LDPC_SHM_MAX_HARQ; ++h) {
      if (ue_harq_d[u][h]) gpuFree(ue_harq_d[u][h]);
    }
  }
  polar_event_destroy(done_ev);
  gpuStreamDestroy(ldpc_stream);
  gpuFree(cnProcBuf_dev);
  gpuFree(bnProcBuf_dev);
  gpuFree(llrRes_dev);
  gpuFree(llrProcBuf_dev);
  gpuFree(p_llr_dev);
  gpuFree(p_out_dev);
  gpuFree(harq_e_dev);
  gpuFree(harq_f_dev);
  gpuFreeHost(h_llr);
  gpuFreeHost(h_out);
  gpuFreeHost(bridge);
  munmap(reg, sizeof(LdpcShmRegion));
  close(fd);
  shm_unlink(ldpc_shm_name.c_str());
}

