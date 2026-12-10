/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*!
 * \brief Top-level routines for decoding LDPC transport channels
 */

// [from gNB coding]
#include "openair1/PHY/CODING/nrLDPC_decoder/nrLDPC_types.h"
#include "openair1/PHY/CODING/nrLDPC_coding/nrLDPC_coding_interface.h"
#include "openair1/PHY/CODING/coding_defs.h"
#include "log.h"
#include "defs.h"

#include <stdalign.h>
#include <stdint.h>
#include <syscall.h>
#include <time.h>
#include <pthread.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "PHY/gpu_compat.h"
#include "PHY/gpu_alloc.h"

#include "nrLDPC_CUDA_shared_param.h"
#include "nrLDPC_coding_cuda_ctx.h"
#include "nrLDPC_shm_protocol.h"

static int g_ldpc_use_daemon = 0;
static int g_ldpc_shm_fd = -1;
static LdpcShmRegion *g_ldpc_shm_region = NULL;
static int g_ldpc_shm_slot = -1;
static pthread_mutex_t g_ldpc_daemon_mutex = PTHREAD_MUTEX_INITIALIZER;

int nrLDPC_cuda_using_daemon(void)
{
  return g_ldpc_use_daemon;
}

int nrLDPC_daemon_try_attach(void)
{
  if (g_ldpc_use_daemon) return 1;
  int fd = shm_open(LDPC_SHM_NAME, O_RDWR, 0);
  if (fd < 0) return 0;
  void *ptr = mmap(NULL, sizeof(LdpcShmRegion), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (ptr == MAP_FAILED) {
    close(fd);
    return 0;
  }
  LdpcShmRegion *reg = (LdpcShmRegion *)ptr;
  if (reg->magic != LDPC_SHM_MAGIC || reg->version != LDPC_SHM_VERSION ||
      __atomic_load_n(&reg->running, __ATOMIC_ACQUIRE) == 0U) {
    munmap(ptr, sizeof(LdpcShmRegion));
    close(fd);
    return 0;
  }
  int slot = -1;
  uint32_t my_pid = (uint32_t)getpid();
  for (int i = 0; i < LDPC_SHM_MAX_UES; ++i) {
    uint32_t expected = LDPC_SLOT_FREE;
    if (__atomic_compare_exchange_n(&reg->slots[i].state, &expected, LDPC_SLOT_IDLE, false,
                                    __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
      reg->slots[i].pid = my_pid;
      slot = i;
      break;
    }
  }
  if (slot < 0) {
    munmap(ptr, sizeof(LdpcShmRegion));
    close(fd);
    return 0;
  }
  g_ldpc_shm_fd = fd;
  g_ldpc_shm_region = reg;
  g_ldpc_shm_slot = slot;
  g_ldpc_use_daemon = 1;
  LOG_I(NR_PHY, "[LDPC_CUDA] Connected to shared GPU daemon %s (slot %d, zero per-UE GPU context)\n",
        LDPC_SHM_NAME, slot);
  return 1;
}

int nrLDPC_daemon_can_decode(const nrLDPC_TB_decoding_parameters_t *tbp)
{
  if (!g_ldpc_use_daemon) return 0;
  if (tbp->BG != 1 || tbp->Z < 128) return 0;
  if (tbp->C <= 0 || tbp->C > LDPC_SHM_MAX_C) return 0;
  if (tbp->harq_unique_pid >= LDPC_SHM_MAX_HARQ) return 0;
  uint32_t total_llrs = (uint32_t)(tbp->first_rE2 * tbp->E + (tbp->C - tbp->first_rE2) * tbp->E2);
  uint32_t out_bytes = (uint32_t)tbp->C * ((uint32_t)tbp->K >> 3);
  if (total_llrs == 0 || total_llrs > LDPC_SHM_MAX_LLR || out_bytes == 0 || out_bytes > LDPC_SHM_MAX_OUT_BYTES) {
    return 0;
  }
  return 1;
}

// #define gNB_DEBUG_TRACE

#define OAI_LDPC_DECODER_MAX_NUM_LLR 27000 // 26112 // NR_LDPC_NCOL_BG1*NR_LDPC_ZMAX = 68*384
// #define DEBUG_CRC
#ifdef DEBUG_CRC
#define PRINT_CRC_CHECK(a) a
#else
#define PRINT_CRC_CHECK(a)
#endif

#define USE_GPU_FOR_RM_DEINTER 1

gpuStream_t decoderStreams[MAX_NUM_NR_DLSCH_SEGMENTS_PER_LAYER * 4];

int d_array_size = 0;

void launch_deinterleave_i16(int Qm, int E1, int E2, int C, int r_firstE2,int16_t* e, const int16_t* f,gpuStream_t *s,int8_t sidx);
int nr_rate_matching_ldpc_rx_cuda(uint32_t Tbslbrm,
                                  uint8_t BG,
                                  uint16_t Z,
                                  int16_t *d,
                                  int16_t *soft_input,
                                  int8_t *llr_buffer,
                                  uint32_t K,
                                  uint8_t C,
                                  uint8_t rvidx,
                                  uint8_t clear,
                                  uint32_t E1,
                                  uint32_t E2,
                                  uint32_t r_firstE2,
                                  uint32_t F,
                                  uint32_t Foffset,
                                  gpuStream_t *s,
                                  int8_t sidx);

extern int pageable, integrated;
int16_t **harq_d_array;
int16_t *harq_d_array_dev;

void nr_process_decode_segment_cuda(nrLDPC_TB_decoding_parameters_t *segs)
{
  // arg points to RDATA array (nrLDPC_decoding_parameters_t *RDATA)
  DevAssert(segs != NULL);

  if (g_ldpc_use_daemon) {
    const int C = segs->C;
    const int Z = segs->Z;
    const int K = segs->K;
    const int Kprime = K - segs->F;
    const uint32_t total_llrs = (uint32_t)(segs->first_rE2 * segs->E + (C - segs->first_rE2) * segs->E2);
    const uint32_t out_bytes = (uint32_t)C * ((uint32_t)K >> 3);

    pthread_mutex_lock(&g_ldpc_daemon_mutex);
    *segs->processedSegments = 0;

    LdpcShmUeSlot *slot = &g_ldpc_shm_region->slots[g_ldpc_shm_slot];
    slot->BG = segs->BG;
    slot->R = segs->R;
    slot->Qm = segs->Qm;
    slot->rv_index = segs->rv_index;
    slot->d_to_be_cleared = segs->d_to_be_cleared;
    slot->max_iter = segs->max_ldpc_iterations;
    slot->Z = (uint16_t)Z;
    slot->C = (uint16_t)C;
    slot->harq_pid = (uint16_t)segs->harq_unique_pid;
    slot->K = (uint32_t)K;
    slot->F = (uint32_t)segs->F;
    slot->Kprime = (uint32_t)Kprime;
    slot->E1 = (uint32_t)segs->E;
    slot->E2 = (uint32_t)segs->E2;
    slot->r_firstE2 = (uint32_t)segs->first_rE2;
    slot->tbslbrm = segs->tbslbrm;
    slot->total_llrs = total_llrs;
    slot->out_bytes = out_bytes;
    memcpy(slot->llrs, segs->llr, (size_t)total_llrs * sizeof(int16_t));

    uint32_t futex_seq = __atomic_load_n(&slot->done_futex, __ATOMIC_ACQUIRE);
    __atomic_store_n(&slot->state, LDPC_SLOT_SUBMITTED, __ATOMIC_RELEASE);
    __atomic_fetch_add(&g_ldpc_shm_region->doorbell, 1U, __ATOMIC_ACQ_REL);
    ldpc_futex_wake_one(&g_ldpc_shm_region->doorbell);

    while (__atomic_load_n(&slot->state, __ATOMIC_ACQUIRE) != LDPC_SLOT_DONE) {
      if (__atomic_load_n(&g_ldpc_shm_region->running, __ATOMIC_ACQUIRE) == 0U) {
        slot->status = -1;
        break;
      }
      ldpc_futex_wait(&slot->done_futex, futex_seq, 5000000L);
    }

    int ok = (slot->status == 0);
    if (ok) {
      memcpy(segs->c, slot->out_bits, out_bytes);
      int crc_type = crcType(C, segs->A);
      int len_crc = lenWithCrc(C, segs->A);
      for (int r = 0; r < C; ++r) {
        if (!check_crc((uint8_t *)(segs->c + (r * (K >> 3))), len_crc, crc_type)) {
          ok = 0;
          break;
        }
      }
    }
    __atomic_store_n(&slot->state, LDPC_SLOT_IDLE, __ATOMIC_RELEASE);

    if (ok) {
      *segs->processedSegments = C;
      for (int r = 0; r < C; r++)
        segs->decodeSuccess[r] = true;
    } else {
      memset(segs->c, 0, out_bytes);
      for (int r = 0; r < C; r++)
        segs->decodeSuccess[r] = false;
    }
    pthread_mutex_unlock(&g_ldpc_daemon_mutex);
    return;
  }

  // use seg0 as canonical
  const int C = segs->C;
  const int Z = segs->Z;
  const int K = segs->K;
  const int Kprime = K - segs->F;

#ifdef USE_GPU_FOR_RM_DEINTER
  int E1 = segs->E;
  int E2 = segs->E2;
  int r_firstE2 = segs->first_rE2;

  // one of several independent decoder contexts (buffers, stream, graphs): TBs of different slots decode concurrently
  const int ci = ldpc_cuda_ctx_acquire();
  int8_t *const llr_dev = ldpc_cuda_ctx_llr(ci);
  int16_t *const e_dev = ldpc_cuda_ctx_harq_e(ci);
  int16_t *const f_dev = ldpc_cuda_ctx_harq_f(ci);

  *segs->processedSegments = 0;

  // for PCIe GPU copy llrs to device memory
  if (!pageable && !integrated) {
    LOG_D(NR_PHY, "gpuMemcpyAsynch llr->f_dev\n");
    gpuMemcpyAsync_or_fail(f_dev,
                           segs->llr,
                           ((r_firstE2 * E1) + (C - r_firstE2) * E2) * sizeof(int16_t),
                           gpuMemcpyHostToDevice,
                           decoderStreams[ci]);
  }
#if 0
  if (1/*segs->rv_index==2*/)
    for (int r=0;r<C;r++) {
      int roffset = r < r_firstE2 ? r*E1 : ((r_firstE2*E1)+(r-r_firstE2)*E2);
      int E = r < r_firstE2 ? E1 : E2;
      for (int i=0;i<16;i++) {
         printf("f(%d,%d) %d\n",r,i,segs->llr[roffset + i]);
      }
    }
#endif
  LOG_D(NR_PHY, "deinter: e %p llr %p\n", e_dev, pageable || integrated ? segs->llr : f_dev);
  launch_deinterleave_i16(segs->Qm, E1, E2, C, r_firstE2, e_dev, pageable || integrated ? segs->llr : f_dev, decoderStreams, ci);
#if 0
  gpuError_t err;
  if (1/*segs->rv_index == 2*/) {
    int16_t elocal[E2];
    for (int r=0;r<C;r++) {
      int E = r<r_firstE2 ? E1 : E2;
      int r_off = r<r_firstE2 ? (r*E1) : ((r_firstE2*E1) + (r-r_firstE2)*E2);
      gpuMemcpyAsync_or_fail(elocal,&e_dev[r_off],sizeof(elocal),gpuMemcpyDeviceToHost,decoderStreams[ci]);
      for (int i=0;i<E;i++) {
	 if (elocal[i] != segs->llr[r_off + ((i<(E/2)) ? 2*i : (-E+1+2*i))])  { 
            printf("e(%d,%d,%d) %d",r,i,E,elocal[i]);
            printf("(%d**)\n",segs->llr[r_off + ((i<(E/2)) ? 2*i : -E+1+2*i)]); 
	 }
      }
    }
  }
#endif
  // printf("Running RM with id %d, d_to_be_cleared %d, rv_idx %d, Z %d, C %d, E1 %d, E2 %d, F %d,r_firstE2
  // %d\n",segs->harq_unique_pid,segs->d_to_be_cleared,segs->rv_index,Z,C,E1,E2,segs->F,r_firstE2);
#if 0
  if (segs->d_to_be_cleared == 1) err = gpuMemsetAsync(harq_d_array[segs->harq_unique_pid],0,C*68*Z*sizeof(int16_t),decoderStreams[ci]);
  AssertFatal(err==gpuSuccess,"gpuMemsetAsync failed with error %s on harq_d_array[%d] %p for %d bytes\n",gpuGetErrorString(err),segs->harq_unique_pid,harq_d_array[segs->harq_unique_pid],C*68*Z*sizeof(int16_t));
  gpuMemsetAsync(llr_dev,0,C*68*Z*sizeof(int8_t),decoderStreams[ci]);
  AssertFatal(err==gpuSuccess,"gpuMemsetAsync failed on llr_dev %p\n",llr_dev);
#endif
  AssertFatal(segs->harq_unique_pid < d_array_size, "harq_unique_pid %d > %d\n", segs->harq_unique_pid, d_array_size);
  nr_rate_matching_ldpc_rx_cuda(segs->tbslbrm,
                                segs->BG,
                                Z,
                                harq_d_array[segs->harq_unique_pid],
                                e_dev,
                                llr_dev,
                                K,
                                C, // TB segments count
                                segs->rv_index,
                                segs->d_to_be_cleared,
                                E1,
                                E2,
                                r_firstE2,
                                segs->F,
                                Kprime - 2 * Z,
                                decoderStreams,
                                ci);
  // The GPU rate recovery and the decoder place segment r at r * 68 * 384 (fixed maximum stride), not at r * Kc * Z
  const size_t segStride = 68 * 384;
  for (int r = 0; r < C; ++r) {
    gpuMemsetAsync(llr_dev + (size_t)r * segStride, 0, sizeof(int8_t) * 2 * Z, decoderStreams[ci]);
#if 0
     int8_t llr_local[segLen];
     if (r==1 && segs->rv_index==2) {
       gpuMemcpyAsync_or_fail(llr_local,llr_dev+(size_t)r*segLen,sizeof(int8_t)*segLen,gpuMemcpyDeviceToHost,decoderStreams[ci]);
       for (int i=0;i<segLen;i++) printf("llr(%d,%d,%d/%d) %d\n",segs->rv_index,r,i,segLen,llr_local[i]);
     }
#endif
  }

#else // USE_GPU_FOR_RM_DEINTER
  const int Kc = segs->BG == 2 ? 52 : 68;
  const int segLen = Kc * Z; // int16 length; after packing we store int8 [segLen]
  int16_t *z_local = (int16_t *)alloca(sizeof(int16_t) * segLen); // segLen is safe small
  for (int r = 0; r < C; ++r) {
    // deinterleave
    int16_t *harq_e = (int16_t *)alloca(sizeof(int16_t) * segs->segments[r].E);
    //    for (int i=0;i<segs->segments[r].E;i++) printf("llr_in[%d] %d\n",i,segs->segments[r].llr[i]);
    nr_deinterleaving_ldpc(segs->segments[r].E, segs->Qm, harq_e, segs->segments[r].llr);
    //    for (int i=0;i<16;i++) printf("harq_e[%d] %d\n",i,harq_e[i]);
    // rate matching
    if (nr_rate_matching_ldpc_rx(segs->tbslbrm,
                                 segs->BG,
                                 Z,
                                 segs->segments[r].d,
                                 harq_e,
                                 C, // TB segments count
                                 segs->rv_index,
                                 segs->segments[r].d_to_be_cleared,
                                 segs->segments[r].E,
                                 segs->F,
                                 Kprime - 2 * Z)
        == -1) {
      LOG_E(PHY, "rate matching failed seg %d\n", r);
      memset(segs->segments[r].c, 0, K);
      //*rdata->decodeSuccess = false;
      continue; // skip this segment
    }
    segs->segments[r].d_to_be_cleared = false;

    memset(z_local, 0, sizeof(int16_t) * 2 * Z);
    memset(z_local + Kprime, 127, sizeof(int16_t) * segs->F);
    memcpy(z_local + 2 * Z, segs->segments[r].d, (size_t)(Kprime - 2 * Z) * sizeof(int16_t));
    memcpy(z_local + K, segs->segments[r].d + (K - 2 * Z), (size_t)(Kc * Z - K) * sizeof(int16_t));

    // pack int16 -> int8 into llrBuffer[r * segLen]
    simde__m128i *pv = (simde__m128i *)z_local;
    simde__m128i *pl = (simde__m128i *)(llrBuffer + (size_t)r * segLen);
    int vecCount = ((Kc * Z) >> 4);
    for (int j = 0, idx = 0; j < vecCount; ++j, idx += 2) {
      pl[j] = simde_mm_packs_epi16(pv[idx], pv[idx + 1]);
    }
  }
#endif

  start_single_meas(&segs->ts_ldpc_decode[0]);

  t_nrLDPC_dec_params decParams = {.check_crc = check_crc};
  decParams.Z = Z;
  decParams.R = segs->R;
  decParams.BG = segs->BG;
  decParams.crc_type = crcType(C, segs->A);
  decParams.Kprime = lenWithCrc(C, segs->A);
  decParams.n_segments = C;
  decParams.outMode = nrLDPC_outMode_BIT;
  decParams.numMaxIter = segs->max_ldpc_iterations;

  LOG_D(NR_PHY, "decoder (llr %p): %d segments, Z %d, R %d \n", segs->llr, C, Z, segs->R);

  // as the CPU decoder: per code block, the output if it passed its CRC, else zeros. segs->abort_decode is not used: the
  // decoder always runs to the end of the code blocks' early termination or iteration budget.
  bool passed[MAX_NUM_NR_DLSCH_SEGMENTS_PER_LAYER * 4];
  *segs->processedSegments = LDPCdecoder_cuda_ctx(ci, &decParams, segs->c, passed);
  stop_single_meas(&segs->ts_ldpc_decode[0]);
  for (int r = 0; r < C; r++) {
    segs->decodeSuccess[r] = passed[r];
    if (!passed[r])
      memset(segs->c + r * (K >> 3), 0, K >> 3);
  }
  LOG_D(NR_PHY, "%d/%d code blocks decoded\n", *segs->processedSegments, C);
  ldpc_cuda_ctx_release(ci);
}

void LDPCint_rm_init(int max_num_pxsch)
{
  LOG_I(NR_PHY, "RM init for %d pxsch\n", max_num_pxsch);
  LOG_I(NR_PHY, "Allocating device array for harq_d\n");
  harq_d_array = malloc(sizeof(int16_t *) * max_num_pxsch);
  harq_d_array_dev = gpuMalloc_or_fail(sizeof(int16_t *) * max_num_pxsch);
  LOG_I(PHY, "Allocated %ld bytes for harq_d_array_dev @ %p\n", sizeof(int16_t *) * max_num_pxsch, harq_d_array_dev);
  for (int i = 0; i < max_num_pxsch; i++) {
    harq_d_array[i] = gpuMalloc_or_fail(MAX_NUM_NR_DLSCH_SEGMENTS_PER_LAYER * 4 * OAI_LDPC_DECODER_MAX_NUM_LLR * sizeof(int16_t));
    LOG_I(PHY,
          "Allocating %ld bytes for harq_d_array[%d] @ %p\n",
          MAX_NUM_NR_DLSCH_SEGMENTS_PER_LAYER * 4 * OAI_LDPC_DECODER_MAX_NUM_LLR * sizeof(int16_t),
          i,
          harq_d_array[i]);
  }
  const gpuError_t err = gpuMemcpy(harq_d_array_dev, harq_d_array, sizeof(int16_t *) * max_num_pxsch, gpuMemcpyHostToDevice);
  AssertFatal(err == gpuSuccess, "GPU error (harq_d_array_dev): %s\n", gpuGetErrorString(err));
  d_array_size = max_num_pxsch;
}

extern void LDPCinit_cuda(void);
extern void cuda_support_init();

int32_t nrLDPC_coding_init_cuda(int max_num_pxsch)
{
  if (nrLDPC_daemon_try_attach()) {
    return 0;
  }
  cuda_support_init();

  LDPCinit_cuda();
  LDPCint_rm_init(max_num_pxsch);
  ldpc_cuda_ctx_init();
  return 0;
}

void LDPCshutdown_cuda(void);

int32_t nrLDPC_coding_shutdown_cuda(void)
{
  if (g_ldpc_use_daemon) {
    if (g_ldpc_shm_region && g_ldpc_shm_slot >= 0) {
      g_ldpc_shm_region->slots[g_ldpc_shm_slot].pid = 0;
      __atomic_store_n(&g_ldpc_shm_region->slots[g_ldpc_shm_slot].state, LDPC_SLOT_FREE, __ATOMIC_RELEASE);
      munmap(g_ldpc_shm_region, sizeof(LdpcShmRegion));
    }
    if (g_ldpc_shm_fd >= 0) close(g_ldpc_shm_fd);
    g_ldpc_shm_region = NULL;
    g_ldpc_shm_fd = -1;
    g_ldpc_shm_slot = -1;
    g_ldpc_use_daemon = 0;
    return 0;
  }
  ldpc_cuda_ctx_shutdown(); // before LDPCshutdown_cuda(), which destroys the decoder streams
  LDPCshutdown_cuda();
  return 0;
}
