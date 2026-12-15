/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 *
 * Shared GPU worker daemon for batched PDCCH Polar SC decoding across many OAI UE processes.
 * Owns a single CUDA/HIP context and cross-UE batches ready slots into one GPU kernel launch.
 */

#include "PHY/gpu_compat.h"
#include "nrPolar_shm_protocol.h"
#include "gpu_daemon_common.h"
#include "PHY/gold.h"
#include "PHY/oai_oru_fd_shm.h"
#include "openair1/PHY/CODING/nrLDPC_decoder/nrLDPC_types.h"
#include "nrLDPC_CUDA_shared_param.h"
#include "nrLDPC_shm_protocol.h"

#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern "C" {
void launch_deinterleave_i16(int Qm, int E1, int E2, int C, int r_firstE2, int16_t *e, const int16_t *f, gpuStream_t *s, int8_t sidx);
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
void nrLDPC_decoder_cuda_NormalExecute(ldpc_cuda_bridge_t *buffer,
                                       uint32_t numLLR,
                                       int8_t *cnProcBuf,
                                       int8_t *bnProcBuf,
                                       int8_t *llrRes,
                                       int8_t *llrProcBuf,
                                       uint32_t Z,
                                       uint32_t K,
                                       uint8_t BG,
                                       uint8_t R,
                                       uint8_t numMaxIter,
                                       uint8_t n_segments,
                                       e_nrLDPC_outMode outMode,
                                       gpuStream_t *streams,
                                       uint8_t CudaStreamIdx,
                                       gpuEvent_t *doneEvent);
}

#define DAEMON_MAX_BATCH 16384
#define DAEMON_MAX_FFT_TASKS 2048
#define DAEMON_MAX_CHEST_TASKS 4096
#define DAEMON_MAX_LLR_ELEMS (DAEMON_MAX_CHEST_TASKS * 2500)

#if defined(GPU_USE_HIP)
#define polar_syncwarp() __syncthreads()
#define polar_shfl_down(v, off) __shfl_down(v, off)
#define polar_shfl_bcast(v, src) __shfl(v, src)
#define polar_event_create(e) hipEventCreateWithFlags((e), hipEventDisableTiming)
#define polar_event_query(e) hipEventQuery(e)
#define polar_event_destroy(e) hipEventDestroy(e)
#define POLAR_ERR_NOT_READY hipErrorNotReady
#else
#define polar_syncwarp() __syncwarp()
#define polar_shfl_down(v, off) __shfl_down_sync(0xffffffffU, v, off)
#define polar_shfl_bcast(v, src) __shfl_sync(0xffffffffU, v, src)
#define polar_event_create(e) cudaEventCreateWithFlags((e), cudaEventDisableTiming)
#define polar_event_query(e) cudaEventQuery(e)
#define polar_event_destroy(e) cudaEventDestroy(e)
#define POLAR_ERR_NOT_READY cudaErrorNotReady
#endif

volatile sig_atomic_t g_stop = 0;

static void handle_sig(int) { g_stop = 1; }

static __device__ __forceinline__ int16_t polar_f_op(int16_t a, int16_t b)
{
  int16_t maska = a >> 15;
  int16_t maskb = b >> 15;
  int16_t absa = (a + maska) ^ maska;
  int16_t absb = (b + maskb) ^ maskb;
  if (absa < 0) absa = 32767;
  if (absb < 0) absb = 32767;
  int16_t minabs = (absa < absb) ? absa : absb;
  return ((maska ^ maskb) == 0) ? minabs : (int16_t)(-minabs);
}

static __device__ __forceinline__ int16_t polar_g_op(int16_t a, int16_t b, uint8_t u_l)
{
  int32_t res = (u_l == 0) ? ((int32_t)b + (int32_t)a) : ((int32_t)b - (int32_t)a);
  if (res > 32767) res = 32767;
  if (res < -32768) res = -32768;
  return (int16_t)res;
}

static __device__ __forceinline__ int16_t polar_g_zero_op(int16_t a, int16_t b)
{
  int32_t res = (int32_t)b + (int32_t)a;
  if (res > 32767) res = 32767;
  if (res < -32768) res = -32768;
  return (int16_t)res;
}

static __device__ __forceinline__ uint32_t gpu_crc24c(const uint32_t *crc24cTable, const uint8_t *inptr, int bitlen)
{
  int octetlen = bitlen >> 3;
  int resbit = bitlen & 7;
  uint32_t crc = 0;
  while (octetlen-- > 0) {
    crc = (crc << 8) ^ crc24cTable[(*inptr++) ^ (crc >> 24)];
  }
  if (resbit > 0) {
    crc = (crc << resbit) ^ crc24cTable[((*inptr) >> (8 - resbit)) ^ (crc >> (32 - resbit))];
  }
  return crc;
}

#define DAEMON_WARPS_PER_BLOCK 4

struct DaemonCandOut {
  uint64_t payload;
  uint32_t crc_xor;
  uint32_t pad;
};

struct DaemonFftTask {
  uint32_t time_offset;   // offset in int16 pairs (c16_t) into d_rx_time
  uint32_t freq_offset;   // offset in int16 pairs (c16_t) into d_rx_freq
  uint16_t rot_idx;       // symbol + (slot % slots_per_subframe) * symbols_per_slot
  uint8_t is_freq_domain; // 1 = input is already n_rb_dl*12 REs in PRB order (skip FFT + rotation)
  uint8_t pad;
};

struct DaemonChestTask {
  uint32_t freq_offset;      // offset in c16_t into d_rx_freq (used when fd_sym_ptr == nullptr)
  uint32_t llr_out_offset;   // offset in c16_t into d_pdcch_llr
  const int16_t *fd_sym_ptr; // zero-copy GPU pointer directly into /oai_oru_fd (or nullptr)
  const uint64_t *fd_rb_mask; // zero-copy GPU pointer to OAI_FD_SHM_RB_WORDS bitmask (or nullptr)
  uint16_t n_rb;
  uint16_t rb_offset;
  uint16_t dmrs_ref;
  uint16_t bwp_start;
  int16_t dmrs_gold_idx;
  uint8_t freq_dom[6];
};

struct DaemonFusedCandDesc {
  uint32_t llr_base;  // offset in c16_t into d_pdcch_llr for (ss, occ)
  uint16_t param_idx;
  int16_t gold_idx;   // -1 = no unscrambling, >=0 = index into d_gold_seqs
  uint16_t reg_llr_offset[POLAR_GPU_MAX_REGS_PER_CAND];
};

static __device__ __forceinline__ int16_t clamp_i16(int32_t v)
{
  if (v > 32767) return 32767;
  if (v < -32768) return -32768;
  return (int16_t)v;
}

static __device__ __forceinline__ uint32_t gpu_bitrev(uint32_t x, int bits)
{
  return __brev(x) >> (32 - bits);
}

__global__ void pdcch_ofdm_fft_kernel(const int16_t *__restrict__ rx_time,
                                      int16_t *__restrict__ rx_freq,
                                      const DaemonFftTask *__restrict__ tasks,
                                      const PolarCellFepConfig *__restrict__ fep,
                                      int num_tasks)
{
  const int tid = threadIdx.x;
  const int bidx = blockIdx.x;
  if (bidx >= num_tasks) return;

  const DaemonFftTask task = tasks[bidx];
  const int N = fep->ofdm_symbol_size;
  if (task.is_freq_domain) {
    const int nbins = (int)fep->n_rb_dl * 12;
    const int16_t *__restrict__ in = rx_time + (size_t)task.time_offset * 2U;
    int16_t *__restrict__ out = rx_freq + (size_t)task.freq_offset * 2U;
    for (int idx = tid; idx < nbins; idx += blockDim.x) {
      out[idx * 2] = in[idx * 2];
      out[idx * 2 + 1] = in[idx * 2 + 1];
    }
    return;
  }
  const int R = (N == 768 || N == 1536) ? 3 : 1;
  const int M = N / R;
  const int log2M = 31 - __clz(M);

  __shared__ float s_re[POLAR_GPU_MAX_FFT];
  __shared__ float s_im[POLAR_GPU_MAX_FFT];
  __shared__ float o_re[POLAR_GPU_MAX_FFT];
  __shared__ float o_im[POLAR_GPU_MAX_FFT];

  const int16_t *__restrict__ in = rx_time + (size_t)task.time_offset * 2U;

  // Load with stride R and bit-reverse within each length-M sub-FFT
  for (int idx = tid; idx < N; idx += blockDim.x) {
    int r = idx / M;
    int m = idx - r * M;
    int src = r + R * m;
    int dst = r * M + (int)gpu_bitrev((uint32_t)m, log2M);
    s_re[dst] = (float)in[src * 2];
    s_im[dst] = (float)in[src * 2 + 1];
  }
  __syncthreads();

  // Radix-2 DIT stages for all R sub-FFTs in parallel
  const float two_pi = 6.28318530717958647692f;
  for (int len = 2; len <= M; len <<= 1) {
    int half = len >> 1;
    int total_bf = R * (M >> 1);
    float ang_step = -two_pi / (float)len;
    for (int bf = tid; bf < total_bf; bf += blockDim.x) {
      int r = bf / (M >> 1);
      int local_bf = bf - r * (M >> 1);
      int grp = local_bf / half;
      int j = local_bf - grp * half;
      int i0 = r * M + grp * len + j;
      int i1 = i0 + half;
      float c, s;
      __sincosf(ang_step * (float)j, &s, &c);
      float tr = s_re[i1] * c - s_im[i1] * s;
      float ti = s_re[i1] * s + s_im[i1] * c;
      float ur = s_re[i0];
      float ui = s_im[i0];
      s_re[i0] = ur + tr;
      s_im[i0] = ui + ti;
      s_re[i1] = ur - tr;
      s_im[i1] = ui - ti;
    }
    __syncthreads();
  }

  // Radix-3 combine if R == 3, otherwise copy
  if (R == 3) {
    const float w3_re = -0.5f;
    const float w3_im = -0.86602540378443864676f;  // -sqrt(3)/2
    for (int k = tid; k < M; k += blockDim.x) {
      float x0r = s_re[k], x0i = s_im[k];
      float c1, s1, c2, s2;
      __sincosf(-two_pi * (float)k / (float)N, &s1, &c1);
      __sincosf(-two_pi * (float)(2 * k) / (float)N, &s2, &c2);
      float x1r = s_re[M + k] * c1 - s_im[M + k] * s1;
      float x1i = s_re[M + k] * s1 + s_im[M + k] * c1;
      float x2r = s_re[2 * M + k] * c2 - s_im[2 * M + k] * s2;
      float x2i = s_re[2 * M + k] * s2 + s_im[2 * M + k] * c2;

      float sum12r = x1r + x2r;
      float sum12i = x1i + x2i;
      float dif12r = x1r - x2r;
      float dif12i = x1i - x2i;

      o_re[k] = x0r + sum12r;
      o_im[k] = x0i + sum12i;

      float mid_r = x0r + w3_re * sum12r;
      float mid_i = x0i + w3_re * sum12i;
      // w3_im * j * (x1 - x2) = (-w3_im * dif12i, +w3_im * dif12r)
      o_re[k + M] = mid_r - w3_im * dif12i;
      o_im[k + M] = mid_i + w3_im * dif12r;
      o_re[k + 2 * M] = mid_r + w3_im * dif12i;
      o_im[k + 2 * M] = mid_i - w3_im * dif12r;
    }
    __syncthreads();
  }

  const float *__restrict__ freq_re = (R == 3) ? o_re : s_re;
  const float *__restrict__ freq_im = (R == 3) ? o_im : s_im;
  const float inv_sqrt_N = rsqrtf((float)N);
  const int nbins = fep->n_rb_dl * 12;
  const int half = nbins >> 1;
  const int32_t rot_r = (int32_t)fep->symbol_rotation[task.rot_idx][0];
  const int32_t rot_i = -(int32_t)fep->symbol_rotation[task.rot_idx][1];
  int16_t *__restrict__ out = rx_freq + (size_t)task.freq_offset * 2U;

  for (int k = tid; k < nbins; k += blockDim.x) {
    int fidx = (k < half) ? (N - half + k) : (k - half);
    int32_t xr = (int32_t)clamp_i16(__float2int_rn(freq_re[fidx] * inv_sqrt_N));
    int32_t xi = (int32_t)clamp_i16(__float2int_rn(freq_im[fidx] * inv_sqrt_N));

    // rotate_cpx_vector(rxdataF, conj(rot), 15)
    int32_t rr = (xr * rot_r - xi * rot_i) >> 15;
    int32_t ri = (xr * rot_i + xi * rot_r) >> 15;

    // mult_cpx_vector(rxdataF, timeshift_rotation, 15)
    int32_t sr = (int32_t)fep->timeshift_rotation[k][0];
    int32_t si = (int32_t)fep->timeshift_rotation[k][1];
    int32_t fr = (rr * sr - ri * si) >> 15;
    int32_t fi = (rr * si + ri * sr) >> 15;

    out[k * 2] = clamp_i16(fr);
    out[k * 2 + 1] = clamp_i16(fi);
  }
}

__global__ void pdcch_chest_llr_kernel(const int16_t *__restrict__ rx_freq,
                                       int16_t *__restrict__ pdcch_llr,
                                       const DaemonChestTask *__restrict__ tasks,
                                       const uint32_t *__restrict__ gold_seqs,
                                       int num_tasks)
{
  const int tid = threadIdx.x;
  const int bidx = blockIdx.x;
  if (bidx >= num_tasks) return;

  const DaemonChestTask task = tasks[bidx];
  const bool is_empty_sym = (task.fd_sym_ptr == reinterpret_cast<const int16_t *>(1));
  const int16_t *__restrict__ rxF = (task.fd_sym_ptr && !is_empty_sym)
                                        ? task.fd_sym_ptr
                                        : (rx_freq + (size_t)task.freq_offset * 2U);
  const uint32_t *__restrict__ gseq = gold_seqs + (size_t)task.dmrs_gold_idx * POLAR_GPU_GOLD_WORDS;

  __shared__ int16_t s_ch_r[276];
  __shared__ int16_t s_ch_i[276];
  __shared__ uint64_t s_rb_rx_pwr[276];
  __shared__ uint16_t s_active_rbs[276];
  __shared__ int s_num_active;
  __shared__ uint64_t s_pwr[256];
  __shared__ uint64_t s_rx_pwr[256];

  // 1. Estimate channel per RB across 0 .. n_rb - 1 (exact CH_INTERP==0 + filt16a_1)
  if (!is_empty_sym) {
    const int coreset_sc0 = (task.bwp_start + task.rb_offset) * 12;
    const int pil_base = (task.dmrs_ref + task.rb_offset) * 3;
    const int16_t mod_r[4] = {23170, 23170, -23170, -23170};
    const int16_t mod_i[4] = {-23170, 23170, -23170, 23170};
    const int swap2[4] = {0, 2, 1, 3};

    for (int rb = tid; rb < (int)task.n_rb; rb += blockDim.x) {
      if (task.fd_rb_mask) {
        uint32_t abs_rb = (uint32_t)(task.bwp_start + task.rb_offset + rb);
        if ((task.fd_rb_mask[abs_rb >> 6] & (1ULL << (abs_rb & 63U))) == 0ULL) {
          s_ch_r[rb] = 0;
          s_ch_i[rb] = 0;
          s_rb_rx_pwr[rb] = 0;
          continue;
        }
      }
      int32_t sum_r = 0, sum_i = 0;
      uint64_t rb_rx_pwr = 0;
      int k0 = coreset_sc0 + rb * 12 + 1;
      for (int p = 0; p < 3; ++p) {
        int gidx = pil_base + rb * 3 + p;
        uint32_t word = gseq[gidx >> 4];
        uint32_t bits2 = (word >> ((gidx & 15) * 2)) & 3U;
        int midx = swap2[bits2];
        int32_t pr = (int32_t)mod_r[midx];
        int32_t pi = (int32_t)mod_i[midx];
        int32_t xr = (int32_t)rxF[(k0 + p * 4) * 2];
        int32_t xi = (int32_t)rxF[(k0 + p * 4) * 2 + 1];
        rb_rx_pwr += (uint64_t)(xr * xr + xi * xi);
        sum_r += (pr * xr - pi * xi) >> 15;
        sum_i += (pr * xi + pi * xr) >> 15;
      }
      // avg 3 pilots then multiply by filt16a_1 (16384 in Q15 => >> 1)
      s_ch_r[rb] = (int16_t)((sum_r / 3) >> 1);
      s_ch_i[rb] = (int16_t)((sum_i / 3) >> 1);
      s_rb_rx_pwr[rb] = rb_rx_pwr;
    }
  }

  // Build active RB list matching nr_pdcch_extract_rbs_single
  if (tid == 0) {
    int cnt = 0;
    int start = task.rb_offset / 6;
    int size = task.n_rb / 6;
    for (int rbg = start; rbg < start + size; ++rbg) {
      if ((task.freq_dom[rbg >> 3] & (1 << (7 - (rbg & 7)))) == 0) continue;
      for (int r = 0; r < 6; ++r) {
        s_active_rbs[cnt++] = (uint16_t)(rbg * 6 + r);
      }
    }
    s_num_active = cnt;
  }
  __syncthreads();

  if (is_empty_sym) {
    int16_t *__restrict__ out = pdcch_llr + (size_t)task.llr_out_offset * 2U;
    const int total_re = s_num_active * 9;
    for (int i = tid; i < total_re; i += blockDim.x) {
      out[i * 2] = 0;
      out[i * 2 + 1] = 0;
    }
    return;
  }

  // 2. Compute channel power average (nr_channel_level) -> log2_maxh
  const int num_active = s_num_active;
  uint64_t pwr = 0;
  uint64_t rx_pwr = 0;
  for (int idx = tid; idx < num_active; idx += blockDim.x) {
    // Note: in nr_pdcch_extract_rbs_single, dl_ch0 advances by 12 per active RB (idx)
    int32_t hr = (int32_t)s_ch_r[idx];
    int32_t hi = (int32_t)s_ch_i[idx];
    pwr += (uint64_t)(hr * hr + hi * hi) * 9ULL;
    rx_pwr += s_rb_rx_pwr[idx];
  }
  s_pwr[tid] = pwr;
  s_rx_pwr[tid] = rx_pwr;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off) {
      s_pwr[tid] += s_pwr[tid + off];
      s_rx_pwr[tid] += s_rx_pwr[tid + off];
    }
    __syncthreads();
  }
  int16_t *__restrict__ out = pdcch_llr + (size_t)task.llr_out_offset * 2U;
  const int total_re = num_active * 9;
  // Stage-1 DMRS coherence gate (computed over the exact same num_active RBs):
  // Pure AWGN has 4*s_pwr[0] / s_rx_pwr[0] ~= 1.00; active PDCCH has ratio ~= 1.56..3.00.
  // Threshold 4*s_pwr[0]*100 < 135*s_rx_pwr[0] (ratio < 1.35) safely gates empty CORESETs.
  if (s_pwr[0] == 0ULL || (s_pwr[0] * 400ULL < s_rx_pwr[0] * 135ULL)) {
    for (int i = tid; i < total_re; i += blockDim.x) {
      out[i * 2] = 0;
      out[i * 2 + 1] = 0;
    }
    return;
  }
  uint32_t avg = (task.n_rb > 0) ? (uint32_t)(s_pwr[0] / (uint64_t)(task.n_rb * 9U)) : 1U;
  int log2_avg = (avg == 0U) ? 0 : (32 - __clz(avg));
  const int shift = (log2_avg / 2) + 5;

  // 3. Channel compensation + QPSK LLR clipping [-32, 31]
  const int valid_re[9] = {0, 2, 3, 4, 6, 7, 8, 10, 11};
  for (int i = tid; i < total_re; i += blockDim.x) {
    int idx = i / 9;
    int re_pos = valid_re[i - idx * 9];
    int c_rb = (int)s_active_rbs[idx];
    if (task.fd_rb_mask) {
      uint32_t abs_rb = (uint32_t)(c_rb + task.bwp_start);
      if ((task.fd_rb_mask[abs_rb >> 6] & (1ULL << (abs_rb & 63U))) == 0ULL) {
        out[i * 2] = 0;
        out[i * 2 + 1] = 0;
        continue;
      }
    }
    int sc = (c_rb + task.bwp_start) * 12 + re_pos;
    int32_t xr = (int32_t)rxF[sc * 2];
    int32_t xi = (int32_t)rxF[sc * 2 + 1];
    int32_t hr = (int32_t)s_ch_r[idx];
    int32_t hi = (int32_t)s_ch_i[idx];
    // conj(h) * rx >> shift
    int32_t cr = (xr * hr + xi * hi) >> shift;
    int32_t ci = (xi * hr - xr * hi) >> shift;
    if (cr > 31) cr = 31;
    if (cr < -32) cr = -32;
    if (ci > 31) ci = 31;
    if (ci < -32) ci = -32;
    out[i * 2] = (int16_t)cr;
    out[i * 2 + 1] = (int16_t)ci;
  }
}

__global__ void polar_daemon_fused_kernel(const int16_t *__restrict__ pdcch_llr,
                                          const DaemonFusedCandDesc *__restrict__ descs,
                                          DaemonCandOut *__restrict__ outs,
                                          const PolarDciParamGpu *__restrict__ params,
                                          const uint32_t *__restrict__ gold_seqs,
                                          const uint32_t *__restrict__ crc24cTable,
                                          int num_candidates)
{
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int cand_idx = blockIdx.x * DAEMON_WARPS_PER_BLOCK + warp_id;
  if (cand_idx >= num_candidates) return;

  const DaemonFusedCandDesc *__restrict__ desc = &descs[cand_idx];
  const PolarDciParamGpu *__restrict__ p = &params[desc->param_idx];
  const uint32_t *__restrict__ gseq = (desc->gold_idx >= 0) ? (gold_seqs + (size_t)desc->gold_idx * POLAR_GPU_GOLD_WORDS) : nullptr;
  const int16_t *__restrict__ base_llr = pdcch_llr + (size_t)desc->llr_base * 2U;

  const int N = p->N;
  const int E = p->E;

  __shared__ int16_t s_alpha[DAEMON_WARPS_PER_BLOCK][2 * POLAR_GPU_MAX_N];
  __shared__ uint8_t s_beta_l[DAEMON_WARPS_PER_BLOCK][2 * POLAR_GPU_MAX_N];
  __shared__ uint8_t s_beta_r[DAEMON_WARPS_PER_BLOCK][2 * POLAR_GPU_MAX_N];
  __shared__ uint8_t s_u_bits[DAEMON_WARPS_PER_BLOCK][POLAR_GPU_MAX_N];

  int16_t *alpha = s_alpha[warp_id];
  uint8_t *beta_l = s_beta_l[warp_id];
  uint8_t *beta_r = s_beta_r[warp_id];
  uint8_t *u_bits = s_u_bits[warp_id];

  int16_t *root_alpha = alpha + N;
  const int16_t init_val = p->shortening ? 32767 : 0;
  for (int i = lane; i < N; i += 32) {
    u_bits[i] = 0;
    root_alpha[i] = init_val;
  }
  polar_syncwarp();

  uint32_t sum_abs = 0;
  if (E >= N) {
    for (int base = 0; base < E; base += N) {
      int end = (base + N < E) ? (base + N) : E;
      for (int i = base + lane; i < end; i += 32) {
        int reg = i / 18;
        int rem = i - reg * 18;
        int16_t v = base_llr[(size_t)desc->reg_llr_offset[reg] * 2U + rem];
        sum_abs += (uint32_t)(v < 0 ? -v : v);
        if (gseq && ((gseq[i >> 5] >> (i & 31)) & 1U)) v = (int16_t)(-v);
        root_alpha[p->rmp[i]] = (int16_t)(root_alpha[p->rmp[i]] + v);
      }
      polar_syncwarp();
    }
  } else {
    for (int i = lane; i < E; i += 32) {
      int reg = i / 18;
      int rem = i - reg * 18;
      int16_t v = base_llr[(size_t)desc->reg_llr_offset[reg] * 2U + rem];
      sum_abs += (uint32_t)(v < 0 ? -v : v);
      if (gseq && ((gseq[i >> 5] >> (i & 31)) & 1U)) v = (int16_t)(-v);
      root_alpha[p->rmp[i]] = v;
    }
    polar_syncwarp();
  }

  // Stage-2 CCE LLR-energy gate: warp-reduce sum(|v|); skip Polar SC tree on empty CCEs (mean |LLR| < 3)
  for (int off = 16; off > 0; off >>= 1) {
    sum_abs += polar_shfl_down(sum_abs, off);
  }
  uint32_t total_abs = polar_shfl_bcast(sum_abs, 0);
  if (total_abs < (uint32_t)(E * 3)) {
    if (lane == 0) {
      outs[cand_idx].payload = 0;
      outs[cand_idx].crc_xor = 0xFFFFFFFFU;
    }
    return;
  }

  const int num_ops = p->num_ops;
  for (int idx = 0; idx < num_ops; ++idx) {
    const PolarOp op = p->ops[idx];
    const int sz = 1 << (op.level - 1);

    if (op.op == POLAR_OP_F) {
      const int16_t *src = alpha + (sz << 1);
      int16_t *dst = alpha + sz;
      for (int i = lane; i < sz; i += 32) {
        dst[i] = polar_f_op(src[i], src[i + sz]);
      }
      if (sz == 1 && lane == 0) {
        uint8_t bit = (uint8_t)(dst[0] <= 0);
        beta_l[1] = bit;
        u_bits[op.first_leaf] = bit;
      }
      polar_syncwarp();
    } else if (op.op == POLAR_OP_G) {
      const int16_t *src = alpha + (sz << 1);
      int16_t *dst = alpha + sz;
      if (op.flags & 1) {
        for (int i = lane; i < sz; i += 32) {
          dst[i] = polar_g_zero_op(src[i], src[i + sz]);
        }
      } else {
        const uint8_t *bl = beta_l + sz;
        for (int i = lane; i < sz; i += 32) {
          dst[i] = polar_g_op(src[i], src[i + sz], bl[i]);
        }
      }
      if (sz == 1 && lane == 0) {
        uint8_t bit = (uint8_t)(dst[0] <= 0);
        beta_r[1] = bit;
        u_bits[op.first_leaf + 1] = bit;
      }
      polar_syncwarp();
    } else if (op.op == POLAR_OP_BETA) {
      const uint8_t *sr = beta_r + sz;
      uint8_t *dst = (op.flags & 2) ? (beta_r + (sz << 1)) : (beta_l + (sz << 1));
      if (op.flags & 1) {
        for (int i = lane; i < sz; i += 32) {
          uint8_t r = sr[i];
          dst[i] = r;
          dst[i + sz] = r;
        }
      } else {
        const uint8_t *sl = beta_l + sz;
        for (int i = lane; i < sz; i += 32) {
          uint8_t r = sr[i];
          dst[i] = sl[i] ^ r;
          dst[i + sz] = r;
        }
      }
      polar_syncwarp();
    } else if (op.op == POLAR_OP_REP) {
      const int node_sz = 1 << op.level;
      const int16_t *src = alpha + node_sz;
      uint8_t *dst = (op.flags & 2) ? (beta_r + node_sz) : (beta_l + node_sz);
      int32_t sum = 0;
      for (int i = lane; i < node_sz; i += 32) {
        sum += (int32_t)src[i];
      }
      for (int off = 16; off > 0; off >>= 1) {
        sum += polar_shfl_down(sum, off);
      }
      uint8_t bit = (uint8_t)(polar_shfl_bcast(sum, 0) <= 0);
      for (int i = lane; i < node_sz; i += 32) {
        dst[i] = bit;
      }
      if (lane == 0) {
        u_bits[op.first_leaf + node_sz - 1] = bit;
      }
      polar_syncwarp();
    } else if (op.op == POLAR_OP_RATE1) {
      const int node_sz = 1 << op.level;
      const int16_t *src = alpha + node_sz;
      uint8_t *dst = (op.flags & 2) ? (beta_r + node_sz) : (beta_l + node_sz);
      uint8_t *u_dst = u_bits + op.first_leaf;
      for (int i = lane; i < node_sz; i += 32) {
        uint8_t b = (uint8_t)(src[i] <= 0);
        dst[i] = b;
        u_dst[i] = b;
      }
      polar_syncwarp();
      for (int step = 1; step < node_sz; step <<= 1) {
        for (int i = lane; i < node_sz; i += 32) {
          if ((i & step) == 0) {
            u_dst[i] ^= u_dst[i + step];
          }
        }
        polar_syncwarp();
      }
    } else if (op.op == POLAR_OP_SPC) {
      const int node_sz = 1 << op.level;
      const int16_t *src = alpha + node_sz;
      uint8_t *dst = (op.flags & 2) ? (beta_r + node_sz) : (beta_l + node_sz);
      uint8_t *u_dst = u_bits + op.first_leaf;
      uint32_t par = 0;
      int32_t min_abs = 0x7fffffff;
      int32_t min_idx = 0;
      for (int i = lane; i < node_sz; i += 32) {
        int16_t v = src[i];
        uint8_t b = (uint8_t)(v <= 0);
        dst[i] = b;
        u_dst[i] = b;
        par ^= b;
        int32_t av = (v < 0) ? -(int32_t)v : (int32_t)v;
        if (av < min_abs) {
          min_abs = av;
          min_idx = i;
        }
      }
      for (int off = 16; off > 0; off >>= 1) {
        par ^= polar_shfl_down(par, off);
        int32_t o_abs = polar_shfl_down(min_abs, off);
        int32_t o_idx = polar_shfl_down(min_idx, off);
        if (o_abs < min_abs || (o_abs == min_abs && o_idx < min_idx)) {
          min_abs = o_abs;
          min_idx = o_idx;
        }
      }
      if (lane == 0 && (par & 1U)) {
        dst[min_idx] ^= 1;
        u_dst[min_idx] ^= 1;
      }
      polar_syncwarp();
      for (int step = 1; step < node_sz; step <<= 1) {
        for (int i = lane; i < node_sz; i += 32) {
          if ((i & step) == 0) {
            u_dst[i] ^= u_dst[i + step];
          }
        }
        polar_syncwarp();
      }
    }
  }

  if (lane == 0) {
    uint64_t B0 = 0;
    uint64_t B1 = 0;
    const int K = p->K;
    int k = 0;
    for (int i = 0; i < N; ++i) {
      if (p->info_pat[i] == 1) {
        int targetBit = K - 1 - p->il_pat[k];
        if (targetBit < 64) {
          B0 |= ((uint64_t)u_bits[i]) << targetBit;
        } else {
          B1 |= ((uint64_t)u_bits[i]) << (targetBit - 64);
        }
        k++;
      }
    }

    const int len = p->payloadBits;
    const uint32_t rxcrc = (uint32_t)(B0 & 0xffffffU);
    uint64_t Ar = 0;
    uint32_t crc = 0;

    if (len <= 32) {
      Ar = (uint32_t)(B0 >> 24);
      uint8_t A32_flip[7];
      A32_flip[0] = 0xff;
      A32_flip[1] = 0xff;
      A32_flip[2] = 0xff;
      uint32_t Aprime = (uint32_t)(Ar << (32 - len));
      A32_flip[3] = (uint8_t)(Aprime >> 24);
      A32_flip[4] = (uint8_t)(Aprime >> 16);
      A32_flip[5] = (uint8_t)(Aprime >> 8);
      A32_flip[6] = (uint8_t)(Aprime);
      crc = (gpu_crc24c(crc24cTable, A32_flip, 24 + len) >> 8) & 0xffffffU;
    } else {
      Ar = (B0 >> 24) | (B1 << 40);
      uint8_t A64_flip[11];
      A64_flip[0] = 0xff;
      A64_flip[1] = 0xff;
      A64_flip[2] = 0xff;
      uint64_t Aprime = Ar << (64 - len);
      A64_flip[3] = (uint8_t)(Aprime >> 56);
      A64_flip[4] = (uint8_t)(Aprime >> 48);
      A64_flip[5] = (uint8_t)(Aprime >> 40);
      A64_flip[6] = (uint8_t)(Aprime >> 32);
      A64_flip[7] = (uint8_t)(Aprime >> 24);
      A64_flip[8] = (uint8_t)(Aprime >> 16);
      A64_flip[9] = (uint8_t)(Aprime >> 8);
      A64_flip[10] = (uint8_t)(Aprime);
      crc = (gpu_crc24c(crc24cTable, A64_flip, 24 + len) >> 8) & 0xffffffU;
    }

    outs[cand_idx].payload = Ar;
    outs[cand_idx].crc_xor = crc ^ rxcrc;
  }
}

static gpuError_t init_crc24c_table_gpu(uint32_t **d_tbl)
{
  uint32_t tbl[256];
  const uint32_t poly = 0xb2b11700U;
  for (int i = 0; i < 256; ++i) {
    uint32_t c = ((uint32_t)i) << 24;
    for (int b = 0; b < 8; ++b) {
      if (c & 0x80000000U) {
        c = (c << 1) ^ poly;
      } else {
        c <<= 1;
      }
    }
    tbl[i] = c;
  }
  gpuError_t err = gpuMalloc((void **)d_tbl, sizeof(tbl));
  if (err != gpuSuccess) return err;
  return gpuMemcpy(*d_tbl, tbl, sizeof(tbl), gpuMemcpyHostToDevice);
}


int main(int argc, char **argv)
{
  std::string shm_name = POLAR_SHM_NAME;
  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--shm-name") == 0 && i + 1 < argc) {
      shm_name = argv[++i];
      if (shm_name.empty() || shm_name[0] != '/') shm_name = "/" + shm_name;
    }
  }

  signal(SIGINT, handle_sig);
  signal(SIGTERM, handle_sig);

  shm_unlink(shm_name.c_str());
  int fd = shm_open(shm_name.c_str(), O_CREAT | O_RDWR | O_EXCL, 0666);
  if (fd < 0) {
    fprintf(stderr, "[GPU_DAEMON] shm_open(%s) failed: %s\n", shm_name.c_str(), strerror(errno));
    return 1;
  }
  fchmod(fd, 0666);
  if (ftruncate(fd, sizeof(PolarShmRegion)) != 0) {
    fprintf(stderr, "[GPU_DAEMON] ftruncate failed: %s\n", strerror(errno));
    close(fd);
    shm_unlink(shm_name.c_str());
    return 1;
  }
  void *ptr = mmap(nullptr, sizeof(PolarShmRegion), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (ptr == MAP_FAILED) {
    fprintf(stderr, "[GPU_DAEMON] mmap failed: %s\n", strerror(errno));
    close(fd);
    shm_unlink(shm_name.c_str());
    return 1;
  }
  auto *region = static_cast<PolarShmRegion *>(ptr);
  memset(region, 0, sizeof(PolarShmRegion));
  region->magic = POLAR_SHM_MAGIC;
  region->version = POLAR_SHM_VERSION;
  region->max_ues = POLAR_SHM_MAX_UES;

  // Initialize single CUDA/HIP context with 4-stream multi-buffering + dedicated waker thread
  constexpr int NBUF = 4;
  gpuStream_t stream[NBUF] = {};
  gpuEvent_t done_ev[NBUF] = {};
  DaemonCandOut *h_out[NBUF] = {}, *d_out[NBUF] = {};
  PolarDciParamGpu *d_params = nullptr;
  PolarCellFepConfig *d_fep_cfg = nullptr;
  uint32_t *d_gold_seqs = nullptr;
  uint32_t *d_crc24c = nullptr;

  int16_t *h_rx_time[NBUF] = {}, *d_rx_time[NBUF] = {};
  int16_t *d_rx_freq[NBUF] = {}, *d_pdcch_llr[NBUF] = {};
  DaemonFftTask *h_fft_tasks[NBUF] = {}, *d_fft_tasks[NBUF] = {};
  DaemonChestTask *h_chest_tasks[NBUF] = {}, *d_chest_tasks[NBUF] = {};
  DaemonFusedCandDesc *h_fused_descs[NBUF] = {}, *d_fused_descs[NBUF] = {};

  const size_t max_time_bytes = (size_t)DAEMON_MAX_FFT_TASKS * POLAR_GPU_MAX_FFT * 2U * sizeof(int16_t);
  const size_t max_freq_bytes = (size_t)DAEMON_MAX_FFT_TASKS * POLAR_GPU_MAX_SC * 2U * sizeof(int16_t);
  const size_t max_pdcch_llr_bytes = (size_t)DAEMON_MAX_LLR_ELEMS * 2U * sizeof(int16_t);
  gpuError_t err = gpuSuccess;
  for (int b = 0; b < NBUF && err == gpuSuccess; ++b) {
    if (err == gpuSuccess) err = gpuStreamCreateWithFlags(&stream[b], gpuStreamNonBlocking);
    if (err == gpuSuccess) err = polar_event_create(&done_ev[b]);
    if (err == gpuSuccess) err = gpuHostAlloc((void **)&h_out[b], DAEMON_MAX_BATCH * sizeof(DaemonCandOut), gpuHostAllocDefault);
    if (err == gpuSuccess) err = gpuMalloc((void **)&d_out[b], DAEMON_MAX_BATCH * sizeof(DaemonCandOut));
    if (err == gpuSuccess) err = gpuHostAlloc((void **)&h_rx_time[b], max_time_bytes, gpuHostAllocDefault);
    if (err == gpuSuccess) err = gpuMalloc((void **)&d_rx_time[b], max_time_bytes);
    if (err == gpuSuccess) err = gpuMalloc((void **)&d_rx_freq[b], max_freq_bytes);
    if (err == gpuSuccess) err = gpuMalloc((void **)&d_pdcch_llr[b], max_pdcch_llr_bytes);
    if (err == gpuSuccess) err = gpuHostAlloc((void **)&h_fft_tasks[b], DAEMON_MAX_FFT_TASKS * sizeof(DaemonFftTask), gpuHostAllocDefault);
    if (err == gpuSuccess) err = gpuMalloc((void **)&d_fft_tasks[b], DAEMON_MAX_FFT_TASKS * sizeof(DaemonFftTask));
    if (err == gpuSuccess) err = gpuHostAlloc((void **)&h_chest_tasks[b], DAEMON_MAX_CHEST_TASKS * sizeof(DaemonChestTask), gpuHostAllocDefault);
    if (err == gpuSuccess) err = gpuMalloc((void **)&d_chest_tasks[b], DAEMON_MAX_CHEST_TASKS * sizeof(DaemonChestTask));
    if (err == gpuSuccess) err = gpuHostAlloc((void **)&h_fused_descs[b], DAEMON_MAX_BATCH * sizeof(DaemonFusedCandDesc), gpuHostAllocDefault);
    if (err == gpuSuccess) err = gpuMalloc((void **)&d_fused_descs[b], DAEMON_MAX_BATCH * sizeof(DaemonFusedCandDesc));
  }
  if (err == gpuSuccess) err = gpuMalloc((void **)&d_params, POLAR_GPU_MAX_PARAMS * sizeof(PolarDciParamGpu));
  if (err == gpuSuccess) err = gpuMalloc((void **)&d_fep_cfg, sizeof(PolarCellFepConfig));
  if (err == gpuSuccess) err = gpuMalloc((void **)&d_gold_seqs, POLAR_GPU_MAX_GOLD_CACHE * POLAR_GPU_GOLD_WORDS * sizeof(uint32_t));
  if (err == gpuSuccess) err = init_crc24c_table_gpu(&d_crc24c);
  if (err != gpuSuccess) {
    fprintf(stderr, "[GPU_DAEMON] GPU init failed: %s\n", gpuGetErrorString(err));
    munmap(region, sizeof(PolarShmRegion));
    close(fd);
    shm_unlink(shm_name.c_str());
    return 1;
  }

  __atomic_store_n(&region->running, 1U, __ATOMIC_RELEASE);
  fprintf(stdout, "[GPU_DAEMON] Ready on %s (max %u UEs, max batch %d, shm %.1f MiB, %d-stream + waker VRAM compact)\n",
          shm_name.c_str(), POLAR_SHM_MAX_UES, DAEMON_MAX_BATCH,
          sizeof(PolarShmRegion) / (1024.0 * 1024.0), NBUF);
  fflush(stdout);

  // Start companion PDSCH LDPC and FD DL/UL channel emulation worker threads sharing this CUDA/HIP context
  std::thread ldpc_thread(ldpc_worker_main, std::string(LDPC_SHM_NAME));
  std::thread chanmod_thread(chanmod_worker_main);
  std::thread chanmod_ul_thread(chanmod_ul_worker_main);

  uint32_t synced_params = 0;
  bool fep_synced = false;
  PolarCellFepConfig local_fep_cfg = {};
  uint32_t gold_keys[POLAR_GPU_MAX_GOLD_CACHE];
  int num_gold_cached = 0;
  auto get_gold_idx = [&](uint32_t c_init) -> int16_t {
    if (c_init == POLAR_GPU_NO_UNSCRAMBLE) return -1;
    for (int i = 0; i < num_gold_cached; ++i) {
      if (gold_keys[i] == c_init) return (int16_t)i;
    }
    int idx = (num_gold_cached < POLAR_GPU_MAX_GOLD_CACHE) ? num_gold_cached++ : (int)(c_init % POLAR_GPU_MAX_GOLD_CACHE);
    gold_keys[idx] = c_init;
    uint32_t words[POLAR_GPU_GOLD_WORDS];
    uint32_t x1 = 0, x2 = c_init;
    words[0] = gold_generic(&x1, &x2, 1);
    for (int w = 1; w < POLAR_GPU_GOLD_WORDS; ++w) {
      words[w] = gold_generic(&x1, &x2, 0);
    }
    gpuMemcpy(d_gold_seqs + (size_t)idx * POLAR_GPU_GOLD_WORDS, words, sizeof(words), gpuMemcpyHostToDevice);
    return (int16_t)idx;
  };
  uint64_t total_batches = 0;
  uint64_t total_cands = 0;
  uint64_t total_ue_reqs = 0;
  uint64_t total_fused_reqs = 0;
  uint64_t total_skipped_empty = 0;
  uint64_t total_prb_skip_cands = 0;
  uint64_t total_cache_hit_cands = 0;
  uint64_t total_dedup_hit_cands = 0;
  uint64_t total_cpu_fast_ues = 0;
  uint64_t sum_in_ns = 0, sum_gpu_ns = 0;
  auto last_stat = std::chrono::steady_clock::now();

  struct ChestKey {
    uint64_t fd_abs_slot;
    const int16_t *fd_sym_ptr[POLAR_GPU_MAX_PDCCH_SYMBS];
    int16_t dmrs_gold_idx[POLAR_GPU_MAX_PDCCH_SYMBS];
    uint16_t n_rb, rb_offset, dmrs_ref, bwp_start, llr_size_symbol;
    uint8_t dur;
    uint8_t freq_dom[6];
  };

  struct BatchCacheMeta {
    int gpu_idx;
    PolarShmCandSig sig;
  };
  static constexpr int MAX_BATCH_CACHE_KEYS = 2048;
  std::vector<BatchCacheMeta> batch_cache_meta[NBUF];
  for (int b = 0; b < NBUF; ++b) batch_cache_meta[b].reserve(256);

  struct BatchSlice {
    int slot;
    int offset;
    int count;
    bool deduped;
    int16_t cand_src[POLAR_GPU_MAX_CANDIDATES];
  };
  std::vector<BatchSlice> slices[NBUF];
  for (int b = 0; b < NBUF; ++b) slices[b].resize(POLAR_SHM_MAX_UES);
  int num_slices[NBUF] = {};
  int batch_total[NBUF] = {};
  // buf_state: 0 = FREE, 1 = GPU_INFLIGHT, 2 = WAKING (owned by waker thread)
  uint32_t buf_state[NBUF] = {};
  uint32_t waker_doorbell = 0;
  uint32_t waker_sleeping = 0;
  uint64_t waker_sum_out_ns = 0;
  std::chrono::steady_clock::time_point launch_ts[NBUF];

  std::thread waker_thread([&]() {
    while (!g_stop) {
      bool did = false;
      for (int b = 0; b < NBUF; ++b) {
        if (__atomic_load_n(&buf_state[b], __ATOMIC_ACQUIRE) == 2U) {
          did = true;
          auto t2 = std::chrono::steady_clock::now();
          for (int s = 0; s < num_slices[b]; ++s) {
            const auto &sl = slices[b][s];
            auto &slot = region->slots[sl.slot];
            int cnt = sl.count;
            if (!sl.deduped) {
              int off = sl.offset;
              for (int c = 0; c < cnt; ++c) {
                slot.fused.out_payload[c] = h_out[b][off + c].payload;
                slot.fused.out_crc_xor[c] = h_out[b][off + c].crc_xor;
              }
            } else {
              for (int c = 0; c < cnt; ++c) {
                int16_t src = sl.cand_src[c];
                if (src >= 0) {
                  slot.fused.out_payload[c] = h_out[b][src].payload;
                  slot.fused.out_crc_xor[c] = h_out[b][src].crc_xor;
                } else if (src == -1) {
                  slot.fused.out_payload[c] = 0ULL;
                  slot.fused.out_crc_xor[c] = 0xFFFFFFFFU;
                }
                // src == -2: already written from CPU SlotCandCache before launch
              }
            }
            __atomic_store_n(&slot.state, POLAR_SLOT_DONE, __ATOMIC_RELEASE);
            __atomic_fetch_add(&slot.done_futex, 1U, __ATOMIC_ACQ_REL);
            polar_futex_wake_one(&slot.done_futex);
          }
          auto t3 = std::chrono::steady_clock::now();
          __atomic_fetch_add(&waker_sum_out_ns,
                             (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2).count(),
                             __ATOMIC_RELAXED);
          __atomic_store_n(&buf_state[b], 0U, __ATOMIC_RELEASE);
        }
      }
      if (!did) {
        uint32_t seq = __atomic_load_n(&waker_doorbell, __ATOMIC_ACQUIRE);
        __atomic_store_n(&waker_sleeping, 1U, __ATOMIC_SEQ_CST);
        bool any = false;
        for (int b = 0; b < NBUF; ++b) {
          if (__atomic_load_n(&buf_state[b], __ATOMIC_SEQ_CST) == 2U) {
            any = true;
            break;
          }
        }
        if (!any && !g_stop) {
          polar_futex_wait(&waker_doorbell, seq, 200000L);
        }
        __atomic_store_n(&waker_sleeping, 0U, __ATOMIC_RELEASE);
      }
    }
  });

  auto handoff_buf = [&](int b) {
    auto t2 = std::chrono::steady_clock::now();
    sum_gpu_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - launch_ts[b]).count();
    for (const auto &cm : batch_cache_meta[b]) {
      polar_shm_cache_insert(region, &cm.sig, h_out[b][cm.gpu_idx].payload, h_out[b][cm.gpu_idx].crc_xor);
    }
    batch_cache_meta[b].clear();
    total_batches++;
    total_cands += (uint64_t)batch_total[b];
    total_ue_reqs += (uint64_t)num_slices[b];
    __atomic_store_n(&buf_state[b], 2U, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&waker_sleeping, __ATOMIC_SEQ_CST) != 0U) {
      __atomic_fetch_add(&waker_doorbell, 1U, __ATOMIC_ACQ_REL);
      polar_futex_wake_one(&waker_doorbell);
    }
  };

  struct BatchCandDedupEntry {
    uint32_t gen;
    int gpu_idx;
    PolarShmCandSig sig;
  };
  static constexpr int BATCH_DEDUP_SIZE = 1024;
  std::vector<BatchCandDedupEntry> batch_dedup(BATCH_DEDUP_SIZE);
  uint32_t batch_dedup_gen = 1U;

  while (!g_stop) {
    // 1. Sync any newly registered Polar parameter sets & cell FEP config into GPU VRAM
    if (!fep_synced && __atomic_load_n(&region->fep_cfg.ready, __ATOMIC_ACQUIRE) != 0U) {
      local_fep_cfg = region->fep_cfg;
      gpuMemcpy(d_fep_cfg, &local_fep_cfg, sizeof(PolarCellFepConfig), gpuMemcpyHostToDevice);
      fep_synced = true;
      fprintf(stdout, "[GPU_DAEMON] Fused FEP config synced: N_fft=%u N_RB=%u sym/slot=%u slots/sf=%u\n",
              local_fep_cfg.ofdm_symbol_size, local_fep_cfg.n_rb_dl,
              local_fep_cfg.symbols_per_slot, local_fep_cfg.slots_per_subframe);
      fflush(stdout);
    }
    uint32_t cur_params = __atomic_load_n(&region->num_params, __ATOMIC_ACQUIRE);
    while (synced_params < cur_params && synced_params < POLAR_GPU_MAX_PARAMS) {
      gpuMemcpy(&d_params[synced_params], &region->params[synced_params], sizeof(PolarDciParamGpu), gpuMemcpyHostToDevice);
      fprintf(stdout, "[GPU_DAEMON] param[%u]: N=%u E=%u K=%u payload=%u fast_ssc_ops=%u\n",
              synced_params, region->params[synced_params].N, region->params[synced_params].E,
              region->params[synced_params].K, region->params[synced_params].payloadBits,
              region->params[synced_params].num_ops);
      fflush(stdout);
      synced_params++;
    }

    // 2. Non-blocking completion check for any finished stream -> hand off to waker thread
    bool any_inflight = false;
    for (int b = 0; b < NBUF; ++b) {
      uint32_t bs = __atomic_load_n(&buf_state[b], __ATOMIC_ACQUIRE);
      if (bs == 1U) {
        if (polar_event_query(done_ev[b]) != POLAR_ERR_NOT_READY) {
          handoff_buf(b);
        } else {
          any_inflight = true;
        }
      } else if (bs == 2U) {
        any_inflight = true;
      }
    }

    // 3. Find a free buffer and launch next cross-UE mega-batch if any UEs are ready
    int free_b = -1;
    for (int b = 0; b < NBUF; ++b) {
      if (__atomic_load_n(&buf_state[b], __ATOMIC_ACQUIRE) == 0U) {
        free_b = b;
        break;
      }
    }
    if (free_b >= 0) {
      auto t0 = std::chrono::steady_clock::now();
      int ns = 0;
      int total_fused = 0;
      int num_fft = 0;
      int num_chest = 0;
      uint32_t time_pos = 0;
      uint32_t freq_pos = 0;
      uint32_t pdcch_llr_pos = 0;
      batch_cache_meta[free_b].clear();
      batch_dedup_gen++;
      if (batch_dedup_gen == 0U) {
        for (auto &e : batch_dedup) e.gen = 0U;
        batch_dedup_gen = 1U;
      }
      struct ChestDedup {
        ChestKey key;
        const uint64_t *fd_rb_mask_dev[POLAR_GPU_MAX_PDCCH_SYMBS];
        uint32_t freq_offset[POLAR_GPU_MAX_PDCCH_SYMBS];
        uint64_t reg_nonzero_bits[POLAR_GPU_MAX_PDCCH_SYMBS][5];
        uint16_t num_active_rbs;
        bool any_rb_nonzero;
        bool emitted;
        uint32_t llr_base;
      };
      ChestDedup chest_dedup[64];
      int num_dedup = 0;

      for (int u = 0; u < POLAR_SHM_MAX_UES; ++u) {
        uint32_t st = __atomic_load_n(&region->slots[u].state, __ATOMIC_ACQUIRE);
        if (st == POLAR_SLOT_SUBMITTED_FUSED && fep_synced) {
          const auto &req = region->slots[u].fused;
          int n = (int)req.num_candidates;
          int nsym = (int)req.num_symbs;
          if (n <= 0 || n > POLAR_GPU_MAX_CANDIDATES || nsym <= 0 || nsym > POLAR_GPU_MAX_PDCCH_SYMBS) {
            __atomic_store_n(&region->slots[u].state, POLAR_SLOT_DONE, __ATOMIC_RELEASE);
            __atomic_fetch_add(&region->slots[u].done_futex, 1U, __ATOMIC_ACQ_REL);
            polar_futex_wake_one(&region->slots[u].done_futex);
            continue;
          }
          if (total_fused + n > DAEMON_MAX_BATCH ||
              num_fft + nsym > DAEMON_MAX_FFT_TASKS ||
              num_chest + POLAR_GPU_MAX_SS * 4 * POLAR_GPU_MAX_PDCCH_SYMBS > DAEMON_MAX_CHEST_TASKS) {
            break;
          }
          __atomic_store_n(&region->slots[u].state, POLAR_SLOT_INFLIGHT, __ATOMIC_RELEASE);

          const uint32_t fft_sz = local_fep_cfg.ofdm_symbol_size;
          const uint32_t nbins = (uint32_t)local_fep_cfg.n_rb_dl * 12U;
          const uint16_t slot_rot_base =
              (uint16_t)((req.slot_rx % local_fep_cfg.slots_per_subframe) * local_fep_cfg.symbols_per_slot);

          uint32_t sym_freq_off[POLAR_GPU_MAX_PDCCH_SYMBS] = {0};
          const int16_t *sym_fd_ptr[POLAR_GPU_MAX_PDCCH_SYMBS] = {nullptr};
          const uint64_t *sym_fd_rb_mask[POLAR_GPU_MAX_PDCCH_SYMBS] = {nullptr};
          const uint64_t *sym_fd_rb_mask_host[POLAR_GPU_MAX_PDCCH_SYMBS] = {nullptr};
          bool can_dedup_chest = false;
          oai_fd_shm_header_t *fd_host = __atomic_load_n(&g_fd_shm_host, __ATOMIC_ACQUIRE);
          oai_fd_shm_header_t *fd_dev = __atomic_load_n(&g_fd_shm_dev, __ATOMIC_ACQUIRE);
          if (req.is_freq_domain == 2 && fd_host && fd_dev && req.fd_ue_slot < fd_host->max_ues) {
            const uint64_t f_abs = req.fd_abs_slot;
            const bool use_faded = (__atomic_load_n(&fd_host->chanmod_enabled, __ATOMIC_ACQUIRE) != 0U);
            can_dedup_chest = !use_faded;
            __atomic_store_n(&region->slot_cache_enabled, use_faded ? 0U : 1U, __ATOMIC_RELEASE);
            const uint32_t u_idx = (uint32_t)(f_abs % fd_host->ue_dl_slots);
            const uint32_t r_idx = (uint32_t)(f_abs % fd_host->dl_ring_slots);
            const uint64_t *slot_abs = oai_fd_dl_slot_abs(fd_host, fd_host);
            const bool ring_valid = (slot_abs[r_idx] == f_abs);
            uint16_t dl_mask = 0U;
            if (ring_valid) {
              if (use_faded) {
                const oai_fd_ue_meta_t *um = oai_fd_ue_meta(fd_host, fd_host, req.fd_ue_slot);
                if (um->dl_abs_slot[u_idx] == f_abs) {
                  dl_mask = __atomic_load_n(&um->dl_sym_mask[u_idx], __ATOMIC_ACQUIRE);
                }
              } else {
                dl_mask = __atomic_load_n(&oai_fd_dl_sym_mask(fd_host, fd_host)[r_idx], __ATOMIC_ACQUIRE);
              }
            }
            bool any_pdcch_sym = false;
            for (int s = 0; s < nsym; ++s) {
              const uint32_t sym = (uint32_t)req.start_symb + (uint32_t)s;
              if (sym < OAI_FD_SHM_SYMS_PER_SLOT && (dl_mask & (1U << sym)) != 0U) {
                const oai_fd_c16_t *p = use_faded
                                            ? oai_fd_ue_dl_grid(fd_dev, fd_host, req.fd_ue_slot, u_idx, sym)
                                            : oai_fd_dl_grid(fd_dev, fd_host, r_idx, sym);
                sym_fd_ptr[s] = reinterpret_cast<const int16_t *>(p);
                sym_fd_rb_mask[s] = oai_fd_dl_rb_mask(fd_dev, fd_host, r_idx, sym);
                sym_fd_rb_mask_host[s] = oai_fd_dl_rb_mask(fd_host, fd_host, r_idx, sym);
                any_pdcch_sym = true;
              } else {
                sym_fd_ptr[s] = reinterpret_cast<const int16_t *>(1);
              }
            }
            if (!any_pdcch_sym) {
              auto &slot = region->slots[u];
              for (int c = 0; c < n; ++c) {
                slot.fused.out_payload[c] = 0ULL;
                slot.fused.out_crc_xor[c] = 0xFFFFFFFFU;
              }
              __atomic_store_n(&slot.state, POLAR_SLOT_DONE, __ATOMIC_RELEASE);
              __atomic_fetch_add(&slot.done_futex, 1U, __ATOMIC_ACQ_REL);
              polar_futex_wake_one(&slot.done_futex);
              total_skipped_empty++;
              continue;
            }
          } else {
            for (int s = 0; s < nsym; ++s) {
              const uint32_t copy_elems = req.is_freq_domain ? nbins : fft_sz;
              memcpy(&h_rx_time[free_b][time_pos * 2U], req.rx_time[s], copy_elems * 2U * sizeof(int16_t));
              h_fft_tasks[free_b][num_fft].time_offset = time_pos;
              h_fft_tasks[free_b][num_fft].freq_offset = freq_pos;
              h_fft_tasks[free_b][num_fft].rot_idx = (uint16_t)(slot_rot_base + req.start_symb + s);
              h_fft_tasks[free_b][num_fft].is_freq_domain = req.is_freq_domain;
              h_fft_tasks[free_b][num_fft].pad = 0;
              sym_freq_off[s] = freq_pos;
              time_pos += copy_elems;
              freq_pos += nbins;
              num_fft++;
            }
          }

          if (can_dedup_chest) {
            // CHANMOD=0 fast path: multi-symbol CHEST dedup + per-candidate PRB activity filter
            // + cross-batch per-slot cache + within-batch candidate dedup.
            int ss_occ_cd_idx[POLAR_GPU_MAX_SS][4];
            for (int ss_i = 0; ss_i < (int)req.num_ss && ss_i < POLAR_GPU_MAX_SS; ++ss_i) {
              const auto &sd = req.ss[ss_i];
              for (int occ = 0; occ < (int)sd.num_mon_occ && occ < 4; ++occ) {
                uint32_t dur = sd.duration;
                if (dur == 0U || dur > POLAR_GPU_MAX_PDCCH_SYMBS) {
                  ss_occ_cd_idx[ss_i][occ] = -1;
                  continue;
                }
                ChestKey ck;
                memset(&ck, 0, sizeof(ck));
                ck.fd_abs_slot = req.fd_abs_slot;
                ck.n_rb = sd.n_rb;
                ck.rb_offset = sd.rb_offset;
                ck.dmrs_ref = sd.dmrs_ref;
                ck.bwp_start = sd.bwp_start;
                ck.llr_size_symbol = (dur > 1U) ? sd.llr_size_symbol : 0U;
                ck.dur = (uint8_t)dur;
                memcpy(ck.freq_dom, sd.freq_dom, 6);
                const uint64_t *rel_rb_mask_dev[POLAR_GPU_MAX_PDCCH_SYMBS] = {nullptr};
                const uint64_t *rel_rb_mask_host[POLAR_GPU_MAX_PDCCH_SYMBS] = {nullptr};
                uint32_t rel_freq_off[POLAR_GPU_MAX_PDCCH_SYMBS] = {0};
                for (uint32_t rel = 0; rel < dur; ++rel) {
                  uint32_t sym = (uint32_t)sd.start_symbs[occ] + rel;
                  int local_s = (int)sym - (int)req.start_symb;
                  if (local_s >= 0 && local_s < nsym) {
                    uint64_t x2tmp = (((uint64_t)local_fep_cfg.symbols_per_slot * req.slot_rx + sym + 1ULL) *
                                      (((uint64_t)sd.scrambling_id << 1) + 1ULL));
                    x2tmp <<= 17;
                    x2tmp += ((uint64_t)sd.scrambling_id << 1);
                    ck.fd_sym_ptr[rel] = sym_fd_ptr[local_s];
                    ck.dmrs_gold_idx[rel] = get_gold_idx((uint32_t)(x2tmp % (1ULL << 31)));
                    rel_rb_mask_dev[rel] = sym_fd_rb_mask[local_s];
                    rel_rb_mask_host[rel] = sym_fd_rb_mask_host[local_s];
                    rel_freq_off[rel] = sym_freq_off[local_s];
                  } else {
                    ck.fd_sym_ptr[rel] = reinterpret_cast<const int16_t *>(1);
                    ck.dmrs_gold_idx[rel] = -1;
                  }
                }
                int found = -1;
                for (int d = 0; d < num_dedup; ++d) {
                  if (memcmp(&chest_dedup[d].key, &ck, sizeof(ChestKey)) == 0) {
                    found = d;
                    break;
                  }
                }
                if (found < 0 && num_dedup < 64) {
                  found = num_dedup++;
                  auto &cd = chest_dedup[found];
                  cd.key = ck;
                  for (uint32_t rel = 0; rel < dur; ++rel) {
                    cd.fd_rb_mask_dev[rel] = rel_rb_mask_dev[rel];
                    cd.freq_offset[rel] = rel_freq_off[rel];
                    memset(cd.reg_nonzero_bits[rel], 0, sizeof(cd.reg_nonzero_bits[rel]));
                  }
                  cd.emitted = false;
                  cd.llr_base = 0U;
                  // Build exact active-RB nonzero bitmask matching pdcch_chest_llr_kernel
                  uint16_t active_rbs[276];
                  int cnt = 0;
                  int start = (int)sd.rb_offset / 6;
                  int size = (int)sd.n_rb / 6;
                  for (int rbg = start; rbg < start + size && cnt + 6 <= 276; ++rbg) {
                    if ((sd.freq_dom[rbg >> 3] & (1 << (7 - (rbg & 7)))) == 0) continue;
                    for (int r = 0; r < 6; ++r) {
                      active_rbs[cnt++] = (uint16_t)(rbg * 6 + r);
                    }
                  }
                  cd.num_active_rbs = (uint16_t)cnt;
                  bool any_nz = false;
                  for (uint32_t rel = 0; rel < dur; ++rel) {
                    if (ck.fd_sym_ptr[rel] == reinterpret_cast<const int16_t *>(1)) continue;
                    const uint64_t *hm = rel_rb_mask_host[rel];
                    for (int idx = 0; idx < cnt; ++idx) {
                      uint32_t abs_rb = (uint32_t)active_rbs[idx] + (uint32_t)sd.bwp_start;
                      bool nz = !hm || ((hm[abs_rb >> 6] & (1ULL << (abs_rb & 63U))) != 0ULL);
                      if (nz) {
                        cd.reg_nonzero_bits[rel][idx >> 6] |= (1ULL << (idx & 63));
                        any_nz = true;
                      }
                    }
                  }
                  cd.any_rb_nonzero = any_nz;
                }
                ss_occ_cd_idx[ss_i][occ] = found;
              }
            }

            auto &sl = slices[free_b][ns];
            sl.slot = u;
            sl.offset = 0;
            sl.count = n;
            sl.deduped = true;
            auto &ue_slot = region->slots[u];
            bool needs_gpu = false;

            for (int c = 0; c < n; ++c) {
              const auto &fc = req.cands[c];
              int cd_idx = (fc.ss_idx < POLAR_GPU_MAX_SS && fc.occ < 4) ? ss_occ_cd_idx[fc.ss_idx][fc.occ] : -1;
              if (cd_idx < 0) {
                sl.cand_src[c] = -1;
                total_prb_skip_cands++;
                continue;
              }
              auto &cd = chest_dedup[cd_idx];
              // Step 1: Exact CHANMOD=0 per-REG PRB activity filter
              if (!cd.any_rb_nonzero) {
                sl.cand_src[c] = -1;
                total_prb_skip_cands++;
                continue;
              }
              bool all_regs_active = true;
              const uint32_t dur = cd.key.dur;
              const uint32_t llr_sz = req.ss[fc.ss_idx].llr_size_symbol;
              for (int r = 0; r < (int)fc.num_regs; ++r) {
                uint32_t roff = fc.reg_llr_offset[r];
                uint32_t rel = (dur > 1U && llr_sz > 0U) ? (roff / llr_sz) : 0U;
                uint32_t in_sym = (dur > 1U && llr_sz > 0U) ? (roff - rel * llr_sz) : roff;
                uint32_t idx = in_sym / 9U;
                if (rel < dur && idx < cd.num_active_rbs) {
                  if ((cd.reg_nonzero_bits[rel][idx >> 6] & (1ULL << (idx & 63U))) == 0ULL) {
                    all_regs_active = false;
                    break;
                  }
                }
              }
              if (!all_regs_active) {
                sl.cand_src[c] = -1;
                total_prb_skip_cands++;
                continue;
              }

              // Step 2: Cross-batch shared SHM slot cache lookup (identical signature to UE fast path)
              int16_t gidx = get_gold_idx(fc.c_init);
              const PolarShmCandSig csig = polar_shm_compute_cand_sig(&req, &fc);
              uint64_t cached_pay = 0ULL;
              uint32_t cached_crc = 0xFFFFFFFFU;
              if (polar_shm_cache_lookup(region, &csig, &cached_pay, &cached_crc)) {
                ue_slot.fused.out_payload[c] = cached_pay;
                ue_slot.fused.out_crc_xor[c] = cached_crc;
                sl.cand_src[c] = -2;
                total_cache_hit_cands++;
                continue;
              }

              // Step 3: Within-batch candidate dedup
              const uint32_t bmask = BATCH_DEDUP_SIZE - 1;
              uint32_t bidx = (uint32_t)csig.h1 & bmask;
              int existing_gpu_idx = -1;
              int empty_bidx = -1;
              for (int probe = 0; probe < 16; ++probe) {
                uint32_t pos = (bidx + (uint32_t)probe) & bmask;
                const auto &be = batch_dedup[pos];
                if (be.gen != batch_dedup_gen) {
                  empty_bidx = (int)pos;
                  break;
                }
                if (be.sig.abs_slot == csig.abs_slot && be.sig.h1 == csig.h1 &&
                    be.sig.h2 == csig.h2 && be.sig.meta == csig.meta) {
                  existing_gpu_idx = be.gpu_idx;
                  break;
                }
              }
              if (existing_gpu_idx >= 0) {
                sl.cand_src[c] = (int16_t)existing_gpu_idx;
                total_dedup_hit_cands++;
                needs_gpu = true;
                continue;
              }

              // Lazily emit chest tasks for this unique CORESET occasion
              if (!cd.emitted) {
                cd.llr_base = pdcch_llr_pos;
                uint32_t emit_stride = (dur > 1U) ? cd.key.llr_size_symbol : req.ss[fc.ss_idx].llr_size_symbol;
                for (uint32_t rel = 0; rel < dur; ++rel) {
                  auto &ct = h_chest_tasks[free_b][num_chest++];
                  ct.freq_offset = cd.freq_offset[rel];
                  ct.fd_sym_ptr = cd.key.fd_sym_ptr[rel];
                  ct.fd_rb_mask = cd.fd_rb_mask_dev[rel];
                  ct.llr_out_offset = pdcch_llr_pos + rel * emit_stride;
                  ct.n_rb = cd.key.n_rb;
                  ct.rb_offset = cd.key.rb_offset;
                  ct.dmrs_ref = cd.key.dmrs_ref;
                  ct.bwp_start = cd.key.bwp_start;
                  ct.dmrs_gold_idx = cd.key.dmrs_gold_idx[rel];
                  memcpy(ct.freq_dom, cd.key.freq_dom, 6);
                }
                pdcch_llr_pos += dur * emit_stride;
                cd.emitted = true;
              }

              int gpu_idx = total_fused++;
              auto &dst = h_fused_descs[free_b][gpu_idx];
              dst.llr_base = cd.llr_base;
              dst.param_idx = fc.param_idx;
              dst.gold_idx = gidx;
              memcpy(dst.reg_llr_offset, fc.reg_llr_offset, (size_t)fc.num_regs * sizeof(uint16_t));
              sl.cand_src[c] = (int16_t)gpu_idx;
              needs_gpu = true;

              if (empty_bidx >= 0) {
                auto &be = batch_dedup[empty_bidx];
                be.gen = batch_dedup_gen;
                be.gpu_idx = gpu_idx;
                be.sig = csig;
              }
              if ((int)batch_cache_meta[free_b].size() < MAX_BATCH_CACHE_KEYS) {
                batch_cache_meta[free_b].push_back({gpu_idx, csig});
              }
            }

            total_fused_reqs++;
            if (!needs_gpu) {
              // Complete UE immediately on CPU with zero GPU launch!
              for (int c = 0; c < n; ++c) {
                if (sl.cand_src[c] == -1) {
                  ue_slot.fused.out_payload[c] = 0ULL;
                  ue_slot.fused.out_crc_xor[c] = 0xFFFFFFFFU;
                }
              }
              __atomic_store_n(&ue_slot.state, POLAR_SLOT_DONE, __ATOMIC_RELEASE);
              __atomic_fetch_add(&ue_slot.done_futex, 1U, __ATOMIC_ACQ_REL);
              polar_futex_wake_one(&ue_slot.done_futex);
              total_cpu_fast_ues++;
            } else {
              ns++;
            }
            continue;
          }

          uint32_t ss_occ_llr_base[POLAR_GPU_MAX_SS][4];
          for (int ss_i = 0; ss_i < (int)req.num_ss && ss_i < POLAR_GPU_MAX_SS; ++ss_i) {
            const auto &sd = req.ss[ss_i];
            for (int occ = 0; occ < (int)sd.num_mon_occ && occ < 4; ++occ) {
              uint32_t dur = sd.duration;
              ss_occ_llr_base[ss_i][occ] = pdcch_llr_pos;
              for (uint32_t rel = 0; rel < dur; ++rel) {
                uint32_t sym = (uint32_t)sd.start_symbs[occ] + rel;
                int local_s = (int)sym - (int)req.start_symb;
                if (local_s < 0 || local_s >= nsym) continue;
                uint64_t x2tmp = (((uint64_t)local_fep_cfg.symbols_per_slot * req.slot_rx + sym + 1ULL) *
                                  (((uint64_t)sd.scrambling_id << 1) + 1ULL));
                x2tmp <<= 17;
                x2tmp += ((uint64_t)sd.scrambling_id << 1);
                uint32_t dmrs_c_init = (uint32_t)(x2tmp % (1ULL << 31));

                auto &ct = h_chest_tasks[free_b][num_chest++];
                ct.freq_offset = sym_freq_off[local_s];
                ct.fd_sym_ptr = sym_fd_ptr[local_s];
                ct.fd_rb_mask = sym_fd_rb_mask[local_s];
                ct.llr_out_offset = pdcch_llr_pos + rel * sd.llr_size_symbol;
                ct.n_rb = sd.n_rb;
                ct.rb_offset = sd.rb_offset;
                ct.dmrs_ref = sd.dmrs_ref;
                ct.bwp_start = sd.bwp_start;
                ct.dmrs_gold_idx = get_gold_idx(dmrs_c_init);
                memcpy(ct.freq_dom, sd.freq_dom, 6);
              }
              pdcch_llr_pos += dur * sd.llr_size_symbol;
            }
          }

          for (int c = 0; c < n; ++c) {
            const auto &fc = req.cands[c];
            auto &dst = h_fused_descs[free_b][total_fused + c];
            dst.llr_base = ss_occ_llr_base[fc.ss_idx][fc.occ];
            dst.param_idx = fc.param_idx;
            dst.gold_idx = get_gold_idx(fc.c_init);
            memcpy(dst.reg_llr_offset, fc.reg_llr_offset, (size_t)fc.num_regs * sizeof(uint16_t));
          }
          auto &sl = slices[free_b][ns++];
          sl.slot = u;
          sl.offset = total_fused;
          sl.count = n;
          sl.deduped = false;
          total_fused += n;
          total_fused_reqs++;
        }
      }

      const int total = total_fused;
      if (total > 0) {
        auto t1 = std::chrono::steady_clock::now();
        sum_in_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();

        if (num_fft > 0) {
          gpuMemcpyAsync(d_rx_time[free_b], h_rx_time[free_b], (size_t)time_pos * 2U * sizeof(int16_t), gpuMemcpyHostToDevice, stream[free_b]);
          gpuMemcpyAsync(d_fft_tasks[free_b], h_fft_tasks[free_b], (size_t)num_fft * sizeof(DaemonFftTask), gpuMemcpyHostToDevice, stream[free_b]);
        }
        gpuMemcpyAsync(d_chest_tasks[free_b], h_chest_tasks[free_b], (size_t)num_chest * sizeof(DaemonChestTask), gpuMemcpyHostToDevice, stream[free_b]);
        gpuMemcpyAsync(d_fused_descs[free_b], h_fused_descs[free_b], (size_t)total_fused * sizeof(DaemonFusedCandDesc), gpuMemcpyHostToDevice, stream[free_b]);

        if (num_fft > 0) {
          pdcch_ofdm_fft_kernel<<<num_fft, 256, 0, stream[free_b]>>>(
              d_rx_time[free_b], d_rx_freq[free_b], d_fft_tasks[free_b], d_fep_cfg, num_fft);
        }
        pdcch_chest_llr_kernel<<<num_chest, 256, 0, stream[free_b]>>>(
            d_rx_freq[free_b], d_pdcch_llr[free_b], d_chest_tasks[free_b], d_gold_seqs, num_chest);
        int grid_f = (total_fused + DAEMON_WARPS_PER_BLOCK - 1) / DAEMON_WARPS_PER_BLOCK;
        polar_daemon_fused_kernel<<<grid_f, DAEMON_WARPS_PER_BLOCK * 32, 0, stream[free_b]>>>(
            d_pdcch_llr[free_b], d_fused_descs[free_b], d_out[free_b], d_params, d_gold_seqs, d_crc24c, total_fused);
        gpuMemcpyAsync(h_out[free_b], d_out[free_b], (size_t)total * sizeof(DaemonCandOut), gpuMemcpyDeviceToHost, stream[free_b]);
        gpuEventRecord(done_ev[free_b], stream[free_b]);
        num_slices[free_b] = ns;
        batch_total[free_b] = total;
        launch_ts[free_b] = t1;
        __atomic_store_n(&buf_state[free_b], 1U, __ATOMIC_RELEASE);
      } else if (!any_inflight) {
        // Idle: publish daemon_sleeping=1 BEFORE re-checking slots (Dekker barrier)
        uint32_t seq = __atomic_load_n(&region->doorbell, __ATOMIC_ACQUIRE);
        __atomic_store_n(&region->daemon_sleeping, 1U, __ATOMIC_SEQ_CST);
        bool any_ready = false;
        for (int u = 0; u < POLAR_SHM_MAX_UES; ++u) {
          uint32_t st = __atomic_load_n(&region->slots[u].state, __ATOMIC_SEQ_CST);
          if (st == POLAR_SLOT_SUBMITTED_FUSED) {
            any_ready = true;
            break;
          }
        }
        if (!any_ready) {
          polar_futex_wait(&region->doorbell, seq, 100000L);
        }
        __atomic_store_n(&region->daemon_sleeping, 0U, __ATOMIC_RELEASE);
      }
    }

    // Periodic stats + dead-UE slot reaping every 2 seconds
    auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_stat).count() >= 2000) {
      int active_ues = 0;
      for (int u = 0; u < POLAR_SHM_MAX_UES; ++u) {
        uint32_t st = __atomic_load_n(&region->slots[u].state, __ATOMIC_ACQUIRE);
        if (st != POLAR_SLOT_FREE) {
          uint32_t pid = region->slots[u].pid;
          if (st != POLAR_SLOT_INFLIGHT && pid > 0 && kill((pid_t)pid, 0) == -1 && errno == ESRCH) {
            region->slots[u].pid = 0;
            __atomic_store_n(&region->slots[u].state, POLAR_SLOT_FREE, __ATOMIC_RELEASE);
            continue;
          }
          active_ues++;
        }
      }
      if (active_ues > 0 || total_batches > 0) {
        uint64_t out_ns = __atomic_exchange_n(&waker_sum_out_ns, 0ULL, __ATOMIC_RELAXED);
        double avg_batch = total_batches ? (double)total_cands / (double)total_batches : 0.0;
        double avg_ues = total_batches ? (double)total_ue_reqs / (double)total_batches : 0.0;
        double avg_in = total_batches ? (double)sum_in_ns / (1000.0 * total_batches) : 0.0;
        double avg_gpu = total_batches ? (double)sum_gpu_ns / (1000.0 * total_batches) : 0.0;
        double avg_out = total_batches ? (double)out_ns / (1000.0 * total_batches) : 0.0;
        oai_fd_shm_header_t *fd_host = __atomic_load_n(&g_fd_shm_host, __ATOMIC_ACQUIRE);
        if (fd_host) {
          fd_host->daemon_telem.pdcch_gpu_us = (float)avg_gpu;
          fd_host->daemon_telem.pdcch_avg_ues = (float)avg_ues;
          fd_host->daemon_telem.pdcch_batches_sec = (uint32_t)(total_batches / 2ULL);
        }
        fprintf(stdout, "[GPU_DAEMON] active_ues=%d batches=%lu cands=%lu fused=%lu cpu_fast=%lu prb_skip=%lu cache_hit=%lu dedup=%lu avg_cands=%.1f avg_ues=%.1f in=%.1fus gpu=%.1fus out=%.1fus\n",
                active_ues, (unsigned long)total_batches, (unsigned long)total_cands, (unsigned long)total_fused_reqs,
                (unsigned long)total_cpu_fast_ues, (unsigned long)total_prb_skip_cands,
                (unsigned long)total_cache_hit_cands, (unsigned long)total_dedup_hit_cands,
                avg_batch, avg_ues, avg_in, avg_gpu, avg_out);
        fflush(stdout);
      }
      total_batches = 0;
      total_cands = 0;
      total_ue_reqs = 0;
      total_fused_reqs = 0;
      total_skipped_empty = 0;
      total_prb_skip_cands = 0;
      total_cache_hit_cands = 0;
      total_dedup_hit_cands = 0;
      total_cpu_fast_ues = 0;
      sum_in_ns = sum_gpu_ns = 0;
      last_stat = now;
    }
  }

  __atomic_store_n(&region->running, 0U, __ATOMIC_RELEASE);
  __atomic_fetch_add(&waker_doorbell, 1U, __ATOMIC_ACQ_REL);
  polar_futex_wake_one(&waker_doorbell);
  if (waker_thread.joinable()) waker_thread.join();
  if (ldpc_thread.joinable()) ldpc_thread.join();
  if (chanmod_ul_thread.joinable()) chanmod_ul_thread.join();
  if (chanmod_thread.joinable()) chanmod_thread.join();
  for (int b = 0; b < NBUF; ++b) {
    if (__atomic_load_n(&buf_state[b], __ATOMIC_ACQUIRE) == 1U) gpuStreamSynchronize(stream[b]);
    polar_event_destroy(done_ev[b]);
    gpuStreamDestroy(stream[b]);
    gpuFreeHost(h_out[b]);
    gpuFree(d_out[b]);
    gpuFreeHost(h_rx_time[b]);
    gpuFree(d_rx_time[b]);
    gpuFree(d_rx_freq[b]);
    gpuFree(d_pdcch_llr[b]);
    gpuFreeHost(h_fft_tasks[b]);
    gpuFree(d_fft_tasks[b]);
    gpuFreeHost(h_chest_tasks[b]);
    gpuFree(d_chest_tasks[b]);
    gpuFreeHost(h_fused_descs[b]);
    gpuFree(d_fused_descs[b]);
  }
  gpuFree(d_params);
  gpuFree(d_fep_cfg);
  gpuFree(d_gold_seqs);
  gpuFree(d_crc24c);
  munmap(region, sizeof(PolarShmRegion));
  close(fd);
  shm_unlink(shm_name.c_str());
  return 0;
}
