/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 *
 * Shared GPU worker daemon for batched PDCCH Polar SC decoding across many OAI UE processes.
 * Owns a single CUDA/HIP context and cross-UE batches ready slots into one GPU kernel launch.
 */

#include "PHY/gpu_compat.h"
#include "nrPolar_shm_protocol.h"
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

#define DAEMON_MAX_BATCH 4096
#define DAEMON_MAX_FFT_TASKS 512
#define DAEMON_MAX_CHEST_TASKS 1024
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

static volatile sig_atomic_t g_stop = 0;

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
  const int16_t *__restrict__ rxF = task.fd_sym_ptr ? task.fd_sym_ptr : (rx_freq + (size_t)task.freq_offset * 2U);
  const uint32_t *__restrict__ gseq = gold_seqs + (size_t)task.dmrs_gold_idx * POLAR_GPU_GOLD_WORDS;

  __shared__ int16_t s_ch_r[276];
  __shared__ int16_t s_ch_i[276];
  __shared__ uint64_t s_rb_rx_pwr[276];
  __shared__ uint16_t s_active_rbs[276];
  __shared__ int s_num_active;
  __shared__ uint64_t s_pwr[256];
  __shared__ uint64_t s_rx_pwr[256];

  // 1. Estimate channel per RB across 0 .. n_rb - 1 (exact CH_INTERP==0 + filt16a_1)
  const int coreset_sc0 = (task.bwp_start + task.rb_offset) * 12;
  const int pil_base = (task.dmrs_ref + task.rb_offset) * 3;
  const int16_t mod_r[4] = {23170, 23170, -23170, -23170};
  const int16_t mod_i[4] = {-23170, 23170, -23170, 23170};
  const int swap2[4] = {0, 2, 1, 3};

  for (int rb = tid; rb < (int)task.n_rb; rb += blockDim.x) {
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

static void ldpc_worker_main(std::string ldpc_shm_name)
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

// ============================================================================
// Batched GPU Frequency-Domain Per-UE Channel Emulation (/oai_oru_fd)
// ============================================================================

#define CHANMOD_NUM_TAPS 12
#define CHANMOD_REF_SIG_RMS 936.0f  // Calibrated RE complex RMS of OCUDU 7.2x DL grid

struct ChanmodTdlProfile {
  float delay_norm[CHANMOD_NUM_TAPS];
  float amp[CHANMOD_NUM_TAPS];
};

__constant__ ChanmodTdlProfile c_tdl_profiles[3];

static void init_tdl_profiles_gpu(void)
{
  // 3GPP TR 38.901 Tables 7.7.2-1/2/3 (12 dominant taps each, normalized to unit total power)
  static const float d_a[CHANMOD_NUM_TAPS] = {0.0000f, 0.3819f, 0.4025f, 0.5868f, 0.4610f, 0.5375f,
                                              0.6708f, 0.5750f, 0.7618f, 1.5375f, 1.8978f, 2.2242f};
  static const float p_a[CHANMOD_NUM_TAPS] = {-13.4f, 0.0f, -2.2f, -4.0f, -6.0f, -8.2f,
                                              -9.9f, -10.5f, -7.5f, -15.9f, -6.6f, -16.7f};
  static const float d_b[CHANMOD_NUM_TAPS] = {0.0000f, 0.1072f, 0.2155f, 0.2095f, 0.2870f, 0.2986f,
                                              0.3752f, 0.5055f, 0.3681f, 0.3697f, 0.5700f, 0.5283f};
  static const float p_b[CHANMOD_NUM_TAPS] = {0.0f, -2.2f, -4.0f, -3.2f, -9.8f, -1.2f,
                                              -3.4f, -5.2f, -7.6f, -3.0f, -8.9f, -9.0f};
  static const float d_c[CHANMOD_NUM_TAPS] = {0.0000f, 0.2099f, 0.2219f, 0.2329f, 0.2176f, 0.6366f,
                                              0.6448f, 0.6560f, 0.6584f, 0.7935f, 0.8213f, 0.9336f};
  static const float p_c[CHANMOD_NUM_TAPS] = {-4.4f, -1.2f, -3.5f, -5.2f, -2.5f, 0.0f,
                                              -2.2f, -3.9f, -7.4f, -7.1f, -10.7f, -11.1f};
  const float *ds[3] = {d_a, d_b, d_c};
  const float *ps[3] = {p_a, p_b, p_c};
  ChanmodTdlProfile host_prof[3];
  for (int m = 0; m < 3; ++m) {
    float psum = 0.0f;
    for (int t = 0; t < CHANMOD_NUM_TAPS; ++t) psum += powf(10.0f, ps[m][t] * 0.1f);
    float inv_sqrt_p = 1.0f / sqrtf(psum);
    for (int t = 0; t < CHANMOD_NUM_TAPS; ++t) {
      host_prof[m].delay_norm[t] = ds[m][t];
      host_prof[m].amp[t] = sqrtf(powf(10.0f, ps[m][t] * 0.1f)) * inv_sqrt_p;
    }
  }
  cudaMemcpyToSymbol(c_tdl_profiles, host_prof, sizeof(host_prof));
}

static __device__ __forceinline__ uint32_t chanmod_hash(uint32_t x)
{
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}

static __device__ __forceinline__ void chanmod_gauss2(uint32_t seed, uint32_t slot_lo, uint32_t sym_k,
                                                      float &g0, float &g1)
{
  uint32_t h0 = chanmod_hash(seed ^ (slot_lo * 0x9e3779b9U) ^ (sym_k * 0x85ebca6bU));
  uint32_t h1 = chanmod_hash(h0 ^ 0xc2b2ae35U);
  float u1 = ((h0 >> 8) + 1.0f) * (1.0f / 16777217.0f);  // (0, 1)
  float u2 = (h1 >> 8) * (1.0f / 16777216.0f);           // [0, 1)
  float r = sqrtf(-2.0f * logf(u1));
  float s, c;
  sincosf(6.28318530718f * u2, &s, &c);
  g0 = r * c;
  g1 = r * s;
}

__global__ void fd_chanmod_dl_kernel(const oai_fd_c16_t *__restrict__ dl_raw,
                                     oai_fd_shm_region_t *__restrict__ shm_dev,
                                     const int *__restrict__ active_ids,
                                     const oai_fd_chan_cfg_t *__restrict__ cfgs,
                                     uint64_t abs_slot,
                                     uint32_t u_idx,
                                     uint16_t sym_mask,
                                     uint32_t n_sc,
                                     float scs_hz,
                                     float sym_dur_s)
{
  const uint32_t a = blockIdx.x;
  const uint32_t chunk = blockIdx.y;  // 0 or 1: split subcarriers across 2 blocks/UE for high SM occupancy

  const int ue_id = active_ids[a];
  const oai_fd_chan_cfg_t cfg = cfgs[a];
  const uint32_t model = cfg.chan_model;
  const float pl_gain = (cfg.pathloss_db == 0.0f) ? 1.0f : powf(10.0f, -cfg.pathloss_db * 0.05f);
  const float noise_std = (model == OAI_FD_CHAN_NONE)
                              ? 0.0f
                              : (CHANMOD_REF_SIG_RMS * pl_gain * powf(10.0f, -cfg.snr_db * 0.05f) * 0.70710678f);

  __shared__ float s_tap_r[CHANMOD_NUM_TAPS];
  __shared__ float s_tap_i[CHANMOD_NUM_TAPS];
  __shared__ float s_tap_tau[CHANMOD_NUM_TAPS];

  const bool is_tdl = (model >= OAI_FD_CHAN_TDL_A && model <= OAI_FD_CHAN_TDL_C);
  if (is_tdl && threadIdx.x < CHANMOD_NUM_TAPS) {
    const int t = threadIdx.x;
    const int prof_idx = (int)(model - OAI_FD_CHAN_TDL_A);
    const float amp = c_tdl_profiles[prof_idx].amp[t] * pl_gain;
    const float tau = c_tdl_profiles[prof_idx].delay_norm[t] * cfg.delay_spread_ns * 1e-9f;
    // Deterministic per-UE, per-tap initial phase & Jakes Doppler angle (evaluated once per slot at midpoint)
    uint32_t h_phi = chanmod_hash(cfg.rng_seed ^ (uint32_t)(t * 0x27d4eb2dU + 0x165667b1U));
    uint32_t h_psi = chanmod_hash(cfg.rng_seed ^ 0x517cc1b7U);
    float phi0 = (h_phi >> 8) * (6.28318530718f / 16777216.0f);
    float psi = (h_psi >> 8) * (6.28318530718f / 16777216.0f);
    float theta = 6.28318530718f * ((float)t + 0.5f) / (float)CHANMOD_NUM_TAPS + psi;
    float time_s = (float)((abs_slot % 2000000ULL) * 14ULL + 7ULL) * sym_dur_s;
    float phase = phi0 + 6.28318530718f * cfg.doppler_hz * cosf(theta) * time_s;
    float sp, cp;
    sincosf(phase, &sp, &cp);
    s_tap_r[t] = amp * cp;
    s_tap_i[t] = amp * sp;
    s_tap_tau[t] = tau;
  }
  __syncthreads();

  const uint32_t chunk_n = (n_sc + gridDim.y - 1U) / gridDim.y;
  const uint32_t k_start = chunk * chunk_n;
  const uint32_t k_end = (k_start + chunk_n < n_sc) ? (k_start + chunk_n) : n_sc;
  const float half_sc = 0.5f * (float)n_sc;
  const uint32_t slot_lo = (uint32_t)abs_slot;

  for (uint32_t k = k_start + threadIdx.x; k < k_end; k += blockDim.x) {
    // Compute H_{u,k} ONCE per slot and reuse across all active OFDM symbols (14x fewer sincosf calls!)
    float hr = pl_gain, hi = 0.0f;
    if (is_tdl) {
      hr = 0.0f;
      hi = 0.0f;
      float df = ((float)k - half_sc) * scs_hz;
      #pragma unroll
      for (int t = 0; t < CHANMOD_NUM_TAPS; ++t) {
        float ang = -6.28318530718f * df * s_tap_tau[t];
        float s, c;
        sincosf(ang, &s, &c);
        hr += s_tap_r[t] * c - s_tap_i[t] * s;
        hi += s_tap_r[t] * s + s_tap_i[t] * c;
      }
    }

    for (uint32_t sym = 0; sym < OAI_FD_SHM_SYMS_PER_SLOT; ++sym) {
      if ((sym_mask & (1U << sym)) == 0U) continue;
      const oai_fd_c16_t raw = dl_raw[(size_t)sym * OAI_FD_SHM_MAX_SC + k];
      float xr = (float)raw.r;
      float xi = (float)raw.i;
      float yr = hr * xr - hi * xi;
      float yi = hr * xi + hi * xr;
      if (noise_std > 0.0f) {
        float g0, g1;
        chanmod_gauss2(cfg.rng_seed, slot_lo, (sym << 16) | k, g0, g1);
        yr += noise_std * g0;
        yi += noise_std * g1;
      }
      oai_fd_c16_t out_val;
      out_val.r = clamp_i16(__float2int_rn(yr));
      out_val.i = clamp_i16(__float2int_rn(yi));
      shm_dev->ues[ue_id].dl_grid[u_idx][sym][k] = out_val;
    }
  }
}

static oai_fd_shm_region_t *g_fd_shm_host = nullptr;
static oai_fd_shm_region_t *g_fd_shm_dev = nullptr;

// GPU UL channel emulation + multi-UE combiner kernel:
// Applies per-UE UL pathloss, TDL fading, fractional timing offset phase ramp, CFO phase ramp,
// and AWGN, then sums all transmitting UEs into shm_dev->ul_comb_grid[ul_idx][sym][k].
__global__ void fd_chanmod_ul_kernel(oai_fd_shm_region_t *__restrict__ shm_dev,
                                     const int *__restrict__ ul_ids,
                                     const uint16_t *__restrict__ ul_masks,
                                     const oai_fd_chan_cfg_t *__restrict__ ul_cfgs,
                                     int num_ul_ues,
                                     uint64_t fs_key,
                                     uint32_t ul_idx,
                                     uint32_t n_sc,
                                     float scs_hz,
                                     float sym_dur_s)
{
  const uint32_t sym = blockIdx.x;
  const uint32_t k = blockIdx.y * blockDim.x + threadIdx.x;
  if (sym >= OAI_FD_SHM_SYMS_PER_SLOT || k >= n_sc) return;

  const uint16_t sym_bit = (uint16_t)(1U << sym);
  const float half_sc = 0.5f * (float)n_sc;
  const float df = ((float)k - half_sc) * scs_hz;
  const float time_s = (float)((fs_key % 2000000ULL) * 14ULL + sym) * sym_dur_s;
  const uint32_t slot_lo = (uint32_t)fs_key;

  float acc_r = 0.0f;
  float acc_i = 0.0f;
  float max_noise_std = 0.0f;
  uint32_t noise_seed = 0x12345678U;

  for (int a = 0; a < num_ul_ues; ++a) {
    if ((ul_masks[a] & sym_bit) == 0U) continue;
    const int ue_id = ul_ids[a];
    const oai_fd_chan_cfg_t cfg = ul_cfgs[a];
    const oai_fd_c16_t raw = shm_dev->ues[ue_id].ul_grid[ul_idx][sym][k];
    float xr = (float)raw.r;
    float xi = (float)raw.i;
    if (xr == 0.0f && xi == 0.0f) continue;

    const float pl_gain = (cfg.ul_pathloss_db != 0.0f) ? exp10f(-0.05f * cfg.ul_pathloss_db) : 1.0f;
    float hr = pl_gain, hi = 0.0f;

    const uint32_t model = cfg.ul_chan_model;
    if (model >= OAI_FD_CHAN_TDL_A && model <= OAI_FD_CHAN_TDL_C) {
      const int prof_idx = (int)(model - OAI_FD_CHAN_TDL_A);
      hr = 0.0f;
      hi = 0.0f;
      const float mid_time_s = (float)((fs_key % 2000000ULL) * 14ULL + 7ULL) * sym_dur_s;
      #pragma unroll
      for (int t = 0; t < CHANMOD_NUM_TAPS; ++t) {
        const float amp = c_tdl_profiles[prof_idx].amp[t] * pl_gain;
        const float tau = c_tdl_profiles[prof_idx].delay_norm[t] * cfg.delay_spread_ns * 1e-9f;
        uint32_t h_phi = chanmod_hash((cfg.rng_seed ^ 0xA5A55A5AU) ^ (uint32_t)(t * 0x27d4eb2dU + 0x165667b1U));
        uint32_t h_psi = chanmod_hash(cfg.rng_seed ^ 0x3C6EF372U);
        float phi0 = (h_phi >> 8) * (6.28318530718f / 16777216.0f);
        float psi = (h_psi >> 8) * (6.28318530718f / 16777216.0f);
        float theta = 6.28318530718f * ((float)t + 0.5f) / (float)CHANMOD_NUM_TAPS + psi;
        float phase = phi0 + 6.28318530718f * cfg.doppler_hz * cosf(theta) * mid_time_s
                      - 6.28318530718f * df * tau;
        float s, c;
        sincosf(phase, &s, &c);
        hr += amp * c;
        hi += amp * s;
      }
    }

    // Apply fractional UL timing offset (phase ramp across subcarriers) + UL CFO (phase ramp across symbols)
    if (cfg.ul_timing_offset_ns != 0.0f || cfg.ul_cfo_hz != 0.0f) {
      float extra_phase = -6.28318530718f * df * (cfg.ul_timing_offset_ns * 1e-9f)
                          + 6.28318530718f * cfg.ul_cfo_hz * time_s;
      float es, ec;
      sincosf(extra_phase, &es, &ec);
      float nhr = hr * ec - hi * es;
      float nhi = hr * es + hi * ec;
      hr = nhr;
      hi = nhi;
    }

    acc_r += hr * xr - hi * xi;
    acc_i += hr * xi + hi * xr;

    if (cfg.ul_snr_db > 0.0f) {
      float nstd = 180.0f * pl_gain * exp10f(-0.05f * cfg.ul_snr_db);
      if (nstd > max_noise_std) {
        max_noise_std = nstd;
        noise_seed = cfg.rng_seed ^ 0x55AA55AAU;
      }
    }
  }

  if (max_noise_std > 0.0f) {
    float g0, g1;
    chanmod_gauss2(noise_seed, slot_lo, (sym << 16) | k, g0, g1);
    acc_r += max_noise_std * g0;
    acc_i += max_noise_std * g1;
  }

  oai_fd_c16_t out_val;
  out_val.r = clamp_i16(__float2int_rn(acc_r));
  out_val.i = clamp_i16(__float2int_rn(acc_i));
  shm_dev->ul_comb_grid[ul_idx][sym][k] = out_val;
}

static void chanmod_ul_worker_main(void)
{
  gpuStream_t stream = nullptr;
  int *h_ul_ids = nullptr, *d_ul_ids = nullptr;
  uint16_t *h_ul_masks = nullptr, *d_ul_masks = nullptr;
  oai_fd_chan_cfg_t *h_ul_cfgs = nullptr, *d_ul_cfgs = nullptr;

  gpuError_t err = gpuStreamCreateWithFlags(&stream, gpuStreamNonBlocking);
  if (err == gpuSuccess) err = gpuHostAlloc((void **)&h_ul_ids, OAI_FD_SHM_MAX_UES * sizeof(int), gpuHostAllocMapped);
  if (err == gpuSuccess) err = gpuHostGetDevicePointer((void **)&d_ul_ids, h_ul_ids, 0);
  if (err == gpuSuccess) err = gpuHostAlloc((void **)&h_ul_masks, OAI_FD_SHM_MAX_UES * sizeof(uint16_t), gpuHostAllocMapped);
  if (err == gpuSuccess) err = gpuHostGetDevicePointer((void **)&d_ul_masks, h_ul_masks, 0);
  if (err == gpuSuccess) err = gpuHostAlloc((void **)&h_ul_cfgs, OAI_FD_SHM_MAX_UES * sizeof(oai_fd_chan_cfg_t), gpuHostAllocMapped);
  if (err == gpuSuccess) err = gpuHostGetDevicePointer((void **)&d_ul_cfgs, h_ul_cfgs, 0);
  if (err != gpuSuccess) {
    fprintf(stderr, "[CHANMOD_UL] GPU alloc failed: %s\n", gpuGetErrorString(err));
    return;
  }

  while (!g_stop) {
    oai_fd_shm_region_t *shm = __atomic_load_n(&g_fd_shm_host, __ATOMIC_ACQUIRE);
    oai_fd_shm_region_t *shm_dev = __atomic_load_n(&g_fd_shm_dev, __ATOMIC_ACQUIRE);
    if (!shm || !shm_dev || __atomic_load_n(&shm->running, __ATOMIC_ACQUIRE) != 1U) {
      usleep(50000);
      continue;
    }

    __atomic_store_n(&shm->ul_chanmod_ready, 1U, __ATOMIC_RELEASE);
    uint64_t last_done = __atomic_load_n(&shm->ul_chanmod_done_slot, __ATOMIC_ACQUIRE);
    uint64_t stat_slots = 0, stat_gpu_ns = 0;
    auto last_stat = std::chrono::steady_clock::now();

    while (!g_stop && __atomic_load_n(&g_fd_shm_host, __ATOMIC_ACQUIRE) == shm &&
           __atomic_load_n(&shm->running, __ATOMIC_ACQUIRE) == 1U) {
      uint64_t req_slot = __atomic_load_n(&shm->ul_chanmod_req_slot, __ATOMIC_ACQUIRE);
      if (req_slot == last_done || req_slot == 0ULL) {
        uint32_t seq = __atomic_load_n(&shm->ul_chanmod_doorbell, __ATOMIC_ACQUIRE);
        __atomic_store_n(&shm->ul_chanmod_sleeping, 1U, __ATOMIC_SEQ_CST);
        req_slot = __atomic_load_n(&shm->ul_chanmod_req_slot, __ATOMIC_SEQ_CST);
        if ((req_slot == last_done || req_slot == 0ULL) && !g_stop &&
            __atomic_load_n(&g_fd_shm_host, __ATOMIC_ACQUIRE) == shm) {
          oai_fd_futex_wait(&shm->ul_chanmod_doorbell, seq, 5000000L);
        }
        __atomic_store_n(&shm->ul_chanmod_sleeping, 0U, __ATOMIC_RELEASE);
        continue;
      }

      const uint32_t ul_idx = (uint32_t)(req_slot % OAI_FD_SHM_UL_RING_SLOTS);
      const uint32_t n_sc = shm->n_sc_ul;
      int num_ul = 0;
      for (int u = 0; u < OAI_FD_SHM_MAX_UES; ++u) {
        if (__atomic_load_n(&shm->ues[u].state, __ATOMIC_ACQUIRE) != OAI_FD_UE_ACTIVE) continue;
        if (shm->ues[u].ul_abs_slot[ul_idx] != req_slot) continue;
        uint16_t mask = __atomic_load_n(&shm->ues[u].ul_sym_mask[ul_idx], __ATOMIC_ACQUIRE);
        if (mask == 0U) continue;
        h_ul_ids[num_ul] = u;
        h_ul_masks[num_ul] = mask;
        h_ul_cfgs[num_ul] = shm->ues[u].chan;
        num_ul++;
      }

      auto tg0 = std::chrono::steady_clock::now();
      if (num_ul == 0) {
        memset(shm->ul_comb_grid[ul_idx], 0, sizeof(shm->ul_comb_grid[ul_idx]));
      } else {
        const float scs_hz = (shm->slots_per_frame == 20) ? 30000.0f : 15000.0f;
        const float sym_dur_s = 0.01f / (float)(shm->slots_per_frame * OAI_FD_SHM_SYMS_PER_SLOT);
        dim3 grid(OAI_FD_SHM_SYMS_PER_SLOT, (n_sc + 255U) / 256U);
        fd_chanmod_ul_kernel<<<grid, 256, 0, stream>>>(
            shm_dev, d_ul_ids, d_ul_masks, d_ul_cfgs,
            num_ul, req_slot, ul_idx, n_sc, scs_hz, sym_dur_s);
        gpuStreamSynchronize(stream);
      }
      auto tg1 = std::chrono::steady_clock::now();
      stat_gpu_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(tg1 - tg0).count();
      stat_slots++;

      __atomic_store_n(&shm->ul_comb_abs_slot[ul_idx], req_slot, __ATOMIC_RELEASE);
      __atomic_store_n(&shm->ul_chanmod_done_slot, req_slot, __ATOMIC_RELEASE);
      last_done = req_slot;

      if (std::chrono::duration_cast<std::chrono::seconds>(tg1 - last_stat).count() >= 1) {
        if (stat_slots > 0) {
          shm->daemon_telem.chanmod_ul_gpu_us = (float)((double)stat_gpu_ns / (double)stat_slots / 1000.0);
        }
        stat_slots = stat_gpu_ns = 0;
        last_stat = tg1;
      }
    }
    if (__atomic_load_n(&g_fd_shm_host, __ATOMIC_ACQUIRE) == shm) {
      __atomic_store_n(&shm->ul_chanmod_ready, 0U, __ATOMIC_RELEASE);
    }
  }

  gpuStreamDestroy(stream);
  gpuFreeHost(h_ul_ids);
  gpuFreeHost(h_ul_masks);
  gpuFreeHost(h_ul_cfgs);
}

static void chanmod_worker_main(void)
{
  init_tdl_profiles_gpu();

  gpuStream_t stream = nullptr;
  int *h_active_ids = nullptr, *d_active_ids = nullptr;
  oai_fd_chan_cfg_t *h_cfgs = nullptr, *d_cfgs = nullptr;

  gpuError_t err = gpuStreamCreateWithFlags(&stream, gpuStreamNonBlocking);
  if (err == gpuSuccess) err = gpuHostAlloc((void **)&h_active_ids, OAI_FD_SHM_MAX_UES * sizeof(int), gpuHostAllocMapped);
  if (err == gpuSuccess) err = gpuHostGetDevicePointer((void **)&d_active_ids, h_active_ids, 0);
  if (err == gpuSuccess) err = gpuHostAlloc((void **)&h_cfgs, OAI_FD_SHM_MAX_UES * sizeof(oai_fd_chan_cfg_t), gpuHostAllocMapped);
  if (err == gpuSuccess) err = gpuHostGetDevicePointer((void **)&d_cfgs, h_cfgs, 0);
  if (err != gpuSuccess) {
    fprintf(stderr, "[CHANMOD] GPU alloc failed: %s\n", gpuGetErrorString(err));
    return;
  }

  while (!g_stop) {
    int fd = shm_open(OAI_FD_SHM_NAME, O_RDWR, 0);
    if (fd < 0) {
      usleep(100000);
      continue;
    }
    void *ptr = mmap(nullptr, sizeof(oai_fd_shm_region_t), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
      close(fd);
      usleep(100000);
      continue;
    }
    auto *shm = static_cast<oai_fd_shm_region_t *>(ptr);
    if (shm->magic != OAI_FD_SHM_MAGIC || shm->version != OAI_FD_SHM_VERSION ||
        __atomic_load_n(&shm->running, __ATOMIC_ACQUIRE) != 1U) {
      munmap(shm, sizeof(oai_fd_shm_region_t));
      close(fd);
      usleep(100000);
      continue;
    }

    // Zero-copy map POSIX SHM directly into GPU address space (eliminates 4+ MB/slot CPU scatter!)
    oai_fd_shm_region_t *shm_dev = nullptr;
    cudaError_t reg_err = cudaHostRegister(shm, sizeof(oai_fd_shm_region_t), cudaHostRegisterMapped);
    if (reg_err == cudaSuccess) {
      reg_err = cudaHostGetDevicePointer((void **)&shm_dev, shm, 0);
    }
    if (reg_err != cudaSuccess) {
      fprintf(stderr, "[CHANMOD] cudaHostRegister(%s) failed: %s\n", OAI_FD_SHM_NAME, cudaGetErrorString(reg_err));
      munmap(shm, sizeof(oai_fd_shm_region_t));
      close(fd);
      usleep(500000);
      continue;
    }

    __atomic_store_n(&g_fd_shm_host, shm, __ATOMIC_RELEASE);
    __atomic_store_n(&g_fd_shm_dev, shm_dev, __ATOMIC_RELEASE);
    __atomic_store_n(&shm->chanmod_daemon_ready, 1U, __ATOMIC_RELEASE);
    fprintf(stdout, "[CHANMOD] Attached zero-copy to %s (n_sc=%u, chanmod_enabled=%u)\n",
            OAI_FD_SHM_NAME, shm->n_sc_dl, shm->chanmod_enabled);
    fflush(stdout);

    uint64_t last_slot = __atomic_load_n(&shm->dl_raw_abs_slot, __ATOMIC_ACQUIRE);
    uint64_t stat_slots = 0, stat_ues_sum = 0, stat_gpu_ns = 0, stat_tot_ns = 0;
    auto last_stat = std::chrono::steady_clock::now();

    while (!g_stop && __atomic_load_n(&shm->running, __ATOMIC_ACQUIRE) == 1U) {
      uint64_t raw_slot = __atomic_load_n(&shm->dl_raw_abs_slot, __ATOMIC_ACQUIRE);
      if (raw_slot <= last_slot) {
        uint32_t seq = __atomic_load_n(&shm->chanmod_doorbell, __ATOMIC_ACQUIRE);
        __atomic_store_n(&shm->chanmod_sleeping, 1U, __ATOMIC_SEQ_CST);
        raw_slot = __atomic_load_n(&shm->dl_raw_abs_slot, __ATOMIC_SEQ_CST);
        if (raw_slot <= last_slot && !g_stop && __atomic_load_n(&shm->running, __ATOMIC_ACQUIRE) == 1U) {
          oai_fd_futex_wait(&shm->chanmod_doorbell, seq, 5000000L);
          struct stat st_buf;
          if (fstat(fd, &st_buf) == 0 && st_buf.st_nlink == 0) {
            __atomic_store_n(&shm->chanmod_sleeping, 0U, __ATOMIC_RELEASE);
            break;  // nr-oru recreated /oai_oru_fd after ungraceful exit; re-attach
          }
        }
        __atomic_store_n(&shm->chanmod_sleeping, 0U, __ATOMIC_RELEASE);
        continue;
      }

      auto t0 = std::chrono::steady_clock::now();
      last_slot = raw_slot;
      const uint32_t r_idx = (uint32_t)(raw_slot % OAI_FD_SHM_DL_RING_SLOTS);
      const uint32_t u_idx = (uint32_t)(raw_slot % OAI_FD_SHM_UE_DL_SLOTS);
      const uint16_t sym_mask = (shm->dl_slot_abs[r_idx] == raw_slot)
                                    ? __atomic_load_n(&shm->dl_sym_mask[r_idx], __ATOMIC_ACQUIRE)
                                    : 0U;

      int num_active = 0;
      if (sym_mask != 0U) {
        for (int u = 0; u < OAI_FD_SHM_MAX_UES; ++u) {
          if (__atomic_load_n(&shm->ues[u].state, __ATOMIC_ACQUIRE) == OAI_FD_UE_ACTIVE) {
            if (shm->ues[u].chan.dl_sleep != 0U) continue;
            h_active_ids[num_active] = u;
            h_cfgs[num_active] = shm->ues[u].chan;
            num_active++;
          }
        }
      }

      if (num_active > 0) {
        auto tg0 = std::chrono::steady_clock::now();
        const uint32_t n_sc = shm->n_sc_dl;
        const float scs_hz = (shm->slots_per_frame == 20) ? 30000.0f : 15000.0f;
        const float sym_dur_s = 0.01f / (float)(shm->slots_per_frame * OAI_FD_SHM_SYMS_PER_SLOT);
        const uint32_t n_chunks = (n_sc + 511U) / 512U;
        dim3 grid((uint32_t)num_active, n_chunks > 0U ? n_chunks : 1U);
        fd_chanmod_dl_kernel<<<grid, 256, 0, stream>>>(
            &shm_dev->dl_grid[r_idx][0][0], shm_dev, d_active_ids, d_cfgs,
            raw_slot, u_idx, sym_mask, n_sc, scs_hz, sym_dur_s);
        gpuStreamSynchronize(stream);
        auto tg1 = std::chrono::steady_clock::now();
        stat_gpu_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(tg1 - tg0).count();

        for (int a = 0; a < num_active; ++a) {
          oai_fd_ue_slot_t *us = &shm->ues[h_active_ids[a]];
          us->dl_abs_slot[u_idx] = raw_slot;
          __atomic_store_n(&us->dl_sym_mask[u_idx], sym_mask, __ATOMIC_RELEASE);
        }
        stat_slots++;
        stat_ues_sum += (uint64_t)num_active;
      }

      // Publish faded slot to all UEs and wake them
      __atomic_store_n(&shm->dl_pub_abs_slot, raw_slot, __ATOMIC_RELEASE);
      __atomic_fetch_add(&shm->dl_futex, 1U, __ATOMIC_ACQ_REL);
      oai_fd_futex_wake_all(&shm->dl_futex);

      auto t1 = std::chrono::steady_clock::now();
      uint64_t dt_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
      if (num_active > 0) {
        stat_tot_ns += dt_ns;
        shm->chanmod_batches++;
        shm->chanmod_last_ns = dt_ns;
      }

      if (std::chrono::duration_cast<std::chrono::seconds>(t1 - last_stat).count() >= 10) {
        // Reap any SIGKILLed UE slots so GPU doesn't waste work on dead UEs
        for (int u = 0; u < OAI_FD_SHM_MAX_UES; ++u) {
          uint32_t st = __atomic_load_n(&shm->ues[u].state, __ATOMIC_ACQUIRE);
          if (st == OAI_FD_UE_ACTIVE) {
            pid_t p = (pid_t)shm->ues[u].pid;
            if (p > 0 && kill(p, 0) != 0 && errno == ESRCH) {
              __atomic_compare_exchange_n(&shm->ues[u].state, &st, OAI_FD_UE_FREE, false,
                                          __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
            }
          }
        }
        if (stat_slots > 0) {
          float avg_gpu = (float)((double)stat_gpu_ns / (double)stat_slots / 1000.0);
          float avg_tot = (float)((double)stat_tot_ns / (double)stat_slots / 1000.0);
          shm->daemon_telem.active_ues = (uint32_t)((double)stat_ues_sum / (double)stat_slots + 0.5);
          shm->daemon_telem.chanmod_dl_gpu_us = avg_gpu;
          shm->daemon_telem.chanmod_dl_tot_us = avg_tot;
          struct timespec ts_now;
          clock_gettime(CLOCK_MONOTONIC, &ts_now);
          shm->daemon_telem.last_update_ns = (uint64_t)ts_now.tv_sec * 1000000000ULL + (uint64_t)ts_now.tv_nsec;
          fprintf(stdout, "[CHANMOD] %lu DL slots, avg %.1f active UEs, avg_gpu=%.1f us, avg_total=%.1f us\n",
                  (unsigned long)stat_slots, (double)stat_ues_sum / (double)stat_slots,
                  (double)avg_gpu, (double)avg_tot);
          fflush(stdout);
        }
        stat_slots = stat_ues_sum = stat_gpu_ns = stat_tot_ns = 0;
        last_stat = t1;
      }
    }

    __atomic_store_n(&shm->chanmod_daemon_ready, 0U, __ATOMIC_RELEASE);
    __atomic_store_n(&g_fd_shm_dev, nullptr, __ATOMIC_RELEASE);
    __atomic_store_n(&g_fd_shm_host, nullptr, __ATOMIC_RELEASE);
    cudaDeviceSynchronize();
    cudaHostUnregister(shm);
    munmap(shm, sizeof(oai_fd_shm_region_t));
    close(fd);
    if (!g_stop) {
      fprintf(stdout, "[CHANMOD] Detached from %s, waiting for nr-oru...\n", OAI_FD_SHM_NAME);
      fflush(stdout);
      usleep(100000);
    }
  }

  gpuStreamDestroy(stream);
  gpuFreeHost(h_active_ids);
  gpuFreeHost(h_cfgs);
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
  uint64_t sum_in_ns = 0, sum_gpu_ns = 0;
  auto last_stat = std::chrono::steady_clock::now();

  struct BatchSlice {
    int slot;
    int offset;
    int count;
  };
  BatchSlice slices[NBUF][POLAR_SHM_MAX_UES];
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
            auto &slot = region->slots[slices[b][s].slot];
            int off = slices[b][s].offset;
            int cnt = slices[b][s].count;
            for (int c = 0; c < cnt; ++c) {
              slot.fused.out_payload[c] = h_out[b][off + c].payload;
              slot.fused.out_crc_xor[c] = h_out[b][off + c].crc_xor;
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
    total_batches++;
    total_cands += (uint64_t)batch_total[b];
    total_ue_reqs += (uint64_t)num_slices[b];
    __atomic_store_n(&buf_state[b], 2U, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&waker_sleeping, __ATOMIC_SEQ_CST) != 0U) {
      __atomic_fetch_add(&waker_doorbell, 1U, __ATOMIC_ACQ_REL);
      polar_futex_wake_one(&waker_doorbell);
    }
  };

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
          oai_fd_shm_region_t *fd_host = __atomic_load_n(&g_fd_shm_host, __ATOMIC_ACQUIRE);
          oai_fd_shm_region_t *fd_dev = __atomic_load_n(&g_fd_shm_dev, __ATOMIC_ACQUIRE);
          if (req.is_freq_domain == 2 && fd_host && fd_dev && req.fd_ue_slot < OAI_FD_SHM_MAX_UES) {
            const uint64_t f_abs = req.fd_abs_slot;
            const bool use_faded = (__atomic_load_n(&fd_host->chanmod_enabled, __ATOMIC_ACQUIRE) != 0U);
            const uint32_t u_idx = (uint32_t)(f_abs % OAI_FD_SHM_UE_DL_SLOTS);
            const uint32_t r_idx = (uint32_t)(f_abs % OAI_FD_SHM_DL_RING_SLOTS);
            for (int s = 0; s < nsym; ++s) {
              const uint32_t sym = (uint32_t)req.start_symb + (uint32_t)s;
              if (sym < OAI_FD_SHM_SYMS_PER_SLOT) {
                const oai_fd_c16_t *p = use_faded
                                            ? fd_dev->ues[req.fd_ue_slot].dl_grid[u_idx][sym]
                                            : fd_dev->dl_grid[r_idx][sym];
                sym_fd_ptr[s] = reinterpret_cast<const int16_t *>(p);
              }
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

          uint32_t ss_occ_llr_base[POLAR_GPU_MAX_SS][4];
          for (int ss_i = 0; ss_i < (int)req.num_ss && ss_i < POLAR_GPU_MAX_SS; ++ss_i) {
            const auto &sd = req.ss[ss_i];
            for (int occ = 0; occ < (int)sd.num_mon_occ && occ < 4; ++occ) {
              ss_occ_llr_base[ss_i][occ] = pdcch_llr_pos;
              uint32_t dur = sd.duration;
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
          slices[free_b][ns++] = {u, total_fused, n};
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
        oai_fd_shm_region_t *fd_host = __atomic_load_n(&g_fd_shm_host, __ATOMIC_ACQUIRE);
        if (fd_host) {
          fd_host->daemon_telem.pdcch_gpu_us = (float)avg_gpu;
          fd_host->daemon_telem.pdcch_avg_ues = (float)avg_ues;
          fd_host->daemon_telem.pdcch_batches_sec = (uint32_t)(total_batches / 2ULL);
        }
        fprintf(stdout, "[GPU_DAEMON] active_ues=%d batches=%lu cands=%lu fused=%lu avg_cands=%.1f avg_ues=%.1f in=%.1fus gpu=%.1fus out=%.1fus\n",
                active_ues, (unsigned long)total_batches, (unsigned long)total_cands, (unsigned long)total_fused_reqs,
                avg_batch, avg_ues, avg_in, avg_gpu, avg_out);
        fflush(stdout);
      }
      total_batches = 0;
      total_cands = 0;
      total_ue_reqs = 0;
      total_fused_reqs = 0;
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
