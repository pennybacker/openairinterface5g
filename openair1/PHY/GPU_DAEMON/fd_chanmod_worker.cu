/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 *
 * Zero-copy GPU frequency-domain DL & UL 3GPP TDL channel emulation workers
 * for oai_gpu_daemon (/oai_oru_fd SHM v3).
 */
#include "gpu_daemon_common.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static __device__ __forceinline__ int16_t clamp_i16(int32_t v)
{
  if (v > 32767) return 32767;
  if (v < -32768) return -32768;
  return (int16_t)v;
}

#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
#define gpuStream_t hipStream_t
#define gpuError_t hipError_t
#define gpuSuccess hipSuccess
#define gpuStreamNonBlocking hipStreamNonBlocking
#define gpuStreamCreateWithFlags hipStreamCreateWithFlags
#define gpuStreamDestroy hipStreamDestroy
#define gpuStreamSynchronize hipStreamSynchronize
#define gpuHostAlloc hipHostMalloc
#define gpuHostAllocMapped hipHostMallocMapped
#define gpuHostGetDevicePointer hipHostGetDevicePointer
#define gpuFreeHost hipHostFree
#define gpuMemcpyToSymbol hipMemcpyToSymbol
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
#define gpuHostAlloc cudaHostAlloc
#define gpuHostAllocMapped cudaHostAllocMapped
#define gpuHostGetDevicePointer cudaHostGetDevicePointer
#define gpuFreeHost cudaFreeHost
#define gpuMemcpyToSymbol cudaMemcpyToSymbol
#define gpuGetErrorString cudaGetErrorString
#endif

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
                                     oai_fd_shm_header_t *__restrict__ shm_dev,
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
      const oai_fd_c16_t raw = dl_raw[(size_t)sym * shm_dev->sc_stride + k];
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
      oai_fd_ue_dl_grid(shm_dev, shm_dev, (uint32_t)ue_id, u_idx, sym)[k] = out_val;
    }
  }
}

oai_fd_shm_header_t *g_fd_shm_host = nullptr;
oai_fd_shm_header_t *g_fd_shm_dev = nullptr;

// GPU UL channel emulation + multi-UE combiner kernel:
// Applies per-UE UL pathloss, TDL fading, fractional timing offset phase ramp, CFO phase ramp,
// and AWGN, then sums all transmitting UEs into shm_dev->ul_comb_grid[ul_idx][sym][k].
__global__ void fd_chanmod_ul_kernel(oai_fd_shm_header_t *__restrict__ shm_dev,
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
    const oai_fd_c16_t raw = oai_fd_ue_ul_grid(shm_dev, shm_dev, (uint32_t)ue_id, ul_idx, sym)[k];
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
  oai_fd_ul_comb_grid(shm_dev, shm_dev, ul_idx, sym)[k] = out_val;
}

void chanmod_ul_worker_main(void)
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
    oai_fd_shm_header_t *shm = __atomic_load_n(&g_fd_shm_host, __ATOMIC_ACQUIRE);
    oai_fd_shm_header_t *shm_dev = __atomic_load_n(&g_fd_shm_dev, __ATOMIC_ACQUIRE);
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

      const uint32_t ul_idx = (uint32_t)(req_slot % shm->ul_ring_slots);
      const uint32_t n_sc = shm->n_sc_ul;
      int num_ul = 0;
      for (uint32_t u = 0; u < shm->max_ues; ++u) {
        oai_fd_ue_meta_t *um = oai_fd_ue_meta(shm, shm, u);
        if (__atomic_load_n(&um->state, __ATOMIC_ACQUIRE) != OAI_FD_UE_ACTIVE) continue;
        if (um->ul_abs_slot[ul_idx] != req_slot) continue;
        uint16_t mask = __atomic_load_n(&um->ul_sym_mask[ul_idx], __ATOMIC_ACQUIRE);
        if (mask == 0U) continue;
        h_ul_ids[num_ul] = (int)u;
        h_ul_masks[num_ul] = mask;
        h_ul_cfgs[num_ul] = um->chan;
        num_ul++;
      }

      auto tg0 = std::chrono::steady_clock::now();
      if (num_ul == 0) {
        memset(oai_fd_ul_comb_grid(shm, shm, ul_idx, 0), 0,
               (size_t)OAI_FD_SHM_SYMS_PER_SLOT * shm->sc_stride * sizeof(oai_fd_c16_t));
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

      __atomic_store_n(&oai_fd_ul_comb_abs(shm, shm)[ul_idx], req_slot, __ATOMIC_RELEASE);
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

void chanmod_worker_main(void)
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
    struct stat st_fd;
    if (fstat(fd, &st_fd) != 0 || (size_t)st_fd.st_size < sizeof(oai_fd_shm_header_t)) {
      close(fd);
      usleep(100000);
      continue;
    }
    const size_t map_size = (size_t)st_fd.st_size;
    void *ptr = mmap(nullptr, map_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
      close(fd);
      usleep(100000);
      continue;
    }
    auto *shm = static_cast<oai_fd_shm_header_t *>(ptr);
    if (shm->magic != OAI_FD_SHM_MAGIC || shm->version != OAI_FD_SHM_VERSION ||
        shm->total_size != (uint64_t)map_size ||
        __atomic_load_n(&shm->running, __ATOMIC_ACQUIRE) != 1U) {
      munmap(shm, map_size);
      close(fd);
      usleep(100000);
      continue;
    }

    // Zero-copy map POSIX SHM directly into GPU address space (eliminates 4+ MB/slot CPU scatter!)
    oai_fd_shm_header_t *shm_dev = nullptr;
    cudaError_t reg_err = cudaHostRegister(shm, map_size, cudaHostRegisterMapped);
    if (reg_err == cudaSuccess) {
      reg_err = cudaHostGetDevicePointer((void **)&shm_dev, shm, 0);
    }
    if (reg_err != cudaSuccess) {
      fprintf(stderr, "[CHANMOD] cudaHostRegister(%s) failed: %s\n", OAI_FD_SHM_NAME, cudaGetErrorString(reg_err));
      munmap(shm, map_size);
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
      const uint32_t r_idx = (uint32_t)(raw_slot % shm->dl_ring_slots);
      const uint32_t u_idx = (uint32_t)(raw_slot % shm->ue_dl_slots);
      const uint16_t sym_mask = (oai_fd_dl_slot_abs(shm, shm)[r_idx] == raw_slot)
                                    ? __atomic_load_n(&oai_fd_dl_sym_mask(shm, shm)[r_idx], __ATOMIC_ACQUIRE)
                                    : 0U;

      int num_active = 0;
      if (sym_mask != 0U) {
        for (uint32_t u = 0; u < shm->max_ues; ++u) {
          oai_fd_ue_meta_t *um = oai_fd_ue_meta(shm, shm, u);
          if (__atomic_load_n(&um->state, __ATOMIC_ACQUIRE) == OAI_FD_UE_ACTIVE) {
            if (um->chan.dl_sleep != 0U) continue;
            h_active_ids[num_active] = (int)u;
            h_cfgs[num_active] = um->chan;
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
            oai_fd_dl_grid(shm_dev, shm, r_idx, 0), shm_dev, d_active_ids, d_cfgs,
            raw_slot, u_idx, sym_mask, n_sc, scs_hz, sym_dur_s);
        gpuStreamSynchronize(stream);
        auto tg1 = std::chrono::steady_clock::now();
        stat_gpu_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(tg1 - tg0).count();

        for (int a = 0; a < num_active; ++a) {
          oai_fd_ue_meta_t *us = oai_fd_ue_meta(shm, shm, (uint32_t)h_active_ids[a]);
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
        for (uint32_t u = 0; u < shm->max_ues; ++u) {
          oai_fd_ue_meta_t *um = oai_fd_ue_meta(shm, shm, u);
          oai_shm_reap_if_dead(&um->state, OAI_FD_UE_ACTIVE, OAI_FD_UE_FREE, um->pid);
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
    munmap(shm, map_size);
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

