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

static __host__ __device__ __forceinline__ int16_t clamp_i16(int32_t v)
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
#define CHANMOD_REF_SIG_RMS 936.0f     // Calibrated RE complex RMS of OCUDU 7.2x DL grid
#define CHANMOD_UL_REF_SIG_RMS 664.0f  // Calibrated RE complex RMS of OAI UE 100 MHz UL grid
#define CHANMOD_MAX_RBS 288U
#define CHANMOD_MAX_SC_STRIDE 3280U

struct ChanmodTdlProfile {
  float delay_norm[CHANMOD_NUM_TAPS];
  float amp[CHANMOD_NUM_TAPS];
};

// Compact 160-byte per-UE tap-domain TDD reciprocity state (~100 KiB total for 640 UEs: 100% L2-cache resident!)
struct __align__(64) RecipTapEntry {
  float tap_r[CHANMOD_NUM_TAPS];
  float tap_i[CHANMOD_NUM_TAPS];
  float tap_tau[CHANMOD_NUM_TAPS];
  uint32_t slot_lo;
  uint32_t meta;
  uint32_t pad[2];
};

__constant__ ChanmodTdlProfile c_tdl_profiles[3];
static ChanmodTdlProfile g_host_tdl_profiles[3];
static volatile int g_tdl_profiles_ready = 0;

// Shared coherent unified-memory tap-domain TDD reciprocity cache (~100 KiB for 640 UEs, zero LPDDR5X pressure)
static RecipTapEntry *g_tap_cache_host = nullptr;
static RecipTapEntry *g_tap_cache_dev = nullptr;
static uint32_t g_tap_cache_done_slot = 0;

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
  for (int m = 0; m < 3; ++m) {
    float psum = 0.0f;
    for (int t = 0; t < CHANMOD_NUM_TAPS; ++t) psum += powf(10.0f, ps[m][t] * 0.1f);
    float inv_sqrt_p = 1.0f / sqrtf(psum);
    for (int t = 0; t < CHANMOD_NUM_TAPS; ++t) {
      g_host_tdl_profiles[m].delay_norm[t] = ds[m][t];
      g_host_tdl_profiles[m].amp[t] = sqrtf(powf(10.0f, ps[m][t] * 0.1f)) * inv_sqrt_p;
    }
  }
  cudaMemcpyToSymbol(c_tdl_profiles, g_host_tdl_profiles, sizeof(g_host_tdl_profiles));
  __atomic_store_n(&g_tdl_profiles_ready, 1, __ATOMIC_RELEASE);
}

static __host__ __device__ __forceinline__ uint32_t chanmod_coh_slots(float doppler_hz)
{
  if (doppler_hz <= 1.0f) return 16U;
  uint32_t s = (uint32_t)(80.0f / doppler_hz);
  if (s < 2U) s = 2U;
  if (s > 16U) s = 16U;
  return s;
}

static __host__ __device__ __forceinline__ uint32_t chanmod_hash(uint32_t x)
{
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}

static __host__ __device__ __forceinline__ void chanmod_gauss2(uint32_t seed, uint32_t slot_lo, uint32_t sym_k,
                                                               float &g0, float &g1)
{
  // Fast SFU-free 4-byte Irwin-Hall Gaussian approx: exact mean=0, exact var=1.0
  uint32_t h0 = chanmod_hash(seed ^ (slot_lo * 0x9e3779b9U) ^ (sym_k * 0x85ebca6bU));
  uint32_t h1 = chanmod_hash(h0 ^ 0xc2b2ae35U);
  int32_t s0 = (int32_t)(h0 & 0xFFU) + (int32_t)((h0 >> 8) & 0xFFU)
             + (int32_t)((h0 >> 16) & 0xFFU) + (int32_t)(h0 >> 24) - 510;
  int32_t s1 = (int32_t)(h1 & 0xFFU) + (int32_t)((h1 >> 8) & 0xFFU)
             + (int32_t)((h1 >> 16) & 0xFFU) + (int32_t)(h1 >> 24) - 510;
  g0 = (float)s0 * (1.0f / 147.80054f);
  g1 = (float)s1 * (1.0f / 147.80054f);
}

__global__ void fd_chanmod_dl_kernel(const oai_fd_c16_t *__restrict__ dl_raw,
                                     const uint64_t *__restrict__ dl_rb_masks,
                                     oai_fd_shm_header_t *__restrict__ shm_dev,
                                     const int *__restrict__ active_ids,
                                     const oai_fd_chan_cfg_t *__restrict__ cfgs,
                                     const uint16_t *__restrict__ active_rbs,
                                     RecipTapEntry *__restrict__ tap_cache,
                                     uint64_t abs_slot,
                                     uint32_t u_idx,
                                     uint16_t sym_mask,
                                     uint32_t num_active_rbs,
                                     uint32_t n_sc,
                                     float scs_hz,
                                     float sym_dur_s)
{
  const uint32_t a = blockIdx.x;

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
  const uint32_t slot_lo = (uint32_t)abs_slot;
  if (is_tdl && threadIdx.x < CHANMOD_NUM_TAPS) {
    const int t = threadIdx.x;
    const int prof_idx = (int)(model - OAI_FD_CHAN_TDL_A);
    // Unit-pathloss normalized taps for TDD reciprocity across DL and UL
    const float amp = c_tdl_profiles[prof_idx].amp[t];
    const float tau = c_tdl_profiles[prof_idx].delay_norm[t] * cfg.delay_spread_ns * 1e-9f;
    uint32_t h_phi = chanmod_hash(cfg.rng_seed ^ (uint32_t)(t * 0x27d4eb2dU + 0x165667b1U));
    uint32_t h_psi = chanmod_hash(cfg.rng_seed ^ 0x517cc1b7U);
    float phi0 = (h_phi >> 8) * (6.28318530718f / 16777216.0f);
    float psi = (h_psi >> 8) * (6.28318530718f / 16777216.0f);
    float theta = 6.28318530718f * ((float)t + 0.5f) / (float)CHANMOD_NUM_TAPS + psi;
    float time_s = (float)((abs_slot % 2000000ULL) * 14ULL + 7ULL) * sym_dur_s;
    float phase = phi0 + 6.28318530718f * cfg.doppler_hz * __cosf(theta) * time_s;
    float sp, cp;
    __sincosf(phase, &sp, &cp);
    const float tr_norm = amp * cp;
    const float ti_norm = amp * sp;
    s_tap_r[t] = tr_norm * pl_gain;
    s_tap_i[t] = ti_norm * pl_gain;
    s_tap_tau[t] = tau;
    // Publish compact 12-tap reciprocal state ONCE per UE per slot (blockIdx.y == 0 only -> 100 KiB total!)
    if (blockIdx.y == 0 && tap_cache != nullptr) {
      RecipTapEntry &te = tap_cache[ue_id];
      te.tap_r[t] = tr_norm;
      te.tap_i[t] = ti_norm;
      te.tap_tau[t] = tau;
      if (t == 0) {
        te.meta = (cfg.cfg_seq << 3) | (model & 7U);
        te.slot_lo = slot_lo;
      }
    }
  }
  __syncthreads();

  const uint32_t sc_idx = blockIdx.y * blockDim.x + threadIdx.x;
  const uint32_t total_active_sc = num_active_rbs * 12U;
  if (sc_idx >= total_active_sc) return;

  const uint32_t rb = (uint32_t)active_rbs[sc_idx / 12U];
  const uint32_t k = rb * 12U + (sc_idx % 12U);
  const uint32_t rb_w = rb >> 6;
  const uint64_t rb_bit = 1ULL << (rb & 63U);
  const float half_sc = 0.5f * (float)n_sc;
  const uint32_t sc_stride = shm_dev->sc_stride;

  float hr = pl_gain, hi = 0.0f;
  if (is_tdl) {
    hr = 0.0f;
    hi = 0.0f;
    float df = ((float)k - half_sc) * scs_hz;
    #pragma unroll
    for (int t = 0; t < CHANMOD_NUM_TAPS; ++t) {
      float ang = -6.28318530718f * df * s_tap_tau[t];
      float s, c;
      __sincosf(ang, &s, &c);
      hr += s_tap_r[t] * c - s_tap_i[t] * s;
      hi += s_tap_r[t] * s + s_tap_i[t] * c;
    }
  }

  for (uint32_t m = sym_mask; m != 0U; m &= (m - 1U)) {
    const uint32_t sym = (uint32_t)(__ffs(m) - 1);
    if ((dl_rb_masks[sym * OAI_FD_SHM_RB_WORDS + rb_w] & rb_bit) == 0ULL) continue;
    const oai_fd_c16_t raw = dl_raw[(size_t)sym * sc_stride + k];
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
    const uint32_t rb = k / 12U;
    const oai_fd_ue_meta_t *um = oai_fd_ue_meta(shm_dev, shm_dev, (uint32_t)ue_id);
    if ((um->ul_rb_mask[ul_idx][sym][rb >> 6] & (1ULL << (rb & 63U))) == 0ULL) continue;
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
        float phase = phi0 + 6.28318530718f * cfg.doppler_hz * __cosf(theta) * mid_time_s
                      - 6.28318530718f * df * tau;
        float s, c;
        __sincosf(phase, &s, &c);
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
  int *h_ul_ids = new int[OAI_FD_SHM_MAX_UES];
  uint16_t *h_ul_masks = new uint16_t[OAI_FD_SHM_MAX_UES];
  oai_fd_chan_cfg_t *h_ul_cfgs = new oai_fd_chan_cfg_t[OAI_FD_SHM_MAX_UES];
  uint64_t (*h_ul_ue_rb_union)[OAI_FD_SHM_RB_WORDS] = new uint64_t[OAI_FD_SHM_MAX_UES][OAI_FD_SHM_RB_WORDS];
  uint16_t h_active_ul_rbs[CHANMOD_MAX_RBS];
  bool ue_taps_ready[OAI_FD_SHM_MAX_UES];
  int ue_last_rb[OAI_FD_SHM_MAX_UES];
  uint32_t ue_step_cnt[OAI_FD_SHM_MAX_UES];
  float (*ue_tap_r)[CHANMOD_NUM_TAPS] = new float[OAI_FD_SHM_MAX_UES][CHANMOD_NUM_TAPS];
  float (*ue_tap_i)[CHANMOD_NUM_TAPS] = new float[OAI_FD_SHM_MAX_UES][CHANMOD_NUM_TAPS];
  float (*ue_tap_tau)[CHANMOD_NUM_TAPS] = new float[OAI_FD_SHM_MAX_UES][CHANMOD_NUM_TAPS];
  float (*ue_step_c)[CHANMOD_NUM_TAPS] = new float[OAI_FD_SHM_MAX_UES][CHANMOD_NUM_TAPS];
  float (*ue_step_s)[CHANMOD_NUM_TAPS] = new float[OAI_FD_SHM_MAX_UES][CHANMOD_NUM_TAPS];
  float (*ue_cur_r)[CHANMOD_NUM_TAPS] = new float[OAI_FD_SHM_MAX_UES][CHANMOD_NUM_TAPS];
  float (*ue_cur_i)[CHANMOD_NUM_TAPS] = new float[OAI_FD_SHM_MAX_UES][CHANMOD_NUM_TAPS];

  // UL-owned single-writer cache for band-edge PRBs not recently transmitted on DL
  const size_t ul_h_elems = (size_t)OAI_FD_SHM_MAX_UES * CHANMOD_MAX_SC_STRIDE;
  const size_t ul_rb_elems = (size_t)OAI_FD_SHM_MAX_UES * CHANMOD_MAX_RBS;
  float2 *ul_h_cache = new float2[ul_h_elems];
  uint32_t *ul_rb_slot = new uint32_t[ul_rb_elems];
  uint32_t *ul_rb_meta = new uint32_t[ul_rb_elems];

  while (!g_stop) {
    oai_fd_shm_header_t *shm = __atomic_load_n(&g_fd_shm_host, __ATOMIC_ACQUIRE);
    if (!shm || __atomic_load_n(&shm->running, __ATOMIC_ACQUIRE) != 1U ||
        __atomic_load_n(&g_tdl_profiles_ready, __ATOMIC_ACQUIRE) == 0) {
      usleep(50000);
      continue;
    }

    memset(ul_rb_slot, 0xFF, ul_rb_elems * sizeof(uint32_t));
    memset(ul_rb_meta, 0, ul_rb_elems * sizeof(uint32_t));
    __atomic_store_n(&shm->ul_chanmod_ready, 1U, __ATOMIC_RELEASE);
    uint64_t last_done = __atomic_load_n(&shm->ul_chanmod_done_slot, __ATOMIC_ACQUIRE);
    uint64_t stat_slots = 0, stat_gpu_ns = 0;
    uint64_t stat_log_slots = 0, stat_log_ns = 0, stat_log_ues = 0, stat_log_rbs = 0;
    uint64_t stat_dl_hits = 0, stat_ul_hits = 0, stat_misses = 0;
    auto last_stat = std::chrono::steady_clock::now();
    auto last_log = last_stat;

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
      const uint32_t n_rb = shm->n_rb_ul;
      int num_ul = 0;
      bool any_ul_fx = false;
      uint64_t global_ul_rb[OAI_FD_SHM_RB_WORDS] = {0};

      for (uint32_t u = 0; u < shm->max_ues; ++u) {
        oai_fd_ue_meta_t *um = oai_fd_ue_meta(shm, shm, u);
        if (__atomic_load_n(&um->state, __ATOMIC_ACQUIRE) != OAI_FD_UE_ACTIVE) continue;
        if (um->ul_abs_slot[ul_idx] != req_slot) continue;
        uint16_t mask = __atomic_load_n(&um->ul_sym_mask[ul_idx], __ATOMIC_ACQUIRE);
        if (mask == 0U) continue;
        h_ul_ids[num_ul] = (int)u;
        h_ul_masks[num_ul] = mask;
        const oai_fd_chan_cfg_t c = um->chan;
        h_ul_cfgs[num_ul] = c;
        if (c.ul_chan_model != OAI_FD_CHAN_NONE || c.ul_pathloss_db != 0.0f ||
            c.ul_snr_db > 0.0f || c.ul_timing_offset_ns != 0.0f || c.ul_cfo_hz != 0.0f) {
          any_ul_fx = true;
        }
        uint64_t *ur = h_ul_ue_rb_union[num_ul];
        for (uint32_t w = 0; w < OAI_FD_SHM_RB_WORDS; ++w) ur[w] = 0ULL;
        for (uint32_t m = mask; m != 0U; m &= (m - 1U)) {
          uint32_t sym = (uint32_t)__builtin_ctz(m);
          const uint64_t *rm = um->ul_rb_mask[ul_idx][sym];
          for (uint32_t w = 0; w < OAI_FD_SHM_RB_WORDS; ++w) {
            ur[w] |= rm[w];
            global_ul_rb[w] |= rm[w];
          }
        }
        ue_taps_ready[num_ul] = false;
        ue_last_rb[num_ul] = -2;
        ue_step_cnt[num_ul] = 0U;
        num_ul++;
      }

      uint32_t num_active_ul_rbs = 0;
      for (uint32_t w = 0; w < OAI_FD_SHM_RB_WORDS; ++w) {
        uint64_t bits = global_ul_rb[w];
        while (bits) {
          uint32_t b = (uint32_t)__builtin_ctzll(bits);
          bits &= bits - 1ULL;
          uint32_t rb = (w << 6) + b;
          if (rb < n_rb && num_active_ul_rbs < CHANMOD_MAX_RBS) {
            h_active_ul_rbs[num_active_ul_rbs++] = (uint16_t)rb;
          }
        }
      }

      auto tg0 = std::chrono::steady_clock::now();
      memset(oai_fd_ul_comb_grid(shm, shm, ul_idx, 0), 0,
             (size_t)OAI_FD_SHM_SYMS_PER_SLOT * shm->sc_stride * sizeof(oai_fd_c16_t));

      if (num_ul > 0 && num_active_ul_rbs > 0U && !any_ul_fx) {
        for (int a = 0; a < num_ul; ++a) {
          const uint32_t uid = (uint32_t)h_ul_ids[a];
          const uint16_t m = h_ul_masks[a];
          const oai_fd_ue_meta_t *um = oai_fd_ue_meta(shm, shm, uid);
          for (uint32_t sym = 0; sym < OAI_FD_SHM_SYMS_PER_SLOT; ++sym) {
            if ((m & (1U << sym)) == 0U) continue;
            oai_fd_c16_t *dst = oai_fd_ul_comb_grid(shm, shm, ul_idx, sym);
            const oai_fd_c16_t *src = oai_fd_ue_ul_grid(shm, shm, uid, ul_idx, sym);
            const uint64_t *rb_mask = um->ul_rb_mask[ul_idx][sym];
            for (uint32_t w = 0; w < OAI_FD_SHM_RB_WORDS; ++w) {
              uint64_t bits = rb_mask[w];
              while (bits) {
                uint32_t b = (uint32_t)__builtin_ctzll(bits);
                bits &= bits - 1ULL;
                uint32_t rb = (w << 6) + b;
                if (rb >= n_rb) continue;
                uint32_t k0 = rb * 12U;
                for (uint32_t j = k0; j < k0 + 12U; ++j) {
                  int32_t sr = src[j].r, si = src[j].i;
                  if ((sr | si) == 0) continue;
                  int32_t rr = (int32_t)dst[j].r + sr;
                  int32_t ri = (int32_t)dst[j].i + si;
                  dst[j].r = (rr > 32767) ? 32767 : (rr < -32768 ? -32768 : (int16_t)rr);
                  dst[j].i = (ri > 32767) ? 32767 : (ri < -32768 ? -32768 : (int16_t)ri);
                }
              }
            }
          }
        }
      } else if (num_ul > 0 && num_active_ul_rbs > 0U) {
        // TDD Reciprocity UL channel emulation + sparse-PRB combiner on dedicated CPU core:
        // 1. Reuses DL GPU-computed H_norm(u,k) from coherent unified memory within coherence window.
        // 2. Reuses UL-cached H_norm(u,k) for band-edge/unvisited PRBs within coherence window.
        // 3. On miss, evaluates exact reciprocal 12-tap TDL using O(1) phasor stepping across subcarriers!
        const uint64_t period = 1024ULL * (uint64_t)shm->slots_per_frame;
        const uint64_t dl_now = __atomic_load_n(&shm->dl_raw_abs_slot, __ATOMIC_ACQUIRE);
        uint64_t ul_abs_slot = (dl_now / period) * period + (req_slot % period);
        if (ul_abs_slot > dl_now + (period / 2ULL) && ul_abs_slot >= period) ul_abs_slot -= period;
        else if (dl_now > ul_abs_slot + (period / 2ULL)) ul_abs_slot += period;

        const uint32_t slot_lo = (uint32_t)ul_abs_slot;
        const float scs_hz = (shm->slots_per_frame == 20) ? 30000.0f : 15000.0f;
        const float sym_dur_s = 0.01f / (float)(shm->slots_per_frame * OAI_FD_SHM_SYMS_PER_SLOT);
        const float mid_time_s = (float)((ul_abs_slot % 2000000ULL) * 14ULL + 7ULL) * sym_dur_s;
        const float half_sc = 0.5f * (float)n_sc;
        const RecipTapEntry *tap_cache = __atomic_load_n(&g_tap_cache_host, __ATOMIC_ACQUIRE);
        const uint32_t done_dl_slot = __atomic_load_n(&g_tap_cache_done_slot, __ATOMIC_ACQUIRE);

        for (uint32_t rbi = 0; rbi < num_active_ul_rbs; ++rbi) {
          const uint32_t rb = (uint32_t)h_active_ul_rbs[rbi];
          const uint32_t rb_w = rb >> 6;
          const uint64_t rb_bit = 1ULL << (rb & 63U);
          const uint32_t k0 = rb * 12U;

          float acc_r[OAI_FD_SHM_SYMS_PER_SLOT][12] = {{0.0f}};
          float acc_i[OAI_FD_SHM_SYMS_PER_SLOT][12] = {{0.0f}};
          float sym_noise[OAI_FD_SHM_SYMS_PER_SLOT] = {0.0f};
          uint32_t sym_nseed[OAI_FD_SHM_SYMS_PER_SLOT] = {0U};
          uint16_t rb_sym_mask = 0U;

          for (int a = 0; a < num_ul; ++a) {
            if ((h_ul_ue_rb_union[a][rb_w] & rb_bit) == 0ULL) continue;
            const uint32_t uid = (uint32_t)h_ul_ids[a];
            const oai_fd_chan_cfg_t &cfg = h_ul_cfgs[a];
            const oai_fd_ue_meta_t *um = oai_fd_ue_meta(shm, shm, uid);
            const uint32_t model = cfg.ul_chan_model;
            const float pl_gain = (cfg.ul_pathloss_db != 0.0f) ? powf(10.0f, -0.05f * cfg.ul_pathloss_db) : 1.0f;

            float hr[12], hi[12];
            if (model >= OAI_FD_CHAN_TDL_A && model <= OAI_FD_CHAN_TDL_C) {
              const uint32_t coh = chanmod_coh_slots(cfg.doppler_hz);
              const uint32_t want_meta = (cfg.cfg_seq << 3) | (model & 7U);
              const uint32_t ridx = uid * CHANMOD_MAX_RBS + rb;
              bool hit = false;
              if (rb < CHANMOD_MAX_RBS && (k0 + 11U) < CHANMOD_MAX_SC_STRIDE) {
                const uint32_t u_slot = ul_rb_slot[ridx];
                const uint32_t dist = (slot_lo >= u_slot) ? (slot_lo - u_slot) : (u_slot - slot_lo);
                if (u_slot != 0xFFFFFFFFU && ul_rb_meta[ridx] == want_meta && dist < coh) {
                  const float2 *hp = &ul_h_cache[(size_t)uid * CHANMOD_MAX_SC_STRIDE + k0];
                  for (uint32_t j = 0; j < 12U; ++j) {
                    hr[j] = hp[j].x * pl_gain;
                    hi[j] = hp[j].y * pl_gain;
                  }
                  hit = true;
                  stat_ul_hits++;
                }
              }
              if (!hit) {
                if (!ue_taps_ready[a]) {
                  // Tap-domain TDD reciprocity: reuse DL GPU-computed 12 complex taps if within coherence window!
                  bool tap_hit = false;
                  if (tap_cache) {
                    const RecipTapEntry &te = tap_cache[uid];
                    const uint32_t t_slot = te.slot_lo;
                    const uint32_t dist = (slot_lo >= t_slot) ? (slot_lo - t_slot) : (t_slot - slot_lo);
                    if (t_slot != 0xFFFFFFFFU && t_slot <= done_dl_slot && te.meta == want_meta && dist < coh) {
                      for (int t = 0; t < CHANMOD_NUM_TAPS; ++t) {
                        ue_tap_r[a][t] = te.tap_r[t];
                        ue_tap_i[a][t] = te.tap_i[t];
                        ue_tap_tau[a][t] = te.tap_tau[t];
                        float step_ang = -6.28318530718f * scs_hz * te.tap_tau[t];
                        ue_step_c[a][t] = cosf(step_ang);
                        ue_step_s[a][t] = sinf(step_ang);
                      }
                      tap_hit = true;
                      stat_dl_hits++;
                    }
                  }
                  if (!tap_hit) {
                    stat_misses++;
                    const int prof_idx = (int)(model - OAI_FD_CHAN_TDL_A);
                    for (int t = 0; t < CHANMOD_NUM_TAPS; ++t) {
                      const float amp = g_host_tdl_profiles[prof_idx].amp[t];
                      const float tau = g_host_tdl_profiles[prof_idx].delay_norm[t] * cfg.delay_spread_ns * 1e-9f;
                      uint32_t h_phi = chanmod_hash(cfg.rng_seed ^ (uint32_t)(t * 0x27d4eb2dU + 0x165667b1U));
                      uint32_t h_psi = chanmod_hash(cfg.rng_seed ^ 0x517cc1b7U);
                      float phi0 = (h_phi >> 8) * (6.28318530718f / 16777216.0f);
                      float psi = (h_psi >> 8) * (6.28318530718f / 16777216.0f);
                      float theta = 6.28318530718f * ((float)t + 0.5f) / (float)CHANMOD_NUM_TAPS + psi;
                      float phase = phi0 + 6.28318530718f * cfg.doppler_hz * cosf(theta) * mid_time_s;
                      ue_tap_r[a][t] = amp * cosf(phase);
                      ue_tap_i[a][t] = amp * sinf(phase);
                      ue_tap_tau[a][t] = tau;
                      float step_ang = -6.28318530718f * scs_hz * tau;
                      ue_step_c[a][t] = cosf(step_ang);
                      ue_step_s[a][t] = sinf(step_ang);
                    }
                  }
                  ue_taps_ready[a] = true;
                }
                // Re-anchor phasors if non-contiguous RB or every 16 RBs (avoids float drift)
                if ((int)rb != ue_last_rb[a] + 1 || ue_step_cnt[a] >= 16U) {
                  float df0 = ((float)k0 - half_sc) * scs_hz;
                  for (int t = 0; t < CHANMOD_NUM_TAPS; ++t) {
                    float ang = -6.28318530718f * df0 * ue_tap_tau[a][t];
                    float s = sinf(ang), c = cosf(ang);
                    ue_cur_r[a][t] = ue_tap_r[a][t] * c - ue_tap_i[a][t] * s;
                    ue_cur_i[a][t] = ue_tap_r[a][t] * s + ue_tap_i[a][t] * c;
                  }
                  ue_step_cnt[a] = 0U;
                }
                float2 *ul_dst = (rb < CHANMOD_MAX_RBS && (k0 + 11U) < CHANMOD_MAX_SC_STRIDE)
                                     ? &ul_h_cache[(size_t)uid * CHANMOD_MAX_SC_STRIDE + k0]
                                     : nullptr;
                for (uint32_t j = 0; j < 12U; ++j) {
                  float sr = 0.0f, si = 0.0f;
                  for (int t = 0; t < CHANMOD_NUM_TAPS; ++t) {
                    float cr = ue_cur_r[a][t];
                    float ci = ue_cur_i[a][t];
                    sr += cr;
                    si += ci;
                    float sc_c = ue_step_c[a][t];
                    float sc_s = ue_step_s[a][t];
                    ue_cur_r[a][t] = cr * sc_c - ci * sc_s;
                    ue_cur_i[a][t] = cr * sc_s + ci * sc_c;
                  }
                  if (ul_dst) {
                    ul_dst[j].x = sr;
                    ul_dst[j].y = si;
                  }
                  hr[j] = sr * pl_gain;
                  hi[j] = si * pl_gain;
                }
                if (ul_dst) {
                  ul_rb_meta[ridx] = want_meta;
                  ul_rb_slot[ridx] = slot_lo;
                }
                ue_last_rb[a] = (int)rb;
                ue_step_cnt[a]++;
              }
            } else {
              for (uint32_t j = 0; j < 12U; ++j) {
                hr[j] = pl_gain;
                hi[j] = 0.0f;
              }
            }

            // Optional fractional UL timing offset phase ramp across subcarriers
            if (cfg.ul_timing_offset_ns != 0.0f) {
              const float ta_s = cfg.ul_timing_offset_ns * 1e-9f;
              for (uint32_t j = 0; j < 12U; ++j) {
                float df = ((float)(k0 + j) - half_sc) * scs_hz;
                float ang = -6.28318530718f * df * ta_s;
                float es = sinf(ang), ec = cosf(ang);
                float nhr = hr[j] * ec - hi[j] * es;
                float nhi = hr[j] * es + hi[j] * ec;
                hr[j] = nhr;
                hi[j] = nhi;
              }
            }

            const float nstd = (cfg.ul_snr_db > 0.0f)
                                   ? (CHANMOD_UL_REF_SIG_RMS * 0.70710678f * pl_gain * powf(10.0f, -0.05f * cfg.ul_snr_db))
                                   : 0.0f;

            for (uint32_t m = h_ul_masks[a]; m != 0U; m &= (m - 1U)) {
              const uint32_t sym = (uint32_t)__builtin_ctz(m);
              if ((um->ul_rb_mask[ul_idx][sym][rb_w] & rb_bit) == 0ULL) continue;
              rb_sym_mask |= (uint16_t)(1U << sym);
              if (nstd > sym_noise[sym]) {
                sym_noise[sym] = nstd;
                sym_nseed[sym] = cfg.rng_seed ^ 0x55AA55AAU;
              }
              const oai_fd_c16_t *src = oai_fd_ue_ul_grid(shm, shm, uid, ul_idx, sym) + k0;
              float cfo_c = 1.0f, cfo_s = 0.0f;
              const bool has_cfo = (cfg.ul_cfo_hz != 0.0f);
              if (has_cfo) {
                float time_s = (float)((ul_abs_slot % 2000000ULL) * 14ULL + sym) * sym_dur_s;
                float cang = 6.28318530718f * cfg.ul_cfo_hz * time_s;
                cfo_c = cosf(cang);
                cfo_s = sinf(cang);
              }
              for (uint32_t j = 0; j < 12U; ++j) {
                float xr = (float)src[j].r;
                float xi = (float)src[j].i;
                if (xr == 0.0f && xi == 0.0f) continue;
                float yr = hr[j] * xr - hi[j] * xi;
                float yi = hr[j] * xi + hi[j] * xr;
                if (has_cfo) {
                  float cr = yr * cfo_c - yi * cfo_s;
                  float ci = yr * cfo_s + yi * cfo_c;
                  yr = cr;
                  yi = ci;
                }
                acc_r[sym][j] += yr;
                acc_i[sym][j] += yi;
              }
            }
          }

          for (uint32_t m = rb_sym_mask; m != 0U; m &= (m - 1U)) {
            const uint32_t sym = (uint32_t)__builtin_ctz(m);
            oai_fd_c16_t *dst = oai_fd_ul_comb_grid(shm, shm, ul_idx, sym) + k0;
            const float ns = sym_noise[sym];
            const uint32_t nseed = sym_nseed[sym];
            for (uint32_t j = 0; j < 12U; ++j) {
              float yr = acc_r[sym][j];
              float yi = acc_i[sym][j];
              if (ns > 0.0f) {
                float g0, g1;
                chanmod_gauss2(nseed, slot_lo, (sym << 16) | (k0 + j), g0, g1);
                yr += ns * g0;
                yi += ns * g1;
              }
              dst[j].r = clamp_i16((int32_t)lrintf(yr));
              dst[j].i = clamp_i16((int32_t)lrintf(yi));
            }
          }
        }
      }
      auto tg1 = std::chrono::steady_clock::now();
      uint64_t dt_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(tg1 - tg0).count();
      stat_gpu_ns += dt_ns;
      stat_slots++;
      if (num_ul > 0) {
        stat_log_ns += dt_ns;
        stat_log_slots++;
        stat_log_ues += (uint64_t)num_ul;
        stat_log_rbs += (uint64_t)num_active_ul_rbs;
      }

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
      if (std::chrono::duration_cast<std::chrono::seconds>(tg1 - last_log).count() >= 10) {
        uint64_t tot_taps = stat_dl_hits + stat_misses;
        if (stat_log_slots > 0 && (tot_taps + stat_ul_hits) > 0) {
          double tap_pct = tot_taps ? (100.0 * (double)stat_dl_hits / (double)tot_taps) : 100.0;
          fprintf(stdout, "[CHANMOD_UL] %lu UL slots, avg %.1f UEs, %.1f RBs, tdd_tap_hit=%.1f%% (%lu/%lu), ul_rb_hit=%lu, avg_ul=%.1f us\n",
                  (unsigned long)stat_log_slots,
                  (double)stat_log_ues / (double)stat_log_slots,
                  (double)stat_log_rbs / (double)stat_log_slots,
                  tap_pct, (unsigned long)stat_dl_hits, (unsigned long)tot_taps,
                  (unsigned long)stat_ul_hits,
                  (double)stat_log_ns / (double)stat_log_slots / 1000.0);
          fflush(stdout);
        }
        stat_log_slots = stat_log_ns = stat_log_ues = stat_log_rbs = stat_dl_hits = stat_ul_hits = stat_misses = 0;
        last_log = tg1;
      }
    }
    if (__atomic_load_n(&g_fd_shm_host, __ATOMIC_ACQUIRE) == shm) {
      __atomic_store_n(&shm->ul_chanmod_ready, 0U, __ATOMIC_RELEASE);
    }
  }

  delete[] h_ul_ids;
  delete[] h_ul_masks;
  delete[] h_ul_cfgs;
  delete[] h_ul_ue_rb_union;
  delete[] ue_tap_r;
  delete[] ue_tap_i;
  delete[] ue_tap_tau;
  delete[] ue_step_c;
  delete[] ue_step_s;
  delete[] ue_cur_r;
  delete[] ue_cur_i;
  delete[] ul_h_cache;
  delete[] ul_rb_slot;
  delete[] ul_rb_meta;
}

void chanmod_worker_main(void)
{
  init_tdl_profiles_gpu();

  gpuStream_t stream = nullptr;
  int *h_active_ids = nullptr, *d_active_ids = nullptr;
  oai_fd_chan_cfg_t *h_cfgs = nullptr, *d_cfgs = nullptr;
  uint16_t *h_active_rbs = nullptr, *d_active_rbs = nullptr;

  int low_prio = 0, high_prio = 0;
  cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio);
  gpuError_t err = cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, high_prio);
  if (err == gpuSuccess) err = gpuHostAlloc((void **)&h_active_ids, OAI_FD_SHM_MAX_UES * sizeof(int), gpuHostAllocMapped);
  if (err == gpuSuccess) err = gpuHostGetDevicePointer((void **)&d_active_ids, h_active_ids, 0);
  if (err == gpuSuccess) err = gpuHostAlloc((void **)&h_cfgs, OAI_FD_SHM_MAX_UES * sizeof(oai_fd_chan_cfg_t), gpuHostAllocMapped);
  if (err == gpuSuccess) err = gpuHostGetDevicePointer((void **)&d_cfgs, h_cfgs, 0);
  if (err == gpuSuccess) err = gpuHostAlloc((void **)&h_active_rbs, 320 * sizeof(uint16_t), gpuHostAllocMapped);
  if (err == gpuSuccess) err = gpuHostGetDevicePointer((void **)&d_active_rbs, h_active_rbs, 0);
  // Allocate compact ~100 KiB coherent unified-memory tap-domain TDD reciprocity cache (100% L2-resident!)
  if (err == gpuSuccess) err = gpuHostAlloc((void **)&g_tap_cache_host, OAI_FD_SHM_MAX_UES * sizeof(RecipTapEntry), gpuHostAllocMapped);
  if (err == gpuSuccess) err = gpuHostGetDevicePointer((void **)&g_tap_cache_dev, g_tap_cache_host, 0);
  if (err != gpuSuccess) {
    fprintf(stderr, "[CHANMOD] GPU alloc failed: %s\n", gpuGetErrorString(err));
    return;
  }
  for (uint32_t i = 0; i < OAI_FD_SHM_MAX_UES; ++i) {
    g_tap_cache_host[i].slot_lo = 0xFFFFFFFFU;
    g_tap_cache_host[i].meta = 0U;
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

    for (uint32_t i = 0; i < OAI_FD_SHM_MAX_UES; ++i) {
      g_tap_cache_host[i].slot_lo = 0xFFFFFFFFU;
      g_tap_cache_host[i].meta = 0U;
    }
    __atomic_store_n(&g_tap_cache_done_slot, 0U, __ATOMIC_RELEASE);
    __atomic_store_n(&g_fd_shm_host, shm, __ATOMIC_RELEASE);
    __atomic_store_n(&g_fd_shm_dev, shm_dev, __ATOMIC_RELEASE);
    __atomic_store_n(&shm->chanmod_daemon_ready, 1U, __ATOMIC_RELEASE);
    fprintf(stdout, "[CHANMOD] Attached zero-copy to %s (n_sc=%u, chanmod_enabled=%u)\n",
            OAI_FD_SHM_NAME, shm->n_sc_dl, shm->chanmod_enabled);
    fflush(stdout);

    uint64_t last_slot = __atomic_load_n(&shm->dl_raw_abs_slot, __ATOMIC_ACQUIRE);
    uint64_t stat_slots = 0, stat_empty_slots = 0, stat_active_syms = 0, stat_active_rbs = 0, stat_ues_sum = 0, stat_gpu_ns = 0, stat_tot_ns = 0;
    auto last_stat = std::chrono::steady_clock::now();

    while (!g_stop && __atomic_load_n(&shm->running, __ATOMIC_ACQUIRE) == 1U) {
      if (__atomic_load_n(&shm->chanmod_enabled, __ATOMIC_ACQUIRE) == 0U) {
        usleep(50000);
        continue;
      }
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
      uint32_t num_active_rbs = 0;
      if (sym_mask != 0U) {
        uint64_t union_rb[OAI_FD_SHM_RB_WORDS] = {0};
        for (uint32_t m = sym_mask; m != 0U; m &= (m - 1U)) {
          const uint32_t sym = (uint32_t)__builtin_ctz(m);
          const uint64_t *rm = oai_fd_dl_rb_mask(shm, shm, r_idx, sym);
          for (uint32_t w = 0; w < OAI_FD_SHM_RB_WORDS; ++w) union_rb[w] |= rm[w];
        }
        for (uint32_t w = 0; w < OAI_FD_SHM_RB_WORDS; ++w) {
          uint64_t bits = union_rb[w];
          while (bits) {
            uint32_t b = (uint32_t)__builtin_ctzll(bits);
            bits &= bits - 1ULL;
            uint32_t rb = (w << 6) + b;
            if (rb < shm->n_rb_dl) h_active_rbs[num_active_rbs++] = (uint16_t)rb;
          }
        }
        if (num_active_rbs > 0U) {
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
      }

      if (num_active > 0) {
        auto tg0 = std::chrono::steady_clock::now();
        const uint32_t n_sc = shm->n_sc_dl;
        const float scs_hz = (shm->slots_per_frame == 20) ? 30000.0f : 15000.0f;
        const float sym_dur_s = 0.01f / (float)(shm->slots_per_frame * OAI_FD_SHM_SYMS_PER_SLOT);
        const uint32_t total_active_sc = num_active_rbs * 12U;
        const uint32_t n_chunks = (total_active_sc + 255U) / 256U;
        dim3 grid((uint32_t)num_active, n_chunks > 0U ? n_chunks : 1U);
        fd_chanmod_dl_kernel<<<grid, 256, 0, stream>>>(
            oai_fd_dl_grid(shm_dev, shm, r_idx, 0),
            oai_fd_dl_rb_mask(shm_dev, shm, r_idx, 0),
            shm_dev, d_active_ids, d_cfgs, d_active_rbs,
            g_tap_cache_dev,
            raw_slot, u_idx, sym_mask, num_active_rbs, n_sc, scs_hz, sym_dur_s);
        gpuStreamSynchronize(stream);
        __atomic_store_n(&g_tap_cache_done_slot, (uint32_t)raw_slot, __ATOMIC_RELEASE);
        auto tg1 = std::chrono::steady_clock::now();
        stat_gpu_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(tg1 - tg0).count();

        for (int a = 0; a < num_active; ++a) {
          oai_fd_ue_meta_t *us = oai_fd_ue_meta(shm, shm, (uint32_t)h_active_ids[a]);
          us->dl_abs_slot[u_idx] = raw_slot;
          __atomic_store_n(&us->dl_sym_mask[u_idx], sym_mask, __ATOMIC_RELEASE);
        }
        stat_slots++;
        stat_active_syms += (uint64_t)__builtin_popcount((unsigned int)sym_mask);
        stat_active_rbs += (uint64_t)num_active_rbs;
        stat_ues_sum += (uint64_t)num_active;
      } else if (sym_mask == 0U) {
        stat_empty_slots++;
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
          fprintf(stdout, "[CHANMOD] %lu active + %lu empty DL slots (avg %.1f/14 syms, %.1f/%u RBs), avg %.1f active UEs, avg_gpu=%.1f us, avg_total=%.1f us\n",
                  (unsigned long)stat_slots, (unsigned long)stat_empty_slots,
                  (double)stat_active_syms / (double)stat_slots,
                  (double)stat_active_rbs / (double)stat_slots, shm->n_rb_dl,
                  (double)stat_ues_sum / (double)stat_slots,
                  (double)avg_gpu, (double)avg_tot);
          fflush(stdout);
        }
        stat_slots = stat_empty_slots = stat_active_syms = stat_active_rbs = stat_ues_sum = stat_gpu_ns = stat_tot_ns = 0;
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
  gpuFreeHost(h_active_rbs);
  gpuFreeHost(g_tap_cache_host);
}

