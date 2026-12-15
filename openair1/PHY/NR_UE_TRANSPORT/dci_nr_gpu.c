/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 *
 * GPU-offloaded PDCCH DMRS channel estimation, LLR demapping, and Polar blind decoding
 * (with 2-phase multi-UE pipelined batching). Kept separate from dci_nr.c for clean rebasing.
 */
#include <pthread.h>
#include <stdint.h>
#include <string.h>

#include "PHY/defs_nr_UE.h"
#include "PHY/NR_UE_TRANSPORT/nr_transport_proto_ue.h"
#include "PHY/CODING/nrPolar_tools/nr_polar_dci_defs.h"
#include "PHY/CODING/nrPolar_tools/nrPolar_coding_interface.h"
#include "PHY/nr_phy_common/inc/nr_phy_common.h"
#include "executables/nr-ue-fd.h"
#include "common/utils/LOG/log.h"
#include "common/utils/assertions.h"

#define RE_PER_RB_OUT_DMRS 9

static bool is_start_symbol_in_ss(const fapi_nr_dl_config_dci_dl_pdu_rel15_t *ss, const int symbol, const int nb_symb_slot)
{
  return ((ss->coreset.StartSymbolBitmap >> (nb_symb_slot - 1 - symbol)) & 1);
}

static int get_pdcch_mon_occasions_slot(const fapi_nr_dl_config_dci_dl_pdu_rel15_t *ss,
                                        int nb_symb_slot,
                                        uint8_t *start_symb)
{
  int sum = 0;
  for (int s = 0; s < nb_symb_slot; s++) {
    if (is_start_symbol_in_ss(ss, s, nb_symb_slot)) {
      if (start_symb != NULL)
        start_symb[sum] = (uint8_t)s;
      sum++;
    }
  }
  return sum;
}

static nrPolar_coding_interface_t g_polar_gpu_itf = {0};
static bool g_polar_gpu_loaded = false;
static pthread_once_t g_polar_gpu_once = PTHREAD_ONCE_INIT;

static void init_polar_gpu_once(void)
{
  if (load_nrPolar_coding_interface(NULL, &g_polar_gpu_itf) == 0) {
    g_polar_gpu_loaded = true;
  }
}

static void record_decoded_dci(const fapi_nr_dl_config_dci_dl_pdu_rel15_t *rel15,
                               int CCEind,
                               int L,
                               int k,
                               int dci_length,
                               uint64_t payload,
                               fapi_nr_dci_indication_t *dci_ind)
{
  AssertFatal(dci_ind->number_of_dcis < sizeofArray(dci_ind->dci_list), "Fix allocation\n");
  fapi_nr_dci_indication_t *ind_ptr = dci_ind;
  fapi_nr_dci_indication_pdu_t *dci = ind_ptr->dci_list + ind_ptr->number_of_dcis;
  *dci = (fapi_nr_dci_indication_pdu_t){
      .rnti = rel15->rnti,
      .n_CCE = CCEind,
      .N_CCE = L,
      .dci_format = rel15->dci_format_options[k],
      .ss_type = rel15->ss_type_options[k],
      .coreset_type = rel15->coreset.CoreSetType,
  };
  int n_rb, cset_start;
  get_coreset_rballoc(rel15->coreset.frequency_domain_resource, &n_rb, &cset_start);
  dci->cset_start = rel15->BWPStart + cset_start + rel15->coreset.rb_offset;
  dci->payloadSize = dci_length;
  uint64_t dci_estimation[2] = {payload, 0};
  memcpy(dci->payloadBits, dci_estimation, (dci_length + 7) / 8);
  ind_ptr->number_of_dcis++;
}

#define PDCCH_ASYNC_MAX_UES 32

typedef struct {
  fapi_nr_dl_config_dci_dl_pdu_rel15_t *rel15;
  int ss_idx;
  int m;
  int j;
  int k;
  int cce;
  int L;
  int dci_length;
} pdcch_async_meta_t;

typedef struct {
  polar_fused_pdcch_req_t *req;
  int num_batch;
  pdcch_async_meta_t meta[POLAR_GPU_MAX_CANDIDATES];
} pdcch_async_ctx_t;

static __thread pdcch_async_ctx_t g_pdcch_async[PDCCH_ASYNC_MAX_UES];

bool nr_ue_pdcch_gpu_submit_async(int ue_idx, PHY_VARS_NR_UE *ue, const UE_nr_rxtx_proc_t *proc, nr_phy_data_t *phy_data)
{
  if (ue_idx < 0 || ue_idx >= PDCCH_ASYNC_MAX_UES)
    return false;
  pthread_once(&g_polar_gpu_once, init_polar_gpu_once);
  if (!g_polar_gpu_loaded || !g_polar_gpu_itf.nrPolar_coding_submit_pdcch_fused_async ||
      !g_polar_gpu_itf.nrPolar_coding_get_fused_buffer_for_ue || !g_polar_gpu_itf.nrPolar_coding_register_fep) {
    return false;
  }

  NR_DL_FRAME_PARMS *fp = &ue->frame_parms;
  if (fp->nb_antennas_rx != 1 || ue->cont_fo_comp || ue->phy_sim_rxdataF) {
    return false;
  }

  NR_UE_PDCCH_CONFIG *phy_pdcch_config = &phy_data->phy_pdcch_config;
  if (phy_pdcch_config->nb_search_space <= 0 || phy_pdcch_config->nb_search_space > POLAR_GPU_MAX_SS) {
    return false;
  }

  int start_symb_pdcch, last_symb_pdcch;
  set_first_last_pdcch_symb(phy_pdcch_config, fp->symbols_per_slot, &start_symb_pdcch, &last_symb_pdcch);
  int num_symbs = last_symb_pdcch - start_symb_pdcch + 1;
  if (num_symbs <= 0 || num_symbs > POLAR_GPU_MAX_PDCCH_SYMBS) {
    return false;
  }

  // Zero-syscall fast path: if none of the UE's PDCCH symbols have TX energy in /oai_oru_fd,
  // skip descriptor building, SHM submission, and GPU daemon futex round-trip completely!
  if (ue->fd_ifdevice && ue->fd_ifdevice->get_fd_shm_dl_sym_mask) {
    uint16_t dl_mask = ue->fd_ifdevice->get_fd_shm_dl_sym_mask(ue->fd_ifdevice);
    uint16_t need_mask = (uint16_t)(((1U << num_symbs) - 1U) << start_symb_pdcch);
    if ((dl_mask & need_mask) == 0U) {
      fapi_nr_dci_indication_t dci_ind = {.SFN = proc->frame_rx, .slot = proc->nr_slot_rx, .number_of_dcis = 0};
      nr_downlink_indication_t dl_indication = (nr_downlink_indication_t){.gNB_index = proc->gNB_id,
                                                                          .module_id = ue->Mod_id,
                                                                          .cc_id = ue->CC_id,
                                                                          .hfn = proc->hfn_rx,
                                                                          .frame = proc->frame_rx,
                                                                          .slot = proc->nr_slot_rx,
                                                                          .phy_data = phy_data,
                                                                          .dci_ind = &dci_ind};
      ue->if_inst->dl_indication(&dl_indication);
      phy_pdcch_config->nb_search_space = 0;
      return false;
    }
  }

  static int fep_reg_state = 0;
  if (fep_reg_state == 0) {
    int rc = g_polar_gpu_itf.nrPolar_coding_register_fep(fp->ofdm_symbol_size,
                                                         fp->N_RB_DL,
                                                         fp->symbols_per_slot,
                                                         fp->slots_per_subframe,
                                                         (const int16_t *)fp->symbol_rotation[link_type_dl],
                                                         (const int16_t *)fp->timeshift_symbol_rotation);
    fep_reg_state = (rc == 0) ? 1 : -1;
  }
  if (fep_reg_state != 1) {
    return false;
  }

  polar_fused_pdcch_req_t *req = g_polar_gpu_itf.nrPolar_coding_get_fused_buffer_for_ue(ue_idx);
  if (!req) {
    return false;
  }

  pdcch_async_ctx_t *ctx = &g_pdcch_async[ue_idx];
  ctx->req = req;
  pdcch_async_meta_t *meta = ctx->meta;
  int num_batch = 0;

  req->slot_rx = (uint16_t)proc->nr_slot_rx;
  req->start_symb = (uint8_t)start_symb_pdcch;
  req->num_symbs = (uint8_t)num_symbs;
  req->num_ss = (uint8_t)phy_pdcch_config->nb_search_space;

  int max_rbs = 0;
  for (int s = 0; s < phy_pdcch_config->nb_search_space; s++) {
    int tmp_nrb = 0, tmp_start = 0;
    get_coreset_rballoc(phy_pdcch_config->pdcch_config[s].coreset.frequency_domain_resource, &tmp_nrb, &tmp_start);
    if (tmp_nrb > max_rbs) max_rbs = tmp_nrb;
  }
  const int llr_size_symbol = max_rbs * RE_PER_RB_OUT_DMRS;

  for (int ss_idx = 0; ss_idx < phy_pdcch_config->nb_search_space; ss_idx++) {
    fapi_nr_dl_config_dci_dl_pdu_rel15_t *rel15 = &phy_pdcch_config->pdcch_config[ss_idx];
    fapi_nr_coreset_t *coreset = &rel15->coreset;
    uint8_t start_symbs[NR_SYMBOLS_PER_SLOT] = {0};
    int num_mon_occ = get_pdcch_mon_occasions_slot(rel15, fp->symbols_per_slot, start_symbs);
    if (num_mon_occ <= 0 || num_mon_occ > 4) return false;

    int n_rb, cset_start;
    get_coreset_rballoc(coreset->frequency_domain_resource, &n_rb, &cset_start);
    int rb_offset = cset_start + coreset->rb_offset;
    int dmrs_ref = (coreset->CoreSetType == NFAPI_NR_CSET_CONFIG_PDCCH_CONFIG) ? rel15->BWPStart : 0;

    polar_fused_ss_desc_t *sd = &req->ss[ss_idx];
    sd->n_rb = (uint16_t)n_rb;
    sd->rb_offset = (uint16_t)rb_offset;
    sd->dmrs_ref = (uint16_t)dmrs_ref;
    sd->bwp_start = (uint16_t)rel15->BWPStart;
    sd->scrambling_id = (uint16_t)coreset->pdcch_dmrs_scrambling_id;
    sd->llr_size_symbol = (uint16_t)llr_size_symbol;
    sd->duration = (uint8_t)coreset->duration;
    sd->num_mon_occ = (uint8_t)num_mon_occ;
    for (int o = 0; o < num_mon_occ; ++o) sd->start_symbs[o] = start_symbs[o];
    memcpy(sd->freq_dom, coreset->frequency_domain_resource, 6);

    // Precompute bundle interleaving lazily only on cache miss (matches nr_pdcch_demapping_deinterleaving)
    const int dur = coreset->duration;
    const int N_regs = n_rb * dur;
    const int reg_bundle_L_in = coreset->RegBundleSize;
    const int coreset_interleaved = (reg_bundle_L_in != 0) ? 1 : 0;
    const int reg_bundle_L = (reg_bundle_L_in != 0) ? reg_bundle_L_in : 6;
    const int coreset_C = coreset_interleaved ? (N_regs / (coreset->InterleaverSize * reg_bundle_L)) : 0;
    const int B_rb = reg_bundle_L / dur;
    const int num_bundles_per_cce = 6 / reg_bundle_L;
    const int n_cce = N_regs / 6;
    const int max_bundles = n_cce * num_bundles_per_cce;
    int f_bundle_j_list[max_bundles > 0 ? max_bundles : 1];
    bool f_bundle_built = false;

    // Small direct-mapped cache for static CORESET (CCE, L) -> reg_offs[] and absolute PRB bitmask
    enum { REG_CACHE_SIZE = 128 };
    typedef struct {
      uint64_t key;
      uint64_t fd_key;
      uint16_t reg_offs[POLAR_GPU_MAX_REGS_PER_CAND];
      uint64_t abs_rb_mask[5];
    } reg_cache_entry_t;
    static __thread reg_cache_entry_t reg_cache[REG_CACHE_SIZE];

    const uint64_t ss_key_base = ((uint64_t)(n_rb & 0x1ff))
                                 | ((uint64_t)(dur & 0x7) << 9)
                                 | ((uint64_t)(reg_bundle_L_in & 0xf) << 12)
                                 | ((uint64_t)(coreset->InterleaverSize & 0xf) << 16)
                                 | ((uint64_t)(coreset->ShiftIndex & 0x3ff) << 20)
                                 | ((uint64_t)(llr_size_symbol & 0x3fff) << 30);
    uint64_t fd_key = 0ULL;
    memcpy(&fd_key, coreset->frequency_domain_resource, 6);
    fd_key ^= ((uint64_t)rel15->BWPStart << 48) ^ ((uint64_t)rb_offset << 56);

    const uint32_t pdcch_c_init =
        (((uint32_t)coreset->scrambling_rnti << 16) + coreset->pdcch_dmrs_scrambling_id) % (1U << 31);

    const bool use_rb_filter = (ue->fd_ifdevice && ue->fd_ifdevice->get_fd_shm_dl_rb_mask && dur <= POLAR_GPU_MAX_PDCCH_SYMBS);
    uint16_t active_rbs[276];
    int num_active_rbs = 0;
    bool active_rbs_built = false;

    for (int m = 0; m < num_mon_occ; m++) {
      uint64_t occ_rbm_buf[5];
      const uint64_t *occ_rbm = NULL;
      if (use_rb_filter) {
        const uint64_t *m0 = ue->fd_ifdevice->get_fd_shm_dl_rb_mask(ue->fd_ifdevice, (int)start_symbs[m]);
        if (m0) {
          if (dur == 1) {
            occ_rbm = m0;
          } else {
            memcpy(occ_rbm_buf, m0, sizeof(occ_rbm_buf));
            bool ok = true;
            for (int rel = 1; rel < dur; rel++) {
              const uint64_t *mr = ue->fd_ifdevice->get_fd_shm_dl_rb_mask(ue->fd_ifdevice, (int)start_symbs[m] + rel);
              if (!mr) { ok = false; break; }
              for (int w = 0; w < 5; w++) occ_rbm_buf[w] &= mr[w];
            }
            if (ok) occ_rbm = occ_rbm_buf;
          }
          if (occ_rbm && (occ_rbm[0] | occ_rbm[1] | occ_rbm[2] | occ_rbm[3] | occ_rbm[4]) == 0ULL) {
            continue;
          }
        }
      }
      for (int j = 0; j < rel15->number_of_candidates; j++) {
        int CCEind = rel15->CCE[j];
        int L = rel15->L[j];
        int num_regs_cand = L * 6;
        if (num_regs_cand > POLAR_GPU_MAX_REGS_PER_CAND) return false;

        const uint64_t ckey = ss_key_base | ((uint64_t)(CCEind & 0xff) << 44) | ((uint64_t)(L & 0x1f) << 52) | (1ULL << 63);
        const uint32_t slot_hash = (uint32_t)((ckey ^ (ckey >> 17) ^ (ckey >> 37) ^ (ckey >> 49)) & (REG_CACHE_SIZE - 1));
        reg_cache_entry_t *ce = &reg_cache[slot_hash];
        if (ce->key != ckey || ce->fd_key != fd_key) {
          if (!f_bundle_built) {
            int c_it = 0, r_it = 0;
            for (int nb = 0; nb < max_bundles; nb++) {
              if (!coreset_interleaved) {
                f_bundle_j_list[nb] = nb;
              } else {
                if (r_it == coreset->InterleaverSize) {
                  r_it = 0;
                  c_it++;
                }
                f_bundle_j_list[nb] = ((r_it * coreset_C) + c_it + coreset->ShiftIndex) % (N_regs / reg_bundle_L);
                r_it++;
              }
            }
            f_bundle_built = true;
          }
          if (!active_rbs_built) {
            const int rbg_start = rb_offset / 6;
            const int rbg_size = n_rb / 6;
            num_active_rbs = 0;
            for (int rbg = rbg_start; rbg < rbg_start + rbg_size && num_active_rbs + 6 <= 276; rbg++) {
              if ((coreset->frequency_domain_resource[rbg >> 3] & (1 << (7 - (rbg & 7)))) == 0) continue;
              for (int r = 0; r < 6; r++) active_rbs[num_active_rbs++] = (uint16_t)(rbg * 6 + r);
            }
            active_rbs_built = true;
          }

          int start_bund_cand = CCEind * num_bundles_per_cce;
          int max_bund_per_cand = L * num_bundles_per_cce;
          int f_ord[POLAR_GPU_MAX_REGS_PER_CAND];
          int f_ord_cnt = 0;
          for (int nb = 0; nb < max_bundles; nb++) {
            for (int bc = start_bund_cand; bc < start_bund_cand + max_bund_per_cand; bc++) {
              if (f_bundle_j_list[bc] == nb) {
                f_ord[f_ord_cnt++] = nb;
              }
            }
          }

          memset(ce->abs_rb_mask, 0, sizeof(ce->abs_rb_mask));
          int reg_idx = 0;
          for (int symbol_idx = 0; symbol_idx < dur; symbol_idx++) {
            for (int cce_cnt = 0; cce_cnt < L; cce_cnt++) {
              for (int kb = 0; kb < num_bundles_per_cce; kb++) {
                int f = f_ord[kb + cce_cnt * num_bundles_per_cce];
                for (int rb_i = 0; rb_i < B_rb; rb_i++) {
                  int act_idx = f * B_rb + rb_i;
                  ce->reg_offs[reg_idx++] = (uint16_t)(symbol_idx * llr_size_symbol + act_idx * RE_PER_RB_OUT_DMRS);
                  if (symbol_idx == 0 && act_idx < num_active_rbs) {
                    uint32_t abs_rb = (uint32_t)active_rbs[act_idx] + (uint32_t)rel15->BWPStart;
                    if (abs_rb < 320U) ce->abs_rb_mask[abs_rb >> 6] |= (1ULL << (abs_rb & 63U));
                  }
                }
              }
            }
          }
          ce->key = ckey;
          ce->fd_key = fd_key;
        }
        const uint16_t *reg_offs = ce->reg_offs;

        if (occ_rbm &&
            (((ce->abs_rb_mask[0] & occ_rbm[0]) != ce->abs_rb_mask[0]) ||
             ((ce->abs_rb_mask[1] & occ_rbm[1]) != ce->abs_rb_mask[1]) ||
             ((ce->abs_rb_mask[2] & occ_rbm[2]) != ce->abs_rb_mask[2]) ||
             ((ce->abs_rb_mask[3] & occ_rbm[3]) != ce->abs_rb_mask[3]) ||
             ((ce->abs_rb_mask[4] & occ_rbm[4]) != ce->abs_rb_mask[4]))) {
          continue;
        }

        for (int k = 0; k < rel15->num_dci_options; k++) {
          int dci_length = rel15->dci_length_options[k];
          int pidx = g_polar_gpu_itf.nrPolar_coding_get_param_idx(dci_length, L);
          if (pidx < 0 || num_batch >= POLAR_GPU_MAX_CANDIDATES) return false;
          polar_fused_cand_desc_t *fc = &req->cands[num_batch];
          fc->ss_idx = (uint8_t)ss_idx;
          fc->occ = (uint8_t)m;
          fc->agg_level = (uint8_t)L;
          fc->num_regs = (uint8_t)num_regs_cand;
          fc->param_idx = (uint16_t)pidx;
          fc->dci_length = (uint16_t)dci_length;
          fc->c_init = pdcch_c_init;
          memcpy(fc->reg_llr_offset, reg_offs, (size_t)num_regs_cand * sizeof(uint16_t));

          meta[num_batch].rel15 = rel15;
          meta[num_batch].ss_idx = ss_idx;
          meta[num_batch].m = m;
          meta[num_batch].j = j;
          meta[num_batch].k = k;
          meta[num_batch].cce = CCEind;
          meta[num_batch].L = L;
          meta[num_batch].dci_length = dci_length;
          num_batch++;
        }
      }
    }
  }

  req->num_candidates = (uint16_t)num_batch;
  ctx->num_batch = num_batch;
  if (num_batch == 0) {
    fapi_nr_dci_indication_t dci_ind = {.SFN = proc->frame_rx, .slot = proc->nr_slot_rx, .number_of_dcis = 0};
    nr_downlink_indication_t dl_indication = (nr_downlink_indication_t){.gNB_index = proc->gNB_id,
                                                                        .module_id = ue->Mod_id,
                                                                        .cc_id = ue->CC_id,
                                                                        .hfn = proc->hfn_rx,
                                                                        .frame = proc->frame_rx,
                                                                        .slot = proc->nr_slot_rx,
                                                                        .phy_data = phy_data,
                                                                        .dci_ind = &dci_ind};
    ue->if_inst->dl_indication(&dl_indication);
    phy_pdcch_config->nb_search_space = 0;
    return false;
  }

  if (ue->fd_ifdevice && ue->fd_ifdevice->get_fd_shm_slot
      && ue->fd_ifdevice->get_fd_shm_slot(ue->fd_ifdevice, &req->fd_ue_slot, &req->fd_abs_slot)) {
    // Zero-copy: GPU daemon reads PRB-contiguous FD symbols directly from /oai_oru_fd
    req->is_freq_domain = 2;
  } else if (ue->fd_ifdevice) {
    req->is_freq_domain = 1;
    const uint32_t n_sc = (uint32_t)fp->N_RB_DL * 12U;
    c16_t sym_buf[POLAR_GPU_MAX_FFT];
    for (int s = 0; s < num_symbs; s++) {
      c16_t *dst[1] = {sym_buf};
      if (!ue->fd_ifdevice->read_symbol(ue->fd_ifdevice, proc->frame_rx, proc->nr_slot_rx, start_symb_pdcch + s, dst)) {
        memset(req->rx_time[s], 0, n_sc * sizeof(c16_t));
      } else {
        memcpy(req->rx_time[s], sym_buf, n_sc * sizeof(c16_t));
      }
    }
  } else {
    req->is_freq_domain = 0;
    // Copy only the 1..3 time-domain PDCCH OFDM symbols (matches nr_slot_fep rx_offset)
    const unsigned int nb_prefix_samples = fp->nb_prefix_samples;
    const unsigned int nb_prefix_samples0 = ue->is_synchronized ? fp->nb_prefix_samples0 : nb_prefix_samples;
    const unsigned int total_samples = 2 * fp->samples_per_frame;
    const unsigned int slot_ts = get_samples_slot_timestamp(fp, proc->nr_slot_rx);
    const c16_t *rx0 = ue->common_vars.rxdata[0];

    for (int s = 0; s < num_symbs; s++) {
      unsigned int symbol = (unsigned int)(start_symb_pdcch + s);
      unsigned int rx_offset = slot_ts;
      const unsigned int abs_symbol = proc->nr_slot_rx * fp->symbols_per_slot + symbol;
      for (unsigned int idx_symb = proc->nr_slot_rx * fp->symbols_per_slot; idx_symb <= abs_symbol; idx_symb++) {
        rx_offset += (idx_symb % (0x7U << fp->numerology_index)) ? nb_prefix_samples : nb_prefix_samples0;
      }
      rx_offset += fp->ofdm_symbol_size * symbol;
      rx_offset -= (nb_prefix_samples / fp->ofdm_offset_divisor);

      if (rx_offset + fp->ofdm_symbol_size > total_samples) {
        unsigned int first = total_samples - rx_offset;
        memcpy(req->rx_time[s], &rx0[rx_offset], first * sizeof(c16_t));
        memcpy(req->rx_time[s] + first * 2U, &rx0[0], (fp->ofdm_symbol_size - first) * sizeof(c16_t));
      } else {
        memcpy(req->rx_time[s], &rx0[rx_offset], fp->ofdm_symbol_size * sizeof(c16_t));
      }
    }
  }

  return g_polar_gpu_itf.nrPolar_coding_submit_pdcch_fused_async(ue_idx) == 0;
}

int nr_ue_pdcch_gpu_kick_and_wait(const int *ue_idxs, int count)
{
  if (!g_polar_gpu_loaded || !g_polar_gpu_itf.nrPolar_coding_kick_and_wait_pdcch_group)
    return -1;
  return g_polar_gpu_itf.nrPolar_coding_kick_and_wait_pdcch_group(ue_idxs, count);
}

void nr_ue_pdcch_gpu_complete(int ue_idx, PHY_VARS_NR_UE *ue, const UE_nr_rxtx_proc_t *proc, nr_phy_data_t *phy_data)
{
  pdcch_async_ctx_t *ctx = &g_pdcch_async[ue_idx];
  const polar_fused_pdcch_req_t *req = ctx->req;
  const int num_batch = ctx->num_batch;
  fapi_nr_dci_indication_t dci_ind = {.SFN = proc->frame_rx, .slot = proc->nr_slot_rx, .number_of_dcis = 0};
  int last_matched_ss = -1, last_matched_m = -1, last_matched_j = -1;
  for (int b = 0; b < num_batch; b++) {
    const fapi_nr_dl_config_dci_dl_pdu_rel15_t *rel15 = ctx->meta[b].rel15;
    if (ctx->meta[b].ss_idx == last_matched_ss && ctx->meta[b].m == last_matched_m && ctx->meta[b].j == last_matched_j) {
      continue;
    }
    bool is_SI = rel15->rnti == SI_RNTI;
    bool already_found = false;
    for (int ind = 0; ind < dci_ind.number_of_dcis; ind++) {
      if (!is_SI && rel15->rnti == dci_ind.dci_list[ind].rnti && ctx->meta[b].dci_length == dci_ind.dci_list[ind].payloadSize) {
        already_found = true;
        break;
      }
    }
    if (already_found) continue;

    if (req->out_crc_xor[b] == rel15->rnti) {
      record_decoded_dci(rel15, ctx->meta[b].cce, ctx->meta[b].L, ctx->meta[b].k, ctx->meta[b].dci_length, req->out_payload[b], &dci_ind);
      last_matched_ss = ctx->meta[b].ss_idx;
      last_matched_m = ctx->meta[b].m;
      last_matched_j = ctx->meta[b].j;
    }
  }

  nr_downlink_indication_t dl_indication = (nr_downlink_indication_t){.gNB_index = proc->gNB_id,
                                                                      .module_id = ue->Mod_id,
                                                                      .cc_id = ue->CC_id,
                                                                      .hfn = proc->hfn_rx,
                                                                      .frame = proc->frame_rx,
                                                                      .slot = proc->nr_slot_rx,
                                                                      .phy_data = phy_data,
                                                                      .dci_ind = &dci_ind};
  ue->if_inst->dl_indication(&dl_indication);
  phy_data->phy_pdcch_config.nb_search_space = 0;
}

bool nr_ue_pdcch_procedures_gpu(PHY_VARS_NR_UE *ue, const UE_nr_rxtx_proc_t *proc, nr_phy_data_t *phy_data)
{
  if (!nr_ue_pdcch_gpu_submit_async(0, ue, proc, phy_data)) {
    return (phy_data->phy_pdcch_config.nb_search_space == 0);
  }
  int u0 = 0;
  if (nr_ue_pdcch_gpu_kick_and_wait(&u0, 1) != 0) {
    return false;
  }
  nr_ue_pdcch_gpu_complete(0, ue, proc, phy_data);
  return true;
}
