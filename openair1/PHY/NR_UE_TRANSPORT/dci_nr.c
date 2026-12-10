/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*!
 * \brief Implements PDCCH physical channel TX/RX procedures (36.211) and DCI encoding/decoding (36.212/36.213). Current LTE
 * compliance V8.6 2009-03.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>


#include "executables/softmodem-common.h"
#include "nr_transport_proto_ue.h"
#include "PHY/CODING/nrPolar_tools/nr_polar_dci_defs.h"
#include "executables/nr-ue-fd.h"
#include "PHY/CODING/nrPolar_tools/nrPolar_coding_interface.h"
#include <pthread.h>
#include "PHY/phy_extern.h"
#include "PHY/CODING/coding_extern.h"
#include "PHY/nr_phy_common/inc/nr_phy_common.h"
#include "PHY/NR_REFSIG/nr_refsig.h"
#include "PHY/sse_intrin.h"
#include "common/utils/nr/nr_common.h"
#include <openair1/PHY/TOOLS/phy_scope_interface.h>
#include "PHY/NR_UE_ESTIMATION/nr_estimation.h"

#include "assertions.h"
#include "T.h"

// #define NR_PDCCH_DCI_DEBUG // activates NR_PDCCH_DCI_DEBUG logs
#ifdef NR_PDCCH_DCI_DEBUG
#define LOG_DDD(a, ...) printf("<-NR_PDCCH_DCI_DEBUG (%s)-> " a, __func__, ##__VA_ARGS__ )
#define LOG_DSYMB(b)                                                               \
  LOG_DDD("RB[c_rb %d] \t RE[re %d] => rxF_ext[%d]=(%d,%d)\t rxF[%d]=(%d,%d)\n" b, \
          c_rb,                                                                    \
          i,                                                                       \
          j,                                                                       \
          rxF_ext[j].r,                                                            \
          rxF_ext[j].i,                                                            \
          i,                                                                       \
          rxF[i].r,                                                                \
          rxF[i].i)
#else
#define LOG_DDD(a...)
#define LOG_DSYMB(a...)
#endif

#define NR_NBR_CORESET_ACT_BWP 3 // The number of CoreSets per BWP is limited to 3 (including initial CORESET: ControlResourceId 0)

#define RE_PER_RB 12
// after removing the 3 DMRS RE, the RB contains 9 RE with PDCCH
#define RE_PER_RB_OUT_DMRS 9

static void nr_pdcch_demapping_deinterleaving(uint32_t coreset_nbr_rb,
                                              c16_t *llr,
                                              c16_t *e_rx,
                                              uint8_t coreset_time_dur,
                                              uint8_t reg_bundle_size_L_in,
                                              uint8_t coreset_interleaver_size_R,
                                              uint16_t n_shift,
                                              uint8_t number_of_candidates,
                                              uint16_t *CCE,
                                              uint8_t *L,
                                              int llr_stride_per_symbol,
					      int pscch_processing)
{
  /*
   * This function will do demapping and deinterleaving from llr containing demodulated symbols
   * Demapping will regroup in REG and bundles
   * Deinterleaving will order the bundles
   *
   * In the following example we can see the process. The llr contains the demodulated IQs, but they are not ordered from
   REG 0,1,2,..
   * In e_rx (z) we will order the REG ids and group them into bundles.
   * Then we will put the bundles in the correct order as indicated in subclause 7.3.2.2
   *
   llr --------------------------> e_rx (z) ----> e_rx (z)
   |   ...
   |   ...
   |   REG 26
   symbol 2    |   ...
   |   ...
   |   REG 5
   |   REG 2

   |   ...
   |   ...
   |   REG 25
   symbol 1    |   ...
   |   ...
   |   REG 4
   |   REG 1

   |   ...
   |   ...                           ...              ...
   |   REG 24 (bundle 7)             ...              ...
   symbol 0    |   ...                           bundle 3         bundle 6
   |   ...                           bundle 2         bundle 1
   |   REG 3                         bundle 1         bundle 7
   |   REG 0  (bundle 0)             bundle 0         bundle 0

  */
  const int N_regs = coreset_nbr_rb * coreset_time_dur;
  /* interleaving will be done only if reg_bundle_size_L != 0 */
  const int coreset_C = (reg_bundle_size_L_in != 0) ? (uint32_t)(N_regs / (coreset_interleaver_size_R * reg_bundle_size_L_in)) : 0;
  const int coreset_interleaved = (reg_bundle_size_L_in != 0) ? 1 : 0;
  const int reg_bundle_size_L = (reg_bundle_size_L_in != 0) ? reg_bundle_size_L_in : 6;

  int B_rb = reg_bundle_size_L / coreset_time_dur; // nb of RBs occupied by each REG bundle
  int num_bundles_per_cce = 6 / reg_bundle_size_L;
  int n_cce = N_regs / 6;
  int max_bundles = n_cce * num_bundles_per_cce;
  int f_bundle_j_list[max_bundles];
  // for each bundle
  int c = 0, r = 0, f_bundle_j = 0;
  for (int nb = 0; nb < max_bundles && pscch_processing == 0; nb++) {
    if (coreset_interleaved == 0)
      f_bundle_j = nb;
    else {
      if (r == coreset_interleaver_size_R) {
        r = 0;
        c++;
      }
      f_bundle_j = ((r * coreset_C) + c + n_shift) % (N_regs / reg_bundle_size_L);
      r++;
    }
    f_bundle_j_list[nb] = f_bundle_j;
  }

  // Get cce_list indices by bundle index in ascending order
  int f_bundle_j_list_ord[number_of_candidates][max_bundles];
  for (int c_id = 0; c_id < number_of_candidates && pscch_processing == 0; c_id++) {
    int start_bund_cand = CCE[c_id] * num_bundles_per_cce;
    int max_bund_per_cand = L[c_id] * num_bundles_per_cce;
    int f_bundle_j_list_id = 0;
    for (int nb = 0; nb < max_bundles; nb++) {
      for (int bund_cand = start_bund_cand; bund_cand < start_bund_cand + max_bund_per_cand; bund_cand++) {
        if (f_bundle_j_list[bund_cand] == nb) {
          f_bundle_j_list_ord[c_id][f_bundle_j_list_id] = nb;
          f_bundle_j_list_id++;
        }
      }
    }
  }

  int rb_count = 0;
  for (int c_id = 0; c_id < number_of_candidates; c_id++) {
    for (int symbol_idx = 0; symbol_idx < coreset_time_dur; symbol_idx++) {
      if (pscch_processing == 0) {
        for (int cce_count = 0; cce_count < L[c_id]; cce_count++) {
          for (int k = 0; k < NR_NB_REG_PER_CCE / reg_bundle_size_L; k++) { // loop over REG bundles
            int f = f_bundle_j_list_ord[c_id][k + NR_NB_REG_PER_CCE * cce_count / reg_bundle_size_L];
            c16_t *in = llr + f * B_rb * RE_PER_RB_OUT_DMRS + symbol_idx * llr_stride_per_symbol;
            // loop over the RBs of the bundle
            memcpy(e_rx + RE_PER_RB_OUT_DMRS * rb_count, in, B_rb * RE_PER_RB_OUT_DMRS * sizeof(*e_rx));
            rb_count += B_rb;
          }
	}
      } // pscch_processing == 0
      else { //this will need to be changed a bit when we scan for multiple SCI
        memcpy(e_rx,llr,coreset_nbr_rb*coreset_time_dur*RE_PER_RB_OUT_DMRS*sizeof(uint32_t)); // DIAG: was llr+9*nrb (skipped sym0, read OOB)
      }
    }
  }
}

static void nr_pdcch_llr(uint32_t sz, c16_t *rxF, c16_t *llr)
{
  for (int i = 0; i < sz; i++) {
    // We clip the signal
    c16_t res;
    res.r = min(rxF->r, 31);
    res.r = max(-32, res.r);
    res.i = min(rxF->i, 31);
    res.i = max(-32, res.i);
    *llr++ = res;
    LOG_DDD("llr logs: rb=%d i=%d rxF:%d,%d => pdcch_llr:%d,%d\n", i / 18, i, rxF->r, rxF->i, llr->r, llr->i);
    rxF++;
  }
}

// This function will extract the mapped DM-RS PDCCH REs as per 38.211 Section 7.4.1.3.2 (Mapping to physical resources)
static void nr_pdcch_extract_rbs_single(uint32_t rxdataF_sz,
                                        c16_t rxdataF[][rxdataF_sz],
                                        int32_t est_size,
                                        c16_t dl_ch_estimates[][est_size],
                                        int arraySz,
                                        c16_t rxdataF_ext[][arraySz],
                                        c16_t dl_ch_estimates_ext[][arraySz],
                                        NR_DL_FRAME_PARMS *frame_parms,
                                        uint8_t *coreset_freq_dom,
                                        uint32_t rb_offset,
                                        uint32_t coreset_nbr_rb,
                                        uint32_t n_BWP_start,
                                        bool apply_coreset_bitmap)
{
  /*
   * This function is demapping DM-RS PDCCH RE
   * Implementing 38.211 Section 7.4.1.3.2 Mapping to physical resources
   * PDCCH DM-RS signals are mapped on RE a_k_l where:
   * k = 12*n + 4*kprime + 1
   * n=0,1,..
   * kprime=0,1,2
   * According to this equations, DM-RS PDCCH are mapped on k where k%12==1 || k%12==5 || k%12==9
   *
   */

  for (int aarx = 0; aarx < frame_parms->nb_antennas_rx; aarx++) {
    c16_t *dl_ch0 = dl_ch_estimates[aarx];
    c16_t *rxFbase = rxdataF[aarx];
    LOG_DDD("dl_ch0 = &dl_ch_estimates[aarx = (%d)][0]\n", aarx);

    c16_t *dl_ch0_ext = dl_ch_estimates_ext[aarx];
    c16_t *rxF_ext = rxdataF_ext[aarx];

    /*
     * The following for loop handles treatment of PDCCH contained in table rxdataF (in frequency domain).
     * rxdataF is FFT shifted: the first negative frequency of the carrier is at index 0 and the REs of the
     * whole carrier are contiguous, so the REs of a CORESET RB are found at RE_PER_RB * (c_rb + n_BWP_start).
     */

    /* DL CORESET allocation uses six-RB groups. The internal PSCCH
     * descriptor uses an SL-grid-relative start RB and contiguous RB count. */
    const int start = apply_coreset_bitmap ? rb_offset / 6 : rb_offset;
    const int size = apply_coreset_bitmap ? coreset_nbr_rb / 6 : coreset_nbr_rb;
    for (int rb_group = start; rb_group < start + size; rb_group++) {
      /* A DL CORESET uses the 45-bit frequencyDomainResources bitmap from
       * TS 38.331.  PSCCH currently reaches this shared extractor through a
       * compatibility structure whose first two bytes carry start-RB and
       * number-of-RBs directly, so bitmap filtering applies only to PDCCH. */
      if (apply_coreset_bitmap && (coreset_freq_dom[rb_group / 8] & (1 << (7 - (rb_group & 7)))) == 0) {
        continue;
      }
      const int rbs_per_group = apply_coreset_bitmap ? 6 : 1;
      for (int rb = 0; rb < rbs_per_group; rb++) {
        int c_rb = rb_group * rbs_per_group + rb;
        const c16_t *rxF = rxFbase + RE_PER_RB * (c_rb + n_BWP_start);

        const int valid_re[RE_PER_RB_OUT_DMRS] = {0, 2, 3, 4, 6, 7, 8, 10, 11};
        for (int i = 0; i < sizeofArray(valid_re); i++) {
          *rxF_ext++ = rxF[valid_re[i]];
          *dl_ch0_ext++ = dl_ch0[valid_re[i]];
        }
        dl_ch0 += RE_PER_RB;
      }
    }
  }
}

static void nr_pdcch_channel_compensation(int arraySz,
                                          int sz2,
                                          c16_t rxdataF_ext[][sz2],
                                          c16_t dl_ch_estimates_ext[][sz2],
                                          c16_t rxdataF_comp[][arraySz],
                                          int antRx,
                                          uint8_t output_shift)
{
  for (int aarx = 0; aarx < antRx; aarx++) {
    // multiply by conjugated channel, this function require size in _m128i, else it doesn't process all samples
    mult_cpx_conj_vector(dl_ch_estimates_ext[aarx], rxdataF_ext[aarx], rxdataF_comp[aarx], arraySz, output_shift);
  }
}

static void nr_pdcch_detection_mrc(int nb_ant, int sz, c16_t rxdataF_comp[][sz])
{
  c16_t *rx0 = rxdataF_comp[0];
  // MRC on each re of rb
  // input always aligned and accepting tail padding to process all actual samples
  for (int a = 1; a < nb_ant; a++) {
    c16_t *rx = rxdataF_comp[a];
    for (int i = 0; i < sz; i += 4) {
      *(simde__m128i *)(rx0 + i) = simde_mm_adds_epi16(simde_mm_srai_epi16(*(simde__m128i *)(rx0 + i), 1),
                                                       simde_mm_srai_epi16(*(simde__m128i *)(rx + i), 1));
    }
  }
}

/* Produce LLRs from received PDCCH signal */
static void nr_rx_pdcch_symbol(PHY_VARS_NR_UE *ue,
                               const UE_nr_rxtx_proc_t *proc,
                               int symbol,
                               int ss_idx,
                               nr_phy_data_t *phy_data,
                               int llr_size_symbol,
                               c16_t rxdataF[ue->frame_parms.nb_antennas_rx][ue->frame_parms.ofdm_symbol_size],
                               c16_t llr[llr_size_symbol],
			       int pscch_processing)
{
  // PSCCH lives on the SL carrier, so chest + RE extraction must use the SL frame params.
  NR_DL_FRAME_PARMS *fp = pscch_processing ? &ue->SL_UE_PHY_PARAMS.sl_frame_params : &ue->frame_parms;
  NR_UE_PDCCH_CONFIG *phy_pdcch_config = &phy_data->phy_pdcch_config;
  fapi_nr_coreset_t *coreset = &phy_pdcch_config->pdcch_config[ss_idx].coreset;
  int32_t pdcch_est_size = ceil_mod(fp->ofdm_symbol_size + LTE_CE_FILTER_LENGTH, 16);
  __attribute__((aligned(16))) c16_t pdcch_dl_ch_estimates[fp->nb_antennas_rx][pdcch_est_size];
  int n_rb, cset_start;
  if (pscch_processing == 0) get_coreset_rballoc(coreset->frequency_domain_resource,&n_rb,&cset_start);
  else {
   cset_start = coreset->frequency_domain_resource[0];
   n_rb = coreset->frequency_domain_resource[1];
  }
  int rb_offset = cset_start + coreset->rb_offset;
  unsigned short scrambling_id = coreset->pdcch_dmrs_scrambling_id;
  int dmrs_ref = 0;
  if (coreset->CoreSetType == NFAPI_NR_CSET_CONFIG_PDCCH_CONFIG)
    dmrs_ref = phy_pdcch_config->pdcch_config[ss_idx].BWPStart;
  // generate pilot
  c16_t pilot[(n_rb + rb_offset + dmrs_ref) * 3] __attribute__((aligned(16)));
  // Note: pilot returned by the following function is already the complex conjugate of the transmitted DMRS
  const uint32_t *gold = nr_gold_pdcch(fp->N_RB_DL, fp->symbols_per_slot, scrambling_id, proc->nr_slot_rx, symbol);
  const int pilot_rb_offset = pscch_processing ? rb_offset + dmrs_ref : 0;
  const int pilot_n_rb = pscch_processing ? n_rb : n_rb + rb_offset + dmrs_ref;
  nr_pdcch_dmrs_ref(gold, pilot + pilot_rb_offset * 3, pilot_n_rb);
  nr_pdcch_channel_estimation(fp,
                              n_rb,
                              rb_offset,
                              dmrs_ref,
                              phy_pdcch_config->pdcch_config[ss_idx].BWPStart,
                              pdcch_est_size,
                              pdcch_dl_ch_estimates,
                              rxdataF,
                              pilot);

  const int32_t rx_size = ceil_mod(fp->N_RB_DL * 12, 32);
  __attribute__((aligned(32))) c16_t rxdataF_ext[fp->nb_antennas_rx][rx_size];
  __attribute__((aligned(32))) c16_t pdcch_dl_ch_estimates_ext[fp->nb_antennas_rx][rx_size];

  nr_pdcch_extract_rbs_single(fp->ofdm_symbol_size,
                              rxdataF,
                              pdcch_est_size,
                              pdcch_dl_ch_estimates,
                              rx_size,
                              rxdataF_ext,
                              pdcch_dl_ch_estimates_ext,
                              fp,
                              coreset->frequency_domain_resource,
                              rb_offset, // coreset->rb_offset?
                              n_rb,
                              phy_pdcch_config->pdcch_config[ss_idx].BWPStart,
                              !pscch_processing);

  LOG_D(NR_PHY_DCI, "in channel level function (dl_ch_estimates_ext -> dl_ch_estimates_ext)\n");
  int avg[fp->nb_antennas_rx];
  nr_channel_level(0, rx_size, pdcch_dl_ch_estimates_ext, fp->nb_antennas_rx, avg, n_rb * RE_PER_RB_OUT_DMRS);
  int avgs = avg[0];
  for (int i = 1; i < fp->nb_antennas_rx; i++)
      avgs = cmax(avgs, avg[i]);
  const int log2_maxh = (log2_approx(avgs) / 2) + 5; //+frame_parms->nb_antennas_rx;
  int rx_comp_sz = ceil_mod(llr_size_symbol, 4);
  __attribute__((aligned(32))) c16_t rxdataF_comp[fp->nb_antennas_rx][rx_comp_sz];
  memset(rxdataF_comp, 0, sizeof(rxdataF_comp));
  nr_pdcch_channel_compensation(rx_comp_sz,
                                rx_size,
                                rxdataF_ext,
                                pdcch_dl_ch_estimates_ext,
                                rxdataF_comp,
                                fp->nb_antennas_rx,
                                log2_maxh); // log2_maxh+I0_shift

  if (fp->nb_antennas_rx > 1) {
    nr_pdcch_detection_mrc(fp->nb_antennas_rx, rx_comp_sz, rxdataF_comp);
  }
  UEscopeCopy(ue, pdcchRxdataF_comp, rxdataF_comp[0], sizeof(c16_t), 1, llr_size_symbol, 0);
  nr_pdcch_llr(llr_size_symbol, rxdataF_comp[0], llr);
}

static bool is_start_symbol_in_ss(const fapi_nr_dl_config_dci_dl_pdu_rel15_t *ss, const int symbol, const int nb_symb_slot)
{
  return ((ss->coreset.StartSymbolBitmap >> (nb_symb_slot - 1 - symbol)) & 1);
}

static int get_pdcch_mon_occasions_slot(const fapi_nr_dl_config_dci_dl_pdu_rel15_t *ss,
                                        int nb_symb_slot,
                                        uint8_t start_symb[nb_symb_slot])
{
  int sum = 0;
  for (int s = 0; s < nb_symb_slot; s++) {
    if (is_start_symbol_in_ss(ss, s, nb_symb_slot)) {
      if (start_symb != NULL)
        start_symb[sum] = s;
      sum++;
    }
  }

  return sum;
}

int get_max_pdcch_monOcc(const NR_UE_PDCCH_CONFIG *phy_pdcch_config, int nb_symb_slot)
{
  int monOcc = 0;
  for (int ss = 0; ss < phy_pdcch_config->nb_search_space; ss++) {
    monOcc = max(monOcc, get_pdcch_mon_occasions_slot(&phy_pdcch_config->pdcch_config[ss], nb_symb_slot, NULL));
  }
  return monOcc;
}

void set_first_last_pdcch_symb(const NR_UE_PDCCH_CONFIG *phy_pdcch_config, int nb_symb_slot, int *first_symb, int *last_symb)
{
  *first_symb = nb_symb_slot; // max first pdcch symbol
  *last_symb = 0; // min last pdcch symbol
  for (int ss = 0; ss < phy_pdcch_config->nb_search_space; ss++) {
    for (int symb = 0; symb < nb_symb_slot; symb++) {
      if (is_start_symbol_in_ss(&phy_pdcch_config->pdcch_config[ss], symb, nb_symb_slot)) {
        const int duration = phy_pdcch_config->pdcch_config[ss].coreset.duration;
        *first_symb = min(*first_symb, symb);
        *last_symb = max(*last_symb, symb + duration - 1);
      }
    }
  }
}

/* Generates PDCCH LLRs from received symbol for each Search-Space */
void nr_pdcch_generate_llr(PHY_VARS_NR_UE *ue,
                           const UE_nr_rxtx_proc_t *proc,
                           int symbol,
                           nr_phy_data_t *phy_data,
                           int llr_size_symbol,
                           int num_monitoring_occ,
                           int max_symb,
                           c16_t rxdataF[ue->frame_parms.nb_antennas_rx][ue->frame_parms.ofdm_symbol_size],
                           c16_t pdcch_llr[phy_data->phy_pdcch_config.nb_search_space][num_monitoring_occ][max_symb * llr_size_symbol],
	                   int pscch_processing)
{
  const NR_UE_PDCCH_CONFIG *phy_pdcch_config = &phy_data->phy_pdcch_config;

  // Loop over search spaces
  for (int ss_idx = 0; ss_idx < phy_pdcch_config->nb_search_space; ss_idx++) {
    uint8_t start_symb[NR_SYMBOLS_PER_SLOT] = {0};
    const int num_monOcc = get_pdcch_mon_occasions_slot(&phy_pdcch_config->pdcch_config[ss_idx],
                                                        ue->frame_parms.symbols_per_slot,
                                                        start_symb);
    // Loop over monitoring occations within the slot in this ss
    for (int occ = 0; occ < num_monOcc; occ++) {
      const int first_symb = start_symb[occ];
      const int last_symb = first_symb + phy_pdcch_config->pdcch_config[ss_idx].coreset.duration;
      // Decode PDCCH and generate LLR for each ss in this OFDM symbol
      if ((symbol >= first_symb) && (symbol < last_symb)) {
        const int rel_symb_monOcc = symbol - first_symb;
        nr_rx_pdcch_symbol(ue,
                           proc,
                           symbol,
                           ss_idx,
                           phy_data,
                           llr_size_symbol,
                           rxdataF,
                           &pdcch_llr[ss_idx][occ][rel_symb_monOcc * llr_size_symbol],
			   pscch_processing);
      }
    }
  }
}

void nr_pdcch_unscrambling(c16_t *e_rx,
                           uint16_t scrambling_RNTI,
                           uint32_t length,
                           uint16_t pdcch_DMRS_scrambling_id,
                           int16_t *z2)
{
  uint32_t rnti = (uint32_t) scrambling_RNTI;
  uint16_t n_id = pdcch_DMRS_scrambling_id;
  uint32_t *seq = gold_cache(((rnti << 16) + n_id) % (1U << 31), length / 32); // this is c_init in 38.211 v15.1.0 Section 7.3.2.3
  LOG_D(NR_PHY_DCI, "PDCCH Unscrambling: scrambling_RNTI %x\n", rnti);
  int16_t *ptr = &e_rx[0].r;
  for (int i = 0; i < length; i++) {
    if (seq[i / 32] & (1UL << (i % 32)))
      z2[i] = -ptr[i];
    else
      z2[i] = ptr[i];
  }
}

/** @brief Unscramble and polar-decode one PDCCH/PSCCH candidate
 * @param e_size rate matching output length E: L*108 for PDCCH, L*18 for PSCCH
 * @param polar_msg_type NR_POLAR_DCI_MESSAGE_TYPE or NR_POLAR_SCI_MESSAGE_TYPE
 * @return the decoded CRC, to be compared against the expected RNTI */
static uint32_t nr_pdcch_decode_candidate(c16_t *e_rx,
                                          fapi_nr_dl_config_dci_dl_pdu_rel15_t *rel15,
                                          int L,
                                          int payload_size,
                                          int e_size,
                                          int8_t polar_msg_type,
                                          uint64_t payload[2])
{
  int16_t tmp_e[16 * 108];
  nr_pdcch_unscrambling(e_rx, rel15->coreset.scrambling_rnti, e_size, rel15->coreset.pdcch_dmrs_scrambling_id, tmp_e);
  return polar_decoder_int16(tmp_e, payload, 1, polar_msg_type, payload_size, L);
}

static void nr_dci_decoding_procedure(const UE_nr_rxtx_proc_t *proc,
                                      c16_t *pdcch_e_rx,
                                      fapi_nr_dl_config_dci_dl_pdu_rel15_t *rel15,
                                      fapi_nr_dci_indication_t *dci_ind)
{
  int e_rx_cand_idx = 0;
  // if DCI for SIB we don't break after finding 1st DCI with that RNTI
  // there might be SIB1 and otherSIB in the same slot with the same length
  bool is_SI = rel15->rnti == SI_RNTI;

  for (int j = 0; j < rel15->number_of_candidates; j++) {
    int CCEind = rel15->CCE[j];
    int L = rel15->L[j];

    // Loop over possible DCI lengths
    
    for (int k = 0; k < rel15->num_dci_options; k++) {
      // skip this candidate if we've already found one with the
      // same rnti and size at a different aggregation level
      int dci_length = rel15->dci_length_options[k];
      int ind;
      for (ind = 0; ind < dci_ind->number_of_dcis; ind++) {
        if (!is_SI && rel15->rnti == dci_ind->dci_list[ind].rnti && dci_length == dci_ind->dci_list[ind].payloadSize) {
          break;
        }
      }
      if (ind < dci_ind->number_of_dcis)
        continue;
      uint64_t dci_estimation[2] = {0};
      LOG_D(NR_PHY_DCI,
            "%4i.%2i Trying DCI candidate %d of %d number of candidates, CCE %d (%d), L %d, length %d, format %d\n",
            proc->frame_rx,
            proc->nr_slot_rx,
            j,
            rel15->number_of_candidates,
            CCEind,
            e_rx_cand_idx,
            L,
            dci_length,
            rel15->dci_format_options[k]);

      const uint32_t crc = nr_pdcch_decode_candidate(&pdcch_e_rx[e_rx_cand_idx],
                                                     rel15,
                                                     L,
                                                     dci_length,
                                                     L * 108,
                                                     NR_POLAR_DCI_MESSAGE_TYPE,
                                                     dci_estimation);

      rnti_t n_rnti = rel15->rnti;
      if (crc == n_rnti) {
        LOG_D(NR_PHY_DCI,
              "(%i.%i) Received DCI indication (rnti %x,dci format %d,n_CCE %d,payloadSize %d,payload %llx)\n",
              proc->frame_rx,
              proc->nr_slot_rx,
              n_rnti,
              rel15->dci_format_options[k],
              CCEind,
              dci_length,
              *(unsigned long long *)dci_estimation);
        AssertFatal(dci_ind->number_of_dcis < sizeofArray(dci_ind->dci_list), "Fix allocation\n");
        fapi_nr_dci_indication_pdu_t *dci = dci_ind->dci_list + dci_ind->number_of_dcis;
        int n_rb, cset_start;
        get_coreset_rballoc(rel15->coreset.frequency_domain_resource, &n_rb, &cset_start);
        *dci = (fapi_nr_dci_indication_pdu_t){
            .rnti = n_rnti,
            .n_CCE = CCEind,
            // TS 38.213 9.2.1: number of CCEs in the CORESET of the PDCCH reception (not the aggregation level),
            // used for the PUCCH resource index r_PUCCH = floor(2 n_CCE,0 / N_CCE) + 2 delta_PRI
            .N_CCE = n_rb * rel15->coreset.duration / NR_NB_REG_PER_CCE,
            .dci_format = rel15->dci_format_options[k],
            .ss_type = rel15->ss_type_options[k],
            .coreset_type = rel15->coreset.CoreSetType,
        };

        dci->cset_start = rel15->BWPStart + cset_start + rel15->coreset.rb_offset;
        dci->payloadSize = dci_length;
        memcpy(dci->payloadBits, dci_estimation, (dci_length + 7) / 8);
        dci_ind->number_of_dcis++;
        break;    // If DCI is found, no need to check for remaining DCI lengths
      } else {
        LOG_D(NR_PHY_DCI,
              "(%i.%i) Decoded crc %x does not match rnti %x for DCI format %d\n",
              proc->frame_rx,
              proc->nr_slot_rx,
              crc,
              n_rnti,
              rel15->dci_format_options[k]);
      }
    }
    e_rx_cand_idx += RE_PER_RB_OUT_DMRS * L * 6; // e_rx index for next candidate (L CCEs, 6 REGs per CCE and 9 REs per REG )
  }
}

static void nr_sci_decoding_procedure(const UE_nr_rxtx_proc_t *proc,
                                      c16_t *pdcch_e_rx,
                                      fapi_nr_dl_config_dci_dl_pdu_rel15_t *rel15,
                                      sl_nr_sci_indication_t *sci_ind,
                                      uint16_t sl_subch_index)
{
  int e_rx_cand_idx = 0;

  for (int j = 0; j < rel15->number_of_candidates; j++) {
    int CCEind = rel15->CCE[j];
    int L = rel15->L[j];

    // Loop over possible SCI lengths
    for (int k = 0; k < rel15->num_dci_options; k++) {
      int dci_length = rel15->dci_length_options[k];
      uint64_t dci_estimation[2] = {0};
      LOG_D(NR_PHY_DCI,
            "%4i.%2i Trying SCI candidate %d of %d number of candidates, CCE %d (%d), L %d, length %d, format %d\n",
            proc->frame_rx,
            proc->nr_slot_rx,
            j,
            rel15->number_of_candidates,
            CCEind,
            e_rx_cand_idx,
            L,
            dci_length,
            rel15->dci_format_options[k]);

      const uint32_t crc = nr_pdcch_decode_candidate(&pdcch_e_rx[e_rx_cand_idx],
                                                     rel15,
                                                     L,
                                                     dci_length,
                                                     L * 18,
                                                     NR_POLAR_SCI_MESSAGE_TYPE,
                                                     dci_estimation);

      rnti_t n_rnti = rel15->rnti;
      if (crc == n_rnti) {
        LOG_D(NR_PHY_DCI,
              "(%i.%i) Received SCI indication (rnti %x,dci format %d,n_CCE %d,payloadSize %d,payload %llx)\n",
              proc->frame_rx,
              proc->nr_slot_rx,
              n_rnti,
              rel15->dci_format_options[k],
              CCEind,
              dci_length,
              *(unsigned long long *)dci_estimation);
        sl_nr_sci_indication_pdu_t *sci = &sci_ind->sci_pdu[sci_ind->number_of_SCIs];
        *sci = (sl_nr_sci_indication_pdu_t){
            .sci_format_type = SL_SCI_FORMAT_1A_ON_PSCCH,
            .subch_index = sl_subch_index,
            .pscch_rsrp = 0,
            .sci_payloadlen =  dci_length,
            .Nid = nr_sl_sci1_nid(dci_estimation[0], dci_length)
        };
        memcpy(sci->sci_payloadBits,&dci_estimation,8);
        sci_ind->number_of_SCIs++;
        break;    // If SCI is found, no need to check for remaining DCI lengths
      } else {
        LOG_D(NR_PHY_DCI,
              "(%i.%i) Decoded crc %x does not match rnti %x for DCI format %d\n",
              proc->frame_rx,
              proc->nr_slot_rx,
              crc,
              n_rnti,
              rel15->dci_format_options[k]);
      }
    }
    e_rx_cand_idx += RE_PER_RB_OUT_DMRS * L * 6; // e_rx index for next candidate (L CCEs, 6 REGs per CCE and 9 REs per REG )
  }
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
/* Decode DCI from LLRs for each Search-Space and send to MAC */
void nr_pdcch_dci_indication(const UE_nr_rxtx_proc_t *proc,
                             int llr_size,
                             int max_monOcc,
                             PHY_VARS_NR_UE *ue,
                             nr_phy_data_t *phy_data,
                             c16_t llr[phy_data->phy_pdcch_config.nb_search_space][max_monOcc][llr_size],
                             int sci_indication)
{
  NR_UE_PDCCH_CONFIG *phy_pdcch_config = &phy_data->phy_pdcch_config;

  fapi_nr_dci_indication_t dci_ind = {.SFN = proc->frame_rx, .slot = proc->nr_slot_rx};
  sl_nr_sci_indication_t sci_ind = {.sfn = proc->frame_rx, .slot = proc->nr_slot_rx};

  for (int ss_idx = 0; ss_idx < phy_pdcch_config->nb_search_space; ss_idx++) {
    fapi_nr_dl_config_dci_dl_pdu_rel15_t *rel15 = &phy_pdcch_config->pdcch_config[ss_idx];
    uint8_t unused_start_symb[NR_SYMBOLS_PER_SLOT] = {0};
    const int num_monitoring_occ = get_pdcch_mon_occasions_slot(rel15, ue->frame_parms.symbols_per_slot, unused_start_symb);
    const int llr_stride = llr_size / rel15->coreset.duration;
    int n_rb, cset_start;
    if (!sci_indication) {
      get_coreset_rballoc(rel15->coreset.frequency_domain_resource, &n_rb, &cset_start);
    } else {
      cset_start = rel15->coreset.frequency_domain_resource[0];
      n_rb = rel15->coreset.frequency_domain_resource[1];
    }
    for (int m = 0; m < num_monitoring_occ; m++) {
      /// PDCCH/DCI e-sequence (input to rate matching).
      c16_t pdcch_e_rx[NR_MAX_PDCCH_SIZE];

      nr_pdcch_demapping_deinterleaving(n_rb,
                                        llr[ss_idx][m],
                                        pdcch_e_rx,
                                        rel15->coreset.duration,
                                        rel15->coreset.RegBundleSize,
                                        rel15->coreset.InterleaverSize,
                                        rel15->coreset.ShiftIndex,
                                        rel15->number_of_candidates,
                                        rel15->CCE,
                                        rel15->L,
                                        llr_stride,
                                        sci_indication);

      if (sci_indication)
        nr_sci_decoding_procedure(proc, pdcch_e_rx, rel15, &sci_ind, ss_idx);
      else
        nr_dci_decoding_procedure(proc, pdcch_e_rx, rel15, &dci_ind);
    }
  }


  for (int i = 0; i < (sci_indication? sci_ind.number_of_SCIs : dci_ind.number_of_dcis); i++) {
    LOG_D(PHY,
          "Frame.slot: %d.%d: DCI %i of %d total DCIs found --> %s %x : format %d\n",
          proc->frame_rx,
          proc->nr_slot_rx,
          i + 1,
          sci_indication ? sci_ind.number_of_SCIs : dci_ind.number_of_dcis,
          sci_indication ? "Nid" : "RNTI",
          sci_indication ? sci_ind.sci_pdu[i].Nid : dci_ind.dci_list[i].rnti,
          sci_indication ? sci_ind.sci_pdu[i].sci_format_type : dci_ind.dci_list[i].dci_format);
  }

  /* Send to MAC */
  if (sci_indication) {
    nr_sidelink_indication_t sl_indication = {.module_id = ue->Mod_id,
                                              .hfn_rx = proc->hfn_rx,
                                              .frame_rx = proc->frame_rx,
                                              .slot_rx = proc->nr_slot_rx,
                                              .hfn_tx = proc->hfn_tx,
                                              .frame_tx = proc->frame_tx,
                                              .slot_tx = proc->nr_slot_tx,
                                              .slot_type = SIDELINK_SLOT_TYPE_RX,
                                              .sci_ind = &sci_ind,
                                              .phy_data = phy_data};
    ue->if_inst->sl_indication(&sl_indication);
  }
  else {
    nr_downlink_indication_t dl_indication = (nr_downlink_indication_t){.gNB_index = proc->gNB_id,
                                                                        .module_id = ue->Mod_id,
                                                                        .cc_id = ue->CC_id,
                                                                        .hfn = proc->hfn_rx,
                                                                        .frame = proc->frame_rx,
                                                                        .slot = proc->nr_slot_rx,
                                                                        .phy_data = phy_data,
                                                                        .dci_ind = &dci_ind};
    ue->if_inst->dl_indication(&dl_indication);
  }
  phy_pdcch_config->nb_search_space = 0;
  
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

    // Small direct-mapped cache for static CORESET (CCE, L) -> reg_offs[] mapping
    enum { REG_CACHE_SIZE = 128 };
    typedef struct {
      uint64_t key;
      uint16_t reg_offs[POLAR_GPU_MAX_REGS_PER_CAND];
    } reg_cache_entry_t;
    static __thread reg_cache_entry_t reg_cache[REG_CACHE_SIZE];

    const uint64_t ss_key_base = ((uint64_t)(n_rb & 0x1ff))
                                 | ((uint64_t)(dur & 0x7) << 9)
                                 | ((uint64_t)(reg_bundle_L_in & 0xf) << 12)
                                 | ((uint64_t)(coreset->InterleaverSize & 0xf) << 16)
                                 | ((uint64_t)(coreset->ShiftIndex & 0x3ff) << 20)
                                 | ((uint64_t)(llr_size_symbol & 0x3fff) << 30);

    const uint32_t pdcch_c_init =
        (((uint32_t)coreset->scrambling_rnti << 16) + coreset->pdcch_dmrs_scrambling_id) % (1U << 31);

    for (int m = 0; m < num_mon_occ; m++) {
      for (int j = 0; j < rel15->number_of_candidates; j++) {
        int CCEind = rel15->CCE[j];
        int L = rel15->L[j];
        int num_regs_cand = L * 6;
        if (num_regs_cand > POLAR_GPU_MAX_REGS_PER_CAND) return false;

        const uint64_t ckey = ss_key_base | ((uint64_t)(CCEind & 0xff) << 44) | ((uint64_t)(L & 0x1f) << 52) | (1ULL << 63);
        const uint32_t slot_hash = (uint32_t)((ckey ^ (ckey >> 17) ^ (ckey >> 37) ^ (ckey >> 49)) & (REG_CACHE_SIZE - 1));
        reg_cache_entry_t *ce = &reg_cache[slot_hash];
        if (ce->key != ckey) {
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

          int reg_idx = 0;
          for (int symbol_idx = 0; symbol_idx < dur; symbol_idx++) {
            for (int cce_cnt = 0; cce_cnt < L; cce_cnt++) {
              for (int kb = 0; kb < num_bundles_per_cce; kb++) {
                int f = f_ord[kb + cce_cnt * num_bundles_per_cce];
                for (int rb_i = 0; rb_i < B_rb; rb_i++) {
                  ce->reg_offs[reg_idx++] = (uint16_t)(symbol_idx * llr_size_symbol + (f * B_rb + rb_i) * RE_PER_RB_OUT_DMRS);
                }
              }
            }
          }
          ce->key = ckey;
        }
        const uint16_t *reg_offs = ce->reg_offs;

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
