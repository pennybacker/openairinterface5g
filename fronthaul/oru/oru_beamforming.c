/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#include "oru_beamforming.h"
#include "openair1/PHY/TOOLS/tools_defs.h"
#include "common/utils/nr/nr_common.h"
#include "log.h"
#include <string.h>

static void combine_passthrough(c16_t **txDataF,
                                int nb_tx,
                                int n_sc,
                                const dl_iq_stream_t *streams,
                                int num_streams,
                                c16_t rotation)
{
  for (int aatx = 0; aatx < nb_tx; aatx++) {
    memset(txDataF[aatx], 0, n_sc * sizeof(c16_t));
  }

  // Direct overwrite, assume no overalpping streams on the same tx antenna.
  for (int i = 0; i < num_streams; i++) {
    const dl_iq_stream_t *stream = &streams[i];
    if (stream->ant_id >= (unsigned)nb_tx) {
      continue;
    }
    c16_t *dst = &txDataF[stream->ant_id][stream->start_prb * NR_NB_SC_PER_RB];
    const c16_t *src = (const c16_t *)stream->iq;
    rotate_cpx_vector(src, rotation, dst, stream->num_prb * NR_NB_SC_PER_RB, 15);
  }
}

static void apply_dl_dynamic_bfw(c16_t **txDataF, int nb_tx, const dl_iq_stream_t *stream, c16_t rotation)
{
  const oru_bfw_block_t *bfw = stream->bfw;
  const int n_ant = nb_tx < (int)bfw->num_weights ? nb_tx : (int)bfw->num_weights;
  const c16_t *src = (const c16_t *)stream->iq;

  if (bfw->kind != ORU_BFW_EXT11 || bfw->num_bundles <= 1) {
    const int n_re = stream->num_prb * NR_NB_SC_PER_RB;
    const int re_off = stream->start_prb * NR_NB_SC_PER_RB;
    for (int txru = 0; txru < n_ant; txru++) {
      c16_t w_rot = c16mulShiftSat(bfw->weights[txru], rotation, 15);
      rotate_add_cpx_vector(src, w_rot, &txDataF[txru][re_off], n_re, 15);
    }
    return;
  }

  const int bund_prb = bfw->num_bund_prb > 0 ? (int)bfw->num_bund_prb : 1;
  const int end_prb = stream->start_prb + stream->num_prb;
  int p = stream->start_prb;
  while (p < end_prb) {
    int rel = p - (int)bfw->section_start_prb;
    if (rel < 0)
      rel = 0;
    int b = ((int)bfw->bundle_offset + rel) / bund_prb;
    if (b >= (int)bfw->num_bundles)
      b = (int)bfw->num_bundles - 1;
    int next_rel = (b + 1) * bund_prb - (int)bfw->bundle_offset;
    int p_end = (int)bfw->section_start_prb + next_rel;
    if (p_end <= p)
      p_end = p + 1;
    if (p_end > end_prb)
      p_end = end_prb;
    const int src_re_off = (p - stream->start_prb) * NR_NB_SC_PER_RB;
    const int dst_re_off = p * NR_NB_SC_PER_RB;
    const int chunk_re = (p_end - p) * NR_NB_SC_PER_RB;
    const c16_t *w_vec = bfw->weights + (size_t)b * bfw->num_weights;
    for (int txru = 0; txru < n_ant; txru++) {
      c16_t w_rot = c16mulShiftSat(w_vec[txru], rotation, 15);
      rotate_add_cpx_vector(src + src_re_off, w_rot, &txDataF[txru][dst_re_off], chunk_re, 15);
    }
    p = p_end;
  }
}

static void combine_weighted(c16_t **txDataF,
                             int nb_tx,
                             int n_sc,
                             const dl_iq_stream_t *streams,
                             int num_streams,
                             const oru_codebook_t *cb,
                             c16_t rotation)
{
  for (int aatx = 0; aatx < nb_tx; aatx++) {
    memset(txDataF[aatx], 0, n_sc * sizeof(c16_t));
  }

  for (int i = 0; i < num_streams; i++) {
    const dl_iq_stream_t *stream = &streams[i];
    if (stream->bfw != NULL) {
      apply_dl_dynamic_bfw(txDataF, nb_tx, stream, rotation);
      continue;
    }
    if (cb->nb_fh_streams <= 0) {
      if (stream->ant_id < (unsigned)nb_tx) {
        const c16_t *src = (const c16_t *)stream->iq;
        const int n_re = stream->num_prb * NR_NB_SC_PER_RB;
        const int re_off = stream->start_prb * NR_NB_SC_PER_RB;
        rotate_add_cpx_vector(src, rotation, &txDataF[stream->ant_id][re_off], n_re, 15);
      }
      continue;
    }
    if (cb->nb_beams <= 0) {
      LOG_W(PHY, "DL stream ant_id %d has no dynamic BFW and no static codebook, dropping\n", stream->ant_id);
      continue;
    }
    if (stream->ant_id >= cb->nb_fh_streams) {
      LOG_W(PHY, "DL stream ant_id %d exceeds nb_fh_streams %d, dropping\n", stream->ant_id, cb->nb_fh_streams);
      continue;
    }
    int bidx = stream->beam_id;
    if (bidx >= cb->nb_beams) {
      LOG_W(PHY, "beam_id %u out of range (nb_beams=%d), falling back to beam 0\n", stream->beam_id, cb->nb_beams);
      bidx = 0;
    }
    const c16_t *src = (const c16_t *)stream->iq;
    const int n_re = stream->num_prb * NR_NB_SC_PER_RB;
    const int re_off = stream->start_prb * NR_NB_SC_PER_RB;
    for (int txru = 0; txru < nb_tx; txru++) {
      // Fold rotation into the weight once, instead of a separate rotate pass afterward. Fused
      // multiply+saturating-accumulate straight into txDataF - no scratch buffer, one pass. The fold
      // saturates too: weights are arbitrary int16 from config, so w * rotation can exceed Q1.15.
      c16_t w_rot = c16mulShiftSat(cb->w[bidx][txru][stream->ant_id], rotation, 15);
      rotate_add_cpx_vector(src, w_rot, &txDataF[txru][re_off], n_re, 15);
    }
  }
}

void combine_dl_streams(c16_t **txDataF,
                        int nb_tx,
                        int n_sc,
                        const dl_iq_stream_t *streams,
                        int num_streams,
                        const oru_codebook_t *cb,
                        c16_t rotation)
{
  bool has_dynamic = false;
  for (int i = 0; i < num_streams; i++) {
    if (streams[i].bfw != NULL) {
      has_dynamic = true;
      break;
    }
  }
  if (cb->nb_fh_streams <= 0 && !has_dynamic) {
    combine_passthrough(txDataF, nb_tx, n_sc, streams, num_streams, rotation);
  } else {
    combine_weighted(txDataF, nb_tx, n_sc, streams, num_streams, cb, rotation);
  }
}

void combine_ul_beam_fd(const c16_t *const fft_data[],
                        int nb_rx,
                        int k0,
                        int nk,
                        const oru_codebook_t *cb,
                        int beam_id,
                        int stream_id,
                        c16_t *out)
{
  if (stream_id >= cb->nb_fh_streams) {
    LOG_W(PHY, "UL stream %d exceeds nb_fh_streams %d, dropping\n", stream_id, cb->nb_fh_streams);
    memset(&out[k0], 0, nk * sizeof(c16_t));
    return;
  }
  int bidx = beam_id;
  if (bidx >= cb->nb_beams) {
    LOG_W(PHY, "beam_id %u out of range (nb_beams=%d), falling back to beam 0\n", beam_id, cb->nb_beams);
    bidx = 0;
  }
  memset(&out[k0], 0, nk * sizeof(c16_t));
  if (nb_rx > ORU_CODEBOOK_MAX_NB_TX) {
    LOG_W(PHY, "nb_rx %d exceeds codebook antenna dimension %d, combining first %d antennas\n",
          nb_rx, ORU_CODEBOOK_MAX_NB_TX, ORU_CODEBOOK_MAX_NB_TX);
  }
  const int nb_ant = nb_rx < ORU_CODEBOOK_MAX_NB_TX ? nb_rx : ORU_CODEBOOK_MAX_NB_TX;
  for (int a = 0; a < nb_ant; a++) {
    // Same per-bin saturating multiply-accumulate as the DL codebook path, with the same weight:
    // see the header for why UL uses w, not conj(w).
    rotate_add_cpx_vector(&fft_data[a][k0], cb->w[bidx][a][stream_id], &out[k0], nk, 15);
  }
}

void combine_ul_beam_prbs(const c16_t *const fft_data[],
                          int nb_rx,
                          int nbins,
                          int start_prb,
                          int num_prb,
                          const oru_codebook_t *cb,
                          int beam_id,
                          int stream_id,
                          c16_t *out)
{
  const int c0 = min(start_prb * NR_NB_SC_PER_RB, nbins);
  const int c1 = min((start_prb + num_prb) * NR_NB_SC_PER_RB, nbins);
  if (c1 > c0)
    combine_ul_beam_fd(fft_data, nb_rx, c0, c1 - c0, cb, beam_id, stream_id, out);
}

static void combine_ul_weights_fd(const c16_t *const fft_data[],
                                  int nb_rx,
                                  int k0,
                                  int nk,
                                  const c16_t *w_vec,
                                  int n_weights,
                                  c16_t *out)
{
  memset(&out[k0], 0, (size_t)nk * sizeof(c16_t));
  const int nb_ant = nb_rx < n_weights ? nb_rx : n_weights;
  for (int a = 0; a < nb_ant; a++) {
    rotate_add_cpx_vector(&fft_data[a][k0], w_vec[a], &out[k0], nk, 15);
  }
}

void combine_ul_dynamic_fd(const c16_t *const fft_data[],
                           int nb_rx,
                           int k0,
                           int nk,
                           const oru_bfw_block_t *bfw,
                           c16_t *out)
{
  if (bfw == NULL || nk <= 0)
    return;
  combine_ul_weights_fd(fft_data, nb_rx, k0, nk, bfw->weights, bfw->num_weights, out);
}

void combine_ul_dynamic_prbs(const c16_t *const fft_data[],
                             int nb_rx,
                             int nbins,
                             int start_prb,
                             int num_prb,
                             const oru_bfw_block_t *bfw,
                             c16_t *out)
{
  if (bfw == NULL || num_prb <= 0)
    return;
  const int c0 = min(start_prb * NR_NB_SC_PER_RB, nbins);
  const int c1 = min((start_prb + num_prb) * NR_NB_SC_PER_RB, nbins);
  if (c1 <= c0)
    return;

  if (bfw->kind != ORU_BFW_EXT11 || bfw->num_bundles <= 1) {
    combine_ul_weights_fd(fft_data, nb_rx, c0, c1 - c0, bfw->weights, bfw->num_weights, out);
    return;
  }

  const int bund_prb = bfw->num_bund_prb > 0 ? (int)bfw->num_bund_prb : 1;
  const int max_prb = nbins / NR_NB_SC_PER_RB;
  const int end_prb = min(start_prb + num_prb, max_prb);
  int p = start_prb;
  while (p < end_prb) {
    int rel = p - (int)bfw->section_start_prb;
    if (rel < 0)
      rel = 0;
    int b = ((int)bfw->bundle_offset + rel) / bund_prb;
    if (b >= (int)bfw->num_bundles)
      b = (int)bfw->num_bundles - 1;
    int next_rel = (b + 1) * bund_prb - (int)bfw->bundle_offset;
    int p_end = (int)bfw->section_start_prb + next_rel;
    if (p_end <= p)
      p_end = p + 1;
    if (p_end > end_prb)
      p_end = end_prb;
    const int k0 = p * NR_NB_SC_PER_RB;
    const int nk = (p_end - p) * NR_NB_SC_PER_RB;
    const c16_t *w_vec = bfw->weights + (size_t)b * bfw->num_weights;
    combine_ul_weights_fd(fft_data, nb_rx, k0, nk, w_vec, bfw->num_weights, out);
    p = p_end;
  }
}
