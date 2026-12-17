/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#include "gtest/gtest.h"
#include <algorithm>
#include <vector>

extern "C" {
#include <stdint.h>
#include <string.h>
#include "oru_beamforming.h"
#include "openair1/PHY/TOOLS/tools_defs.h"
#include "common/utils/nr/nr_common.h"
#include "log.h"
#include "common/config/config_userapi.h"

configmodule_interface_t *uniqCfg = NULL;
}

#define N_RB 2

// The passthrough path rotates with rotate_cpx_vector(), which rounds on aarch64 for a shift of 15
// (NEON vqrdmlah) while c16mulShift() truncates, so the two can differ by 1 LSB there.
#ifdef __aarch64__
static const int rotate_q15_tolerance = 1;
#else
static const int rotate_q15_tolerance = 0;
#endif
#define N_SC (N_RB * NR_NB_SC_PER_RB)

static void fill_iq(uint32_t *buf, int n_re, int16_t base)
{
  c16_t *iq = (c16_t *)buf;
  for (int i = 0; i < n_re; i++) {
    iq[i].r = (int16_t)(base + i);
    iq[i].i = (int16_t)(base - i);
  }
}

static void assert_zero(const c16_t *buf, int n_re)
{
  for (int i = 0; i < n_re; i++) {
    EXPECT_EQ(buf[i].r, 0);
    EXPECT_EQ(buf[i].i, 0);
  }
}

// No codebook: placement only, but every RE still passes through the rotation multiply exactly
// once - single stream at PRB 0, PRB 1 must stay zero, other antenna must stay zero.
TEST(oru_beamforming, passthrough_single_stream)
{
  oru_codebook_t cb = {.nb_fh_streams = 0};
  c16_t rotation = {.r = 23170, .i = 23170}; // ~45 degrees, non-trivial

  uint32_t iq_buf[NR_NB_SC_PER_RB];
  fill_iq(iq_buf, NR_NB_SC_PER_RB, 100);

  dl_iq_stream_t streams[1] = {{.ant_id = 0, .beam_id = 7, .start_prb = 0, .num_prb = 1, .iq = iq_buf}};

  uint32_t ant0_buf[N_SC], ant1_buf[N_SC];
  c16_t *txDataF[2] = {(c16_t *)ant0_buf, (c16_t *)ant1_buf};

  combine_dl_streams(txDataF, 2, N_SC, streams, 1, &cb, rotation);

  c16_t *ant0 = (c16_t *)ant0_buf;
  const c16_t *src = (const c16_t *)iq_buf;
  for (int i = 0; i < NR_NB_SC_PER_RB; i++) {
    c16_t expected = c16mulShift(src[i], rotation, 15);
    EXPECT_NEAR(ant0[i].r, expected.r, rotate_q15_tolerance);
    EXPECT_NEAR(ant0[i].i, expected.i, rotate_q15_tolerance);
  }
  assert_zero(ant0 + NR_NB_SC_PER_RB, NR_NB_SC_PER_RB);
  assert_zero((c16_t *)ant1_buf, N_SC);
}

// Two streams on the same antenna, disjoint PRBs: both get placed at their own offset.
TEST(oru_beamforming, passthrough_multi_stream_placement)
{
  oru_codebook_t cb = {.nb_fh_streams = 0};
  c16_t rotation = {.r = 32767, .i = 0}; // ~identity, exercises the multiply without complicating expected values

  uint32_t iq_a[NR_NB_SC_PER_RB], iq_b[NR_NB_SC_PER_RB];
  fill_iq(iq_a, NR_NB_SC_PER_RB, 10);
  fill_iq(iq_b, NR_NB_SC_PER_RB, -40);

  dl_iq_stream_t streams[2] = {
      {.ant_id = 0, .beam_id = 1, .start_prb = 0, .num_prb = 1, .iq = iq_a},
      {.ant_id = 0, .beam_id = 2, .start_prb = 1, .num_prb = 1, .iq = iq_b},
  };

  uint32_t ant0_buf[N_SC];
  c16_t *txDataF[1] = {(c16_t *)ant0_buf};

  combine_dl_streams(txDataF, 1, N_SC, streams, 2, &cb, rotation);

  c16_t *ant0 = (c16_t *)ant0_buf;
  for (int i = 0; i < NR_NB_SC_PER_RB; i++) {
    c16_t exp_a = c16mulShift(((c16_t *)iq_a)[i], rotation, 15);
    c16_t exp_b = c16mulShift(((c16_t *)iq_b)[i], rotation, 15);
    EXPECT_NEAR(ant0[i].r, exp_a.r, rotate_q15_tolerance);
    EXPECT_NEAR(ant0[i].i, exp_a.i, rotate_q15_tolerance);
    EXPECT_NEAR(ant0[NR_NB_SC_PER_RB + i].r, exp_b.r, rotate_q15_tolerance);
    EXPECT_NEAR(ant0[NR_NB_SC_PER_RB + i].i, exp_b.i, rotate_q15_tolerance);
  }
}

// Codebook mode: one logical stream weight-combined onto two antennas with different weight
// vectors, with rotation folded into each weight.
TEST(oru_beamforming, codebook_single_stream_two_antennas)
{
  oru_codebook_t cb = {0};
  cb.nb_fh_streams = 1;
  cb.nb_beams = 1;
  cb.w[0][0][0] = (c16_t){.r = 20000, .i = 5000};
  cb.w[0][1][0] = (c16_t){.r = -8000, .i = 15000};
  c16_t rotation = {.r = 23170, .i = -23170};

  uint32_t iq_buf[NR_NB_SC_PER_RB];
  fill_iq(iq_buf, NR_NB_SC_PER_RB, 200);
  dl_iq_stream_t streams[1] = {{.ant_id = 0, .beam_id = 0, .start_prb = 0, .num_prb = 1, .iq = iq_buf}};

  uint32_t ant0_buf[N_SC], ant1_buf[N_SC];
  c16_t *txDataF[2] = {(c16_t *)ant0_buf, (c16_t *)ant1_buf};

  combine_dl_streams(txDataF, 2, N_SC, streams, 1, &cb, rotation);

  const c16_t *src = (const c16_t *)iq_buf;
  c16_t *ant0 = (c16_t *)ant0_buf;
  c16_t *ant1 = (c16_t *)ant1_buf;
  c16_t w0_rot = c16mulShift(cb.w[0][0][0], rotation, 15);
  c16_t w1_rot = c16mulShift(cb.w[0][1][0], rotation, 15);
  for (int i = 0; i < NR_NB_SC_PER_RB; i++) {
    c16_t exp0 = c16mulShift(src[i], w0_rot, 15);
    c16_t exp1 = c16mulShift(src[i], w1_rot, 15);
    EXPECT_EQ(ant0[i].r, exp0.r);
    EXPECT_EQ(ant0[i].i, exp0.i);
    EXPECT_EQ(ant1[i].r, exp1.r);
    EXPECT_EQ(ant1[i].i, exp1.i);
  }
  assert_zero(ant0 + NR_NB_SC_PER_RB, NR_NB_SC_PER_RB);
  assert_zero(ant1 + NR_NB_SC_PER_RB, NR_NB_SC_PER_RB);
}

// Sub-band beam switching: one stream, two PRB ranges, two beams - each range keeps its own weight.
TEST(oru_beamforming, codebook_sub_band_beam_switch)
{
  oru_codebook_t cb = {0};
  cb.nb_fh_streams = 1;
  cb.nb_beams = 2;
  cb.w[0][0][0] = (c16_t){.r = 30000, .i = 0};
  cb.w[1][0][0] = (c16_t){.r = 0, .i = 30000};
  c16_t rotation = {.r = 32767, .i = 0};

  uint32_t iq_a[NR_NB_SC_PER_RB], iq_b[NR_NB_SC_PER_RB];
  fill_iq(iq_a, NR_NB_SC_PER_RB, 50);
  fill_iq(iq_b, NR_NB_SC_PER_RB, 50); // same source pattern - only the weight/beam differs

  dl_iq_stream_t streams[2] = {
      {.ant_id = 0, .beam_id = 0, .start_prb = 0, .num_prb = 1, .iq = iq_a},
      {.ant_id = 0, .beam_id = 1, .start_prb = 1, .num_prb = 1, .iq = iq_b},
  };

  uint32_t ant0_buf[N_SC];
  c16_t *txDataF[1] = {(c16_t *)ant0_buf};
  combine_dl_streams(txDataF, 1, N_SC, streams, 2, &cb, rotation);

  c16_t *ant0 = (c16_t *)ant0_buf;
  c16_t w0_rot = c16mulShift(cb.w[0][0][0], rotation, 15);
  c16_t w1_rot = c16mulShift(cb.w[1][0][0], rotation, 15);
  for (int i = 0; i < NR_NB_SC_PER_RB; i++) {
    c16_t exp_lo = c16mulShift(((c16_t *)iq_a)[i], w0_rot, 15);
    c16_t exp_hi = c16mulShift(((c16_t *)iq_b)[i], w1_rot, 15);
    EXPECT_EQ(ant0[i].r, exp_lo.r);
    EXPECT_EQ(ant0[i].i, exp_lo.i);
    EXPECT_EQ(ant0[NR_NB_SC_PER_RB + i].r, exp_hi.r);
    EXPECT_EQ(ant0[NR_NB_SC_PER_RB + i].i, exp_hi.i);
  }
  // The two beams' weights are different (real-only vs imaginary-only), so unless sub-band
  // switching actually worked, the low/high PRB halves would be identical - assert they differ.
  EXPECT_NE(memcmp(ant0, ant0 + NR_NB_SC_PER_RB, NR_NB_SC_PER_RB * sizeof(c16_t)), 0);
}

// Two logical streams contributing to the SAME PRB range of the same physical antenna: their
// weighted contributions must accumulate (spatial combination), not overwrite each other.
TEST(oru_beamforming, codebook_stream_accumulation)
{
  oru_codebook_t cb = {0};
  cb.nb_fh_streams = 2;
  cb.nb_beams = 1;
  cb.w[0][0][0] = (c16_t){.r = 15000, .i = 0};
  cb.w[0][0][1] = (c16_t){.r = 10000, .i = 0};
  c16_t rotation = {.r = 32767, .i = 0};

  uint32_t iq_a[NR_NB_SC_PER_RB], iq_b[NR_NB_SC_PER_RB];
  fill_iq(iq_a, NR_NB_SC_PER_RB, 300);
  fill_iq(iq_b, NR_NB_SC_PER_RB, -100);

  dl_iq_stream_t streams[2] = {
      {.ant_id = 0, .beam_id = 0, .start_prb = 0, .num_prb = 1, .iq = iq_a},
      {.ant_id = 1, .beam_id = 0, .start_prb = 0, .num_prb = 1, .iq = iq_b},
  };

  uint32_t ant0_buf[N_SC];
  c16_t *txDataF[1] = {(c16_t *)ant0_buf};
  combine_dl_streams(txDataF, 1, N_SC, streams, 2, &cb, rotation);

  c16_t *ant0 = (c16_t *)ant0_buf;
  c16_t wa_rot = c16mulShift(cb.w[0][0][0], rotation, 15);
  c16_t wb_rot = c16mulShift(cb.w[0][0][1], rotation, 15);
  for (int i = 0; i < NR_NB_SC_PER_RB; i++) {
    c16_t term_a = c16mulShift(((c16_t *)iq_a)[i], wa_rot, 15);
    c16_t term_b = c16mulShift(((c16_t *)iq_b)[i], wb_rot, 15);
    EXPECT_EQ(ant0[i].r, (int16_t)(term_a.r + term_b.r));
    EXPECT_EQ(ant0[i].i, (int16_t)(term_a.i + term_b.i));
  }
}

// Out-of-range ant_id (>= nb_fh_streams) is dropped entirely; out-of-range beam_id falls back to
// beam 0 rather than indexing out of bounds.
TEST(oru_beamforming, codebook_out_of_range_fallbacks)
{
  oru_codebook_t cb = {0};
  cb.nb_fh_streams = 1;
  cb.nb_beams = 1;
  cb.w[0][0][0] = (c16_t){.r = 32767, .i = 0};
  c16_t rotation = {.r = 32767, .i = 0};

  uint32_t iq_dropped[NR_NB_SC_PER_RB], iq_fallback[NR_NB_SC_PER_RB];
  fill_iq(iq_dropped, NR_NB_SC_PER_RB, 500);
  fill_iq(iq_fallback, NR_NB_SC_PER_RB, 500);

  dl_iq_stream_t streams[2] = {
      {.ant_id = 5, .beam_id = 0, .start_prb = 0, .num_prb = 1, .iq = iq_dropped}, // ant_id out of range
      {.ant_id = 0, .beam_id = 99, .start_prb = 0, .num_prb = 1, .iq = iq_fallback}, // beam_id out of range -> beam 0
  };

  uint32_t ant0_buf[N_SC];
  c16_t *txDataF[1] = {(c16_t *)ant0_buf};
  combine_dl_streams(txDataF, 1, N_SC, streams, 2, &cb, rotation);

  c16_t *ant0 = (c16_t *)ant0_buf;
  c16_t w_rot = c16mulShift(cb.w[0][0][0], rotation, 15);
  for (int i = 0; i < NR_NB_SC_PER_RB; i++) {
    // Only the second stream (falling back to beam 0) should have contributed.
    c16_t expected = c16mulShift(((c16_t *)iq_fallback)[i], w_rot, 15);
    EXPECT_EQ(ant0[i].r, expected.r);
    EXPECT_EQ(ant0[i].i, expected.i);
  }
}

static c16_t conj16(c16_t w)
{
  return (c16_t){.r = w.r, .i = (int16_t)-w.i};
}

// UL Rx beamforming: per-antenna FFT output combined into one beam stream in the frequency
// domain, out[k] = w[0]*X0[k] + w[1]*X1[k], the same saturating multiply-accumulate as
// the DL codebook path. The inputs are FFT windows (what nr_symbol_fep_ul_shifted() produces per antenna).
TEST(oru_beamforming, ul_combine_two_antennas)
{
  oru_codebook_t cb = {0};
  cb.nb_fh_streams = 1;
  cb.nb_beams = 1;
  cb.w[0][0][0] = (c16_t){.r = 20000, .i = 5000};
  cb.w[0][1][0] = (c16_t){.r = -8000, .i = 15000};

  uint32_t buf0[N_SC], buf1[N_SC];
  fill_iq(buf0, N_SC, 100);
  fill_iq(buf1, N_SC, -50);
  const c16_t *fft[2] = {(c16_t *)buf0, (c16_t *)buf1};
  c16_t out[N_SC];
  combine_ul_beam_fd(fft, 2, 0, N_SC, &cb, 0, 0, out);

  for (int i = 0; i < N_SC; i++) {
    c16_t term0 = c16mulShift(((c16_t *)buf0)[i], cb.w[0][0][0], 15);
    c16_t term1 = c16mulShift(((c16_t *)buf1)[i], cb.w[0][1][0], 15);
    EXPECT_EQ(out[i].r, (int16_t)(term0.r + term1.r));
    EXPECT_EQ(out[i].i, (int16_t)(term0.i + term1.i));
  }
}

// mMIMO limits: the last fronthaul stream on every TXRU, in DL and UL. Only that stream has weights.
TEST(oru_beamforming, codebook_max_antennas_and_streams)
{
  const int nb_ant = ORU_CODEBOOK_MAX_NB_TX;
  const int stream = ORU_CODEBOOK_MAX_STREAMS - 1;
  static oru_codebook_t cb;
  memset(&cb, 0, sizeof(cb));
  cb.nb_fh_streams = ORU_CODEBOOK_MAX_STREAMS;
  cb.nb_beams = 1;
  for (int a = 0; a < nb_ant; a++)
    cb.w[0][a][stream] = (c16_t){.r = (int16_t)(1000 + 100 * a), .i = (int16_t)(-50 * a)};

  // DL: stream onto every TXRU with its weight
  uint32_t iq_buf[NR_NB_SC_PER_RB];
  fill_iq(iq_buf, NR_NB_SC_PER_RB, 200);
  dl_iq_stream_t streams[1] = {{.ant_id = (uint8_t)stream, .beam_id = 0, .start_prb = 0, .num_prb = 1, .iq = iq_buf}};
  static uint32_t ant_buf[ORU_CODEBOOK_MAX_NB_TX][N_SC];
  c16_t *txDataF[ORU_CODEBOOK_MAX_NB_TX];
  for (int a = 0; a < nb_ant; a++)
    txDataF[a] = (c16_t *)ant_buf[a];
  const c16_t rotation = {.r = 32767, .i = 0};
  combine_dl_streams(txDataF, nb_ant, N_SC, streams, 1, &cb, rotation);
  for (int a = 0; a < nb_ant; a++) {
    const c16_t w_rot = c16mulShift(cb.w[0][a][stream], rotation, 15);
    for (int i = 0; i < NR_NB_SC_PER_RB; i++) {
      const c16_t exp = c16mulShift(((c16_t *)iq_buf)[i], w_rot, 15);
      EXPECT_EQ(txDataF[a][i].r, exp.r) << "antenna " << a;
      EXPECT_EQ(txDataF[a][i].i, exp.i) << "antenna " << a;
    }
    assert_zero(txDataF[a] + NR_NB_SC_PER_RB, NR_NB_SC_PER_RB);
  }

  // UL: every antenna combined into the stream with its weight
  static uint32_t fft_buf[ORU_CODEBOOK_MAX_NB_TX][N_SC];
  const c16_t *fft[ORU_CODEBOOK_MAX_NB_TX];
  for (int a = 0; a < nb_ant; a++) {
    fill_iq(fft_buf[a], N_SC, (int16_t)(a + 1));
    fft[a] = (c16_t *)fft_buf[a];
  }
  c16_t out[N_SC];
  combine_ul_beam_fd(fft, nb_ant, 0, N_SC, &cb, 0, stream, out);
  for (int i = 0; i < N_SC; i++) {
    int r = 0, im = 0;
    for (int a = 0; a < nb_ant; a++) {
      const c16_t term = c16mulShift(fft[a][i], cb.w[0][a][stream], 15);
      r += term.r;
      im += term.i;
    }
    EXPECT_EQ(out[i].r, r);
    EXPECT_EQ(out[i].i, im);
  }
}

// Two beams from the same antennas: each gets its own weight vector, so the outputs differ
// even though the FFT input is identical (sub-band beam switching in UL is the same machinery
// at the job level - one beam per C-plane section).
TEST(oru_beamforming, ul_combine_two_beams)
{
  oru_codebook_t cb = {0};
  cb.nb_fh_streams = 1;
  cb.nb_beams = 2;
  cb.w[0][0][0] = (c16_t){.r = 32767, .i = 0};
  cb.w[1][0][0] = (c16_t){.r = 20000, .i = 10000};

  uint32_t buf[N_SC];
  fill_iq(buf, N_SC, 300);
  const c16_t *fft[1] = {(c16_t *)buf};

  c16_t out0[N_SC], out1[N_SC];
  combine_ul_beam_fd(fft, 1, 0, N_SC, &cb, 0, 0, out0);
  combine_ul_beam_fd(fft, 1, 0, N_SC, &cb, 1, 0, out1);

  for (int i = 0; i < N_SC; i++) {
    c16_t exp0 = c16mulShift(((c16_t *)buf)[i], cb.w[0][0][0], 15);
    c16_t exp1 = c16mulShift(((c16_t *)buf)[i], cb.w[1][0][0], 15);
    EXPECT_EQ(out0[i].r, exp0.r);
    EXPECT_EQ(out0[i].i, exp0.i);
    EXPECT_EQ(out1[i].r, exp1.r);
    EXPECT_EQ(out1[i].i, exp1.i);
  }
  EXPECT_NE(memcmp(out0, out1, N_SC * sizeof(c16_t)), 0);
}

// Stream index (the section's eaxc in codebook mode) out of range is dropped to silence; beam_id
// out of range falls back to beam 0, mirroring the DL behavior.
TEST(oru_beamforming, ul_combine_fallbacks)
{
  oru_codebook_t cb = {0};
  cb.nb_fh_streams = 1;
  cb.nb_beams = 2;
  cb.w[0][0][0] = (c16_t){.r = 32767, .i = 0};
  cb.w[1][0][0] = (c16_t){.r = 20000, .i = 10000};

  uint32_t buf[N_SC];
  fill_iq(buf, N_SC, 300);
  const c16_t *fft[1] = {(c16_t *)buf};

  c16_t out_zero[N_SC];
  combine_ul_beam_fd(fft, 1, 0, N_SC, &cb, 0, 5, out_zero); // stream out of range
  assert_zero(out_zero, N_SC);

  c16_t out_beam[N_SC];
  combine_ul_beam_fd(fft, 1, 0, N_SC, &cb, 99, 0, out_beam); // beam out of range
  for (int i = 0; i < N_SC; i++) {
    c16_t expected = c16mulShift(((c16_t *)buf)[i], cb.w[0][0][0], 15);
    EXPECT_EQ(out_beam[i].r, expected.r);
    EXPECT_EQ(out_beam[i].i, expected.i);
  }
}

// Beam direction, not just arithmetic: DL beam 1 reaches a UE with channel h when w1 is
// proportional to conj(h), and the UL channel is the same h, so X_a = conj(w1[a]) * s. Combining
// with beam 1 must recover s at full array gain, and the orthogonal beam 2 must null it.
// (Combining with w^H instead of w swaps the two: beam 1 would null the UE it serves.)
TEST(oru_beamforming, ul_combine_steers_to_dl_beam_direction)
{
  const int16_t a = 23170; // 1/sqrt(2): unit-norm 2-element beams
  oru_codebook_t cb = {0};
  cb.nb_fh_streams = 1;
  cb.nb_beams = 2;
  cb.w[0][0][0] = (c16_t){.r = a, .i = 0};
  cb.w[0][1][0] = (c16_t){.r = 0, .i = a}; // beam 0: [1, j] / sqrt(2)
  cb.w[1][0][0] = (c16_t){.r = a, .i = 0};
  cb.w[1][1][0] = (c16_t){.r = 0, .i = (int16_t)-a}; // beam 1: [1, -j] / sqrt(2), orthogonal

  const c16_t sig = {.r = 12000, .i = -7000};
  c16_t x0[N_SC], x1[N_SC];
  for (int i = 0; i < N_SC; i++) {
    x0[i] = c16mulShift(sig, conj16(cb.w[0][0][0]), 15);
    x1[i] = c16mulShift(sig, conj16(cb.w[0][1][0]), 15);
  }
  const c16_t *fft[2] = {x0, x1};

  c16_t in_beam[N_SC], other_beam[N_SC];
  combine_ul_beam_fd(fft, 2, 0, N_SC, &cb, 0, 0, in_beam);
  combine_ul_beam_fd(fft, 2, 0, N_SC, &cb, 1, 0, other_beam);
  for (int i = 0; i < N_SC; i++) {
    EXPECT_NEAR(in_beam[i].r, sig.r, 4);
    EXPECT_NEAR(in_beam[i].i, sig.i, 4);
    EXPECT_NEAR(other_beam[i].r, 0, 4);
    EXPECT_NEAR(other_beam[i].i, 0, 4);
  }
}

// Only bins [k0, k0 + nk) are written: the caller combines just the PRBs a job sends.
TEST(oru_beamforming, ul_combine_bin_range_only)
{
  oru_codebook_t cb = {0};
  cb.nb_fh_streams = 1;
  cb.nb_beams = 1;
  cb.w[0][0][0] = (c16_t){.r = 20000, .i = 5000};

  uint32_t buf[N_SC];
  fill_iq(buf, N_SC, 300);
  const c16_t *fft[1] = {(c16_t *)buf};
  const c16_t sentinel = {.r = 1234, .i = -4321};
  c16_t out[N_SC];
  for (int i = 0; i < N_SC; i++) {
    out[i] = sentinel;
  }
  const int k0 = 6, nk = 10;
  combine_ul_beam_fd(fft, 1, k0, nk, &cb, 0, 0, out);
  for (int i = 0; i < N_SC; i++) {
    c16_t expected = i >= k0 && i < k0 + nk ? c16mulShift(((c16_t *)buf)[i], cb.w[0][0][0], 15) : sentinel;
    EXPECT_EQ(out[i].r, expected.r) << i;
    EXPECT_EQ(out[i].i, expected.i) << i;
  }
}

// In the fftshifted layout a PRB range is the REs [start * 12, end * 12): every RE of the range equals
// the full-window combine at the same index, every other entry is untouched. Odd and even PRB counts,
// ranges on either side of DC and straddling it, and a range clamped at the band edge.
TEST(oru_beamforming, ul_combine_prbs_matches_full_window)
{
  oru_codebook_t cb = {0};
  cb.nb_fh_streams = 1;
  cb.nb_beams = 1;
  cb.w[0][0][0] = (c16_t){.r = 20000, .i = 5000};
  cb.w[0][1][0] = (c16_t){.r = -8000, .i = 15000};
  const c16_t sentinel = {.r = 1234, .i = -4321};
  const struct {
    int fft_size, n_rb, start, num;
  } cases[] = {{1024, 51, 0, 51}, {1024, 51, 3, 10}, {1024, 51, 30, 12}, {1024, 51, 20, 15},
               {2048, 106, 0, 106}, {2048, 106, 50, 6}, {2048, 106, 100, 20}, {4096, 273, 131, 17}};
  for (const auto &c : cases) {
    std::vector<c16_t> x0(c.fft_size), x1(c.fft_size), full(c.fft_size), out(c.fft_size, sentinel);
    for (int k = 0; k < c.fft_size; k++) {
      x0[k] = (c16_t){.r = (int16_t)(k * 7 % 3000), .i = (int16_t)(-k * 3 % 2000)};
      x1[k] = (c16_t){.r = (int16_t)(-k * 5 % 2500), .i = (int16_t)(k * 11 % 1500)};
    }
    const c16_t *fft[2] = {x0.data(), x1.data()};
    combine_ul_beam_fd(fft, 2, 0, c.fft_size, &cb, 0, 0, full.data());
    const int nbins = c.n_rb * NR_NB_SC_PER_RB;
    combine_ul_beam_prbs(fft, 2, nbins, c.start, c.num, &cb, 0, 0, out.data());

    std::vector<bool> in_range(c.fft_size, false);
    const int end = std::min(c.start + c.num, c.n_rb) * NR_NB_SC_PER_RB;
    for (int re = c.start * NR_NB_SC_PER_RB; re < end; re++) {
      in_range[re] = true;
    }
    for (int k = 0; k < c.fft_size; k++) {
      const c16_t expected = in_range[k] ? full[k] : sentinel;
      ASSERT_EQ(out[k].r, expected.r) << "fft " << c.fft_size << " rb " << c.n_rb << " start " << c.start << " bin " << k;
      ASSERT_EQ(out[k].i, expected.i) << "fft " << c.fft_size << " rb " << c.n_rb << " start " << c.start << " bin " << k;
    }
  }
}

// Dynamic SE 1: two streams superposed onto 4 TXRUs even when nb_fh_streams == 0, with rotation folded.
TEST(oru_beamforming, dynamic_ext1_dl_two_streams_superposition)
{
  oru_codebook_t cb = {0}; // nb_fh_streams == 0 (pure dynamic BFW)
  c16_t rotation = {.r = 23170, .i = 23170};

  c16_t w0[4] = {{20000, 1000}, {-10000, 12000}, {5000, -15000}, {16000, 0}};
  c16_t w1[4] = {{-8000, 9000}, {14000, -6000}, {0, 18000}, {-12000, -4000}};
  oru_bfw_block_t bfw0 = {.refs = 1, .kind = ORU_BFW_EXT1, .num_weights = 4, .num_bundles = 1, .weights = w0};
  oru_bfw_block_t bfw1 = {.refs = 1, .kind = ORU_BFW_EXT1, .num_weights = 4, .num_bundles = 1, .weights = w1};

  uint32_t iq0[NR_NB_SC_PER_RB], iq1[NR_NB_SC_PER_RB];
  fill_iq(iq0, NR_NB_SC_PER_RB, 100);
  fill_iq(iq1, NR_NB_SC_PER_RB, -70);

  dl_iq_stream_t streams[2] = {
      {.ant_id = 0, .beam_id = 0, .start_prb = 0, .num_prb = 1, .iq = iq0, .bfw = &bfw0},
      {.ant_id = 1, .beam_id = 0, .start_prb = 0, .num_prb = 1, .iq = iq1, .bfw = &bfw1},
  };

  c16_t tx[4][N_SC];
  c16_t *tx_ptr[4] = {tx[0], tx[1], tx[2], tx[3]};
  combine_dl_streams(tx_ptr, 4, N_SC, streams, 2, &cb, rotation);

  for (int a = 0; a < 4; a++) {
    c16_t wr0 = c16mulShiftSat(w0[a], rotation, 15);
    c16_t wr1 = c16mulShiftSat(w1[a], rotation, 15);
    for (int i = 0; i < NR_NB_SC_PER_RB; i++) {
      c16_t p0 = c16mulShift(((c16_t *)iq0)[i], wr0, 15);
      c16_t p1 = c16mulShift(((c16_t *)iq1)[i], wr1, 15);
      EXPECT_NEAR(tx[a][i].r, p0.r + p1.r, 2) << "ant " << a << " re " << i;
      EXPECT_NEAR(tx[a][i].i, p0.i + p1.i, 2) << "ant " << a << " re " << i;
    }
    assert_zero(tx[a] + NR_NB_SC_PER_RB, NR_NB_SC_PER_RB);
  }
}

// Dynamic SE 11: 3 bundles (num_bund_prb=2, bundle_offset=1, section_start_prb=1) split across two
// U-Plane fragments (PRB 1..2 and PRB 3..4). PRB 1 -> bundle 0, PRBs 2..3 -> bundle 1, PRB 4 -> bundle 2.
TEST(oru_beamforming, dynamic_ext11_dl_bundled_and_fragmented)
{
  constexpr int n_rb = 6;
  constexpr int n_sc = n_rb * NR_NB_SC_PER_RB;
  oru_codebook_t cb = {0};
  c16_t rotation = {.r = 32767, .i = 0};

  c16_t w[3 * 2] = {
      {24000, 0}, {0, 16000},      // bundle 0
      {-16000, 8000}, {12000, 0},  // bundle 1
      {0, -20000}, {-10000, 10000} // bundle 2
  };
  oru_bfw_block_t bfw = {
      .refs = 1,
      .kind = ORU_BFW_EXT11,
      .num_weights = 2,
      .bundle_offset = 1,
      .num_bund_prb = 2,
      .section_start_prb = 1,
      .num_bundles = 3,
      .weights = w,
  };

  uint32_t frag0_iq[2 * NR_NB_SC_PER_RB], frag1_iq[2 * NR_NB_SC_PER_RB];
  fill_iq(frag0_iq, 2 * NR_NB_SC_PER_RB, 150);
  fill_iq(frag1_iq, 2 * NR_NB_SC_PER_RB, -120);

  dl_iq_stream_t streams[2] = {
      {.ant_id = 0, .beam_id = 0, .start_prb = 1, .num_prb = 2, .iq = frag0_iq, .bfw = &bfw},
      {.ant_id = 0, .beam_id = 0, .start_prb = 3, .num_prb = 2, .iq = frag1_iq, .bfw = &bfw},
  };

  c16_t tx[2][n_sc];
  c16_t *tx_ptr[2] = {tx[0], tx[1]};
  combine_dl_streams(tx_ptr, 2, n_sc, streams, 2, &cb, rotation);

  const int expected_bundle[4] = {0, 1, 1, 2}; // for PRBs 1, 2, 3, 4
  for (int a = 0; a < 2; a++) {
    assert_zero(tx[a], NR_NB_SC_PER_RB); // PRB 0 untouched
    assert_zero(tx[a] + 5 * NR_NB_SC_PER_RB, NR_NB_SC_PER_RB); // PRB 5 untouched
    for (int rel_p = 0; rel_p < 4; rel_p++) {
      const int prb = 1 + rel_p;
      const int b = expected_bundle[rel_p];
      const c16_t *src = (rel_p < 2) ? ((c16_t *)frag0_iq + rel_p * NR_NB_SC_PER_RB)
                                     : ((c16_t *)frag1_iq + (rel_p - 2) * NR_NB_SC_PER_RB);
      c16_t wr = c16mulShiftSat(w[b * 2 + a], rotation, 15);
      for (int i = 0; i < NR_NB_SC_PER_RB; i++) {
        c16_t exp = c16mulShift(src[i], wr, 15);
        EXPECT_NEAR(tx[a][prb * NR_NB_SC_PER_RB + i].r, exp.r, rotate_q15_tolerance) << "ant " << a << " prb " << prb;
        EXPECT_NEAR(tx[a][prb * NR_NB_SC_PER_RB + i].i, exp.i, rotate_q15_tolerance) << "ant " << a << " prb " << prb;
      }
    }
  }
}

// Dynamic UL SE 1 (FD) and SE 11 (per-bundle PRBs) combine across 2 RX antennas.
TEST(oru_beamforming, dynamic_ul_ext1_and_ext11)
{
  constexpr int n_rb = 4;
  constexpr int n_sc = n_rb * NR_NB_SC_PER_RB;
  c16_t rx0[n_sc], rx1[n_sc], out_fd[n_sc], out_prb[n_sc];
  fill_iq((uint32_t *)rx0, n_sc, 200);
  fill_iq((uint32_t *)rx1, n_sc, -150);
  const c16_t *fft[2] = {rx0, rx1};

  c16_t w_ext1[2] = {{20000, 4000}, {-12000, 10000}};
  oru_bfw_block_t bfw1 = {.refs = 1, .kind = ORU_BFW_EXT1, .num_weights = 2, .num_bundles = 1, .weights = w_ext1};
  combine_ul_dynamic_fd(fft, 2, 0, n_sc, &bfw1, out_fd);
  for (int k = 0; k < n_sc; k++) {
    c16_t e0 = c16mulShift(rx0[k], w_ext1[0], 15);
    c16_t e1 = c16mulShift(rx1[k], w_ext1[1], 15);
    EXPECT_NEAR(out_fd[k].r, e0.r + e1.r, 2);
    EXPECT_NEAR(out_fd[k].i, e0.i + e1.i, 2);
  }

  c16_t w_ext11[3 * 2] = {
      {18000, 0}, {0, 14000},      // bundle 0: PRB 0
      {-10000, 6000}, {12000, 0},  // bundle 1: PRB 1..2
      {0, -16000}, {-8000, 8000},  // bundle 2: PRB 3
  };
  oru_bfw_block_t bfw11 = {
      .refs = 1,
      .kind = ORU_BFW_EXT11,
      .num_weights = 2,
      .bundle_offset = 1,
      .num_bund_prb = 2,
      .section_start_prb = 0,
      .num_bundles = 3,
      .weights = w_ext11,
  };
  combine_ul_dynamic_prbs(fft, 2, n_sc, 0, n_rb, &bfw11, out_prb);
  const int exp_b[4] = {0, 1, 1, 2};
  for (int p = 0; p < n_rb; p++) {
    const c16_t *wb = &w_ext11[exp_b[p] * 2];
    for (int i = 0; i < NR_NB_SC_PER_RB; i++) {
      const int k = p * NR_NB_SC_PER_RB + i;
      c16_t e0 = c16mulShift(rx0[k], wb[0], 15);
      c16_t e1 = c16mulShift(rx1[k], wb[1], 15);
      EXPECT_NEAR(out_prb[k].r, e0.r + e1.r, 2) << "prb " << p << " re " << i;
      EXPECT_NEAR(out_prb[k].i, e0.i + e1.i, 2) << "prb " << p << " re " << i;
    }
  }
}

int main(int argc, char **argv)
{
  logInit();
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
