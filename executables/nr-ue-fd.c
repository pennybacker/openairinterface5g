/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*
 * UE instances with frequency-domain I/O (FD-UE). Each instance runs its
 * own thread, like UE_thread() in nr-ue.c, as one client of a UE Low-PHY port
 * (executables/ue_low_phy/port.h): it reads demodulated DL symbols from the port's
 * shared ring and posts UL symbols/PRACH to its own TX ring. The Low-PHY device
 * serving the port owns the radio, FFT/IFFT, timing and the summing of every
 * client's UL.
 *
 * Each instance's interface device (PHY_VARS_NR_UE.fd_ifdevice) bypasses FFT/IFFT:
 * nr_slot_fep() reads symbols from the ring, phy_procedures_nrUE_TX() and
 * generate_nr_prach() write frequency-domain data instead of modulating.
 */

#define _GNU_SOURCE
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "PHY/defs_nr_UE.h"
#include "PHY/INIT/nr_phy_init.h"
#include "PHY/NR_UE_TRANSPORT/nr_transport_proto_ue.h"
#include "SCHED_NR_UE/defs.h"
#include "LAYER2/NR_MAC_UE/mac_proto.h"
#include "NR_UE_PHY_INTERFACE/NR_IF_Module.h"
#include "RRC/NR_UE/rrc_proto.h"
#include "RRC/NR_UE/L2_interface_ue.h"
#include "nr_phy_common.h"
#include "executables/nr-uesoftmodem.h"
#include "executables/softmodem-common.h"
#include "executables/nr-ue-ru.h"
#include "executables/nr-ue-fd.h"
#include "executables/ue_low_phy/device.h"
#include "common/utils/LOG/log.h"
#include "common/utils/actor/actor.h"
#include "common/utils/barrier/barrier.h"
#include "common/utils/threadPool/notified_fifo.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include "openair1/PHY/oai_oru_fd_shm.h"
#include "common/utils/time_manager/time_manager.h"
#include "common/utils/system.h"
#include "common/utils/threadPool/pthread_utils.h"

/* Non-static functions from nr-ue.c. */
extern void UE_dl_processing(void *arg);
extern void nr_ue_dequeue_rrc_to_mac_msgs(PHY_VARS_NR_UE *UE);
extern int UE_dl_preprocessing(PHY_VARS_NR_UE *UE,
                               const UE_nr_rxtx_proc_t *proc,
                               int *tx_wait_for_dlsch,
                               nr_phy_data_t *phy_data,
                               bool *stats_printed,
                               bool *sl_stats_printed);
extern void *nrL1_UE_stats_thread(void *param);
extern int nr_ue_slot_select(const fapi_nr_config_request_t *cfg, int nr_slot);
extern int determine_N_TA_offset(PHY_VARS_NR_UE *ue);
extern void processSlotTX(void *arg);
extern void start_process_slot_tx(void *arg);
extern void init_ue_actors(Actor_t *sync_actor, Actor_t *dl_actors, Actor_t *ul_actors);

// Per-TX-slot facts for the slot record, indexed slot % window: the TA is set when
// the slot is scheduled, the rest while its UL actor processes it. As deep as the
// TX barrier chain, the furthest the TX pipeline can lag.
#define FD_SLOT_WINDOW NUM_PROCESS_SLOT_TX_BARRIERS
// TX lag (scheduled - completed slots) at which the instance gives its pending TX
// slots up: the Low-PHY waits for every member, so while another member stalls,
// this one's TX backs up, and the barrier chain only holds NUM_PROCESS_SLOT_TX_BARRIERS.
#define FD_MAX_TX_LAG (NUM_PROCESS_SLOT_TX_BARRIERS / 4)
_Static_assert(MAX_FRAME_NUMBER % FD_SLOT_WINDOW == 0, "PRACH slots are found by SFN and slot");

typedef struct {
  PHY_VARS_NR_UE *UE;
  nr_ue_fd_ifdevice_t dev;
  ue_low_phy_client_t client;
  Actor_t *dl_actors;
  Actor_t *ul_actors;
  uint32_t ta[FD_SLOT_WINDOW];
  uint32_t used[FD_SLOT_WINDOW];
  int prach[FD_SLOT_WINDOW];
  uint64_t prach_abs_slot[FD_SLOT_WINDOW]; // TX slot of a PRACH being generated (set by write_slot before generating it)
  uint64_t declared[FD_SLOT_WINDOW]; // TX slot + 1 when its (empty) record was posted when scheduling it
  uint64_t last_tx_slot; // last TX slot scheduled (its UL job created)
  ue_low_phy_progress_t tx_completed; // highest TX slot completed (or given up)
  ue_low_phy_progress_t tx_jobs; // UL jobs finished, to tell when the TX chain has stopped
  uint64_t rrc_next_frame; // next frame to tick RRC with: absolute frame in sync, radio frame out of sync
} fd_ue_t;

// The Low-PHY every instance is a client of.
static ue_low_phy_device_t *fd_device;

// The IQ-sample time source follows the radio, once for all instances.
static pthread_mutex_t fd_time_mutex = PTHREAD_MUTEX_INITIALIZER;
static int64_t fd_time_ticked;

static void fd_tick_time(const NR_DL_FRAME_PARMS *fp)
{
  mutexlock(fd_time_mutex);
  const int64_t now = ue_low_phy_device_rx_time(fd_device);
  if (now > fd_time_ticked) {
    time_manager_iq_samples(now - fd_time_ticked, fp->samples_per_subframe * 1000);
    fd_time_ticked = now;
  }
  mutexunlock(fd_time_mutex);
}

// RRC timers advance one tick per frame up to (excluding) frame, also over frames
// skipped or spent out of sync (out_of_sync_rrc_timer_tick() in nr-ue.c).
static void fd_tick_rrc(fd_ue_t *f, uint64_t frame)
{
  for (; f->rrc_next_frame < frame; f->rrc_next_frame++)
    nr_ue_rrc_timer_trigger(f->UE->Mod_id, f->rrc_next_frame / MAX_FRAME_NUMBER, f->rrc_next_frame % MAX_FRAME_NUMBER, 0);
}

static uint64_t fd_radio_frame(const NR_DL_FRAME_PARMS *fp)
{
  return ue_low_phy_device_rx_time(fd_device) / fp->samples_per_frame;
}

static uint64_t abs_slot_of(const NR_DL_FRAME_PARMS *fp, int hfn, int frame, int slot)
{
  return ((uint64_t)hfn * MAX_FRAME_NUMBER + frame) * fp->slots_per_frame + slot;
}

static bool fd_read_symbol(nr_ue_fd_ifdevice_t *dev, int frame, int slot, int symbol, c16_t *const *dst)
{
  fd_ue_t *f = dev->priv;
  const NR_DL_FRAME_PARMS *fp = &f->UE->frame_parms;
  // The PHY knows the SFN only (abs_frame % 1024 == SFN): the slot is the newest published
  // one with this SFN and slot. A DL actor never lags a whole SFN cycle.
  const uint64_t period = (uint64_t)MAX_FRAME_NUMBER * fp->slots_per_frame;
  const uint64_t newest = ue_low_phy_client_next_published_slot(&f->client) - 1;
  const uint64_t lag = (newest % period + period - ((uint64_t)frame * fp->slots_per_frame + slot)) % period;
  const uint64_t abs_slot = newest - lag;
  if (!ue_low_phy_client_rx_symbol(&f->client, abs_slot * fp->symbols_per_slot + symbol, dst, fp->nb_antennas_rx)) {
    LOG_W(NR_PHY, "[fd-ue] UE %d: symbol %d of %d.%d left the RX ring before it was read\n", f->UE->Mod_id, symbol, frame, slot);
    return false;
  }
  return true;
}

static void fd_write_prach(nr_ue_fd_ifdevice_t *dev,
                           int frame,
                           int slot,
                           const c16_t *prachF,
                           int dftlen,
                           int Ncp,
                           int prach_start,
                           int repetitions)
{
  fd_ue_t *f = dev->priv;
  // UL jobs of consecutive slots run concurrently: find this one's slot by frame and
  // slot (FD_SLOT_WINDOW divides the slots of an SFN cycle).
  const uint64_t abs_slot = f->prach_abs_slot[((uint64_t)frame * f->UE->frame_parms.slots_per_frame + slot) % FD_SLOT_WINDOW];
  const int entry = ue_low_phy_client_tx_prach(&f->client, abs_slot, prach_start, Ncp, dftlen, repetitions, prachF);
  if (entry < 0)
    LOG_E(NR_PHY, "[fd-ue] UE %d: no free PRACH entry for %d.%d\n", f->UE->Mod_id, frame, slot);
  f->prach[abs_slot % FD_SLOT_WINDOW] = entry;
}

static void
fd_write_slot(nr_ue_fd_ifdevice_t *dev, int hfn, int frame, int slot, int nb_ant_tx, c16_t **txdataF, const bool *was_symbol_used)
{
  fd_ue_t *f = dev->priv;
  const NR_DL_FRAME_PARMS *fp = &f->UE->frame_parms;
  const uint64_t abs_slot = abs_slot_of(fp, hfn, frame, slot);
  // The PHY writes this slot's PRACH next, if any.
  f->prach_abs_slot[abs_slot % FD_SLOT_WINDOW] = abs_slot;
  uint32_t used = 0;
  for (int sym = 0; sym < fp->symbols_per_slot; sym++) {
    if (!was_symbol_used[sym])
      continue;
    c16_t *data[nb_ant_tx];
    for (int a = 0; a < nb_ant_tx; a++)
      data[a] = &txdataF[a][sym * fp->ofdm_symbol_size];
    ue_low_phy_client_tx_symbol(&f->client, abs_slot * fp->symbols_per_slot + sym, data, nb_ant_tx);
    used |= 1u << sym;
  }
  f->used[abs_slot % FD_SLOT_WINDOW] = used;
}

// UL actor job: the regular TX slot processing, then the slot record. The Low-PHY
// transmits a slot only once every member has recorded it.
static void fd_process_slot_tx(void *arg)
{
  nr_rxtx_thread_data_t *d = arg;
  fd_ue_t *f = d->UE->fd_ifdevice->priv;
  const uint64_t abs_slot = abs_slot_of(&d->UE->frame_parms, d->proc.hfn_tx, d->proc.frame_tx, d->proc.nr_slot_tx);
  const int w = abs_slot % FD_SLOT_WINDOW;
  f->used[w] = 0;
  f->prach[w] = -1;
  processSlotTX(arg);
  if (f->declared[w] != abs_slot + 1)
    ue_low_phy_client_slot_done(&f->client, abs_slot, f->used[w], f->prach[w], f->ta[w]);
  ue_low_phy_progress_raise(&f->tx_completed, abs_slot);
  ue_low_phy_progress_add(&f->tx_jobs, 1);
}

static void fd_flush(fd_ue_t *f)
{
  for (int i = 0; i < get_nrUE_params()->num_dl_actors; i++)
    flush_actor(f->dl_actors + i);
  for (int i = 0; i < get_nrUE_params()->num_ul_actors; i++)
    flush_actor(f->ul_actors + i);
}

// Gives up every scheduled TX slot and restarts the TX chain: the slots are declared
// empty first, so UL actors waiting for room in the port return, then flushed.
static void fd_restart_tx(fd_ue_t *f, int tx_wait_for_dlsch[NR_MAX_SLOTS_PER_FRAME], enum stream_status_e *stream_status)
{
  PHY_VARS_NR_UE *UE = f->UE;
  ue_low_phy_client_drop_through(&f->client, f->last_tx_slot);
  fd_flush(f);
  // A TX job starts the next one through its barrier while running, possibly behind
  // a flush: flush the UL actors until a whole round runs no job, so the chain has
  // stopped before its barriers are reset.
  for (uint64_t before = ue_low_phy_progress_get(&f->tx_jobs);; before = ue_low_phy_progress_get(&f->tx_jobs)) {
    for (int i = 0; i < get_nrUE_params()->num_ul_actors; i++)
      flush_actor(f->ul_actors + i);
    if (ue_low_phy_progress_get(&f->tx_jobs) == before)
      break;
  }
  for (int i = 0; i < NUM_PROCESS_SLOT_TX_BARRIERS; i++)
    dynamic_barrier_reset(&UE->process_slot_tx_barriers[i]);
  memset(tx_wait_for_dlsch, 0, NR_MAX_SLOTS_PER_FRAME * sizeof(int));
  *stream_status = STREAM_STATUS_UNSYNC;
  ue_low_phy_progress_raise(&f->tx_completed, f->last_tx_slot);
}

// Rewrites the SFN carried by a PBCH payload (inverse of nr_ue_decode_mib()):
// 6 MSBs after the BCCH-BCH message-type bit, 4 LSBs bit-reversed in the extra bits.
static void fd_set_mib_sfn(fapiPbch_t *pbch, int sfn)
{
  pbch->decoded_output[0] = (pbch->decoded_output[0] & ~0x7e) | (((sfn >> 4) & 0x3f) << 1);
  pbch->xtra_byte &= ~0xf;
  for (int i = 0; i < 4; i++)
    pbch->xtra_byte |= ((sfn >> (3 - i)) & 1) << i;
}

// Hands the anchored cell's MIB to the MAC, as a monolithic initial sync does. The
// MIB was decoded when the Low-PHY anchored, maybe long before this instance
// joined: its SFN is moved to the frame this instance starts with.
static void fd_apply_cell(PHY_VARS_NR_UE *UE, const ue_low_phy_cell_t *cell, uint64_t first_slot)
{
  NR_DL_FRAME_PARMS *fp = &UE->frame_parms;
  // nr_fill_rx_indication()'s SSB case reads these from frame_parms.
  fp->Nid_cell = cell->pci;
  fp->ssb_start_subcarrier = cell->ssb_start_subcarrier;
  fp->half_frame_bit = cell->half_frame_bit;
  fp->ssb_index = cell->ssb_index;
  UE->symbol_offset = cell->symbol_offset;
  UE->is_synchronized = 1;

  fapiPbch_t pbch = {.xtra_byte = cell->mib_xtra};
  memcpy(pbch.decoded_output, cell->mib, sizeof(cell->mib));
  const int sfn = (first_slot / fp->slots_per_frame) % MAX_FRAME_NUMBER;
  fd_set_mib_sfn(&pbch, sfn);
  UE_nr_rxtx_proc_t proc = {0};
  fapi_nr_rx_indication_t rx_ind = {0};
  nr_downlink_indication_t dl_indication = {.module_id = UE->Mod_id, .cc_id = UE->CC_id, .rx_ind = &rx_ind};
  nr_fill_rx_indication(&rx_ind, FAPI_NR_RX_PDU_TYPE_SSB, UE, 0, 0, NULL, &proc, &pbch);
  if (UE->if_inst && UE->if_inst->dl_indication)
    UE->if_inst->dl_indication(&dl_indication);

  NR_UE_MAC_INST_t *mac = get_mac_inst(UE->Mod_id);
  notifiedFIFO_elt_t *elt = pullNotifiedFIFO(&mac->input_nf);
  AssertFatal(elt, "[fd-ue] FIFO error waiting for the MIB (UE %d)\n", UE->Mod_id);
  process_msg_rcc_to_mac(NotifiedFifoData(elt), UE->Mod_id);
  delNotifiedFIFO_elt(elt);
  AssertFatal(mac->mib_frame == sfn,
              "[fd-ue] UE %d: MAC decoded SFN %d from a MIB carrying SFN %d\n",
              UE->Mod_id,
              mac->mib_frame,
              sfn);
  LOG_A(NR_PHY, "[fd-ue] UE %d synchronized: PCI %u, SFN %d\n", UE->Mod_id, cell->pci, mac->mib_frame);
}

static void *UE_fd_thread(void *arg)
{
  fd_ue_t *f = arg;
  PHY_VARS_NR_UE *UE = f->UE;
  ue_low_phy_client_t *c = &f->client;
  NR_DL_FRAME_PARMS *fp = &UE->frame_parms;
  const int nb_slot_frame = fp->slots_per_frame;
  const int rx2tx = get_nrUE_params()->ue_capability_rx2tx;

  InitSinLUT();
  for (int i = 0; i < NUM_PROCESS_SLOT_TX_BARRIERS; i++)
    dynamic_barrier_init(&UE->process_slot_tx_barriers[i]);
  UE->max_pos_acc = get_nrUE_params()->time_sync_I
                        ? get_nrUE_params()->ntn_init_time_drift * 1e-6 * fp->samples_per_frame / get_nrUE_params()->time_sync_I
                        : 0;
  UE->is_synchronized = 0;

  enum stream_status_e stream_status = STREAM_STATUS_UNSYNC;
  int tx_wait_for_dlsch[NR_MAX_SLOTS_PER_FRAME] = {0};
  bool stats_printed = false;
  int shiftForNextFrame = 0;
  uint32_t ta_samples = UINT32_MAX;
  uint32_t sync_req = 0;
  uint64_t next_slot = 0;
  f->rrc_next_frame = fd_radio_frame(fp);

  while (!oai_exit) {
    if (!UE->is_synchronized) {
      // As UE_thread: RRC may act while out of sync (T304 expiry, re-establishment).
      nr_ue_dequeue_rrc_to_mac_msgs(UE);
      // The Low-PHY keeps its anchor, so a request raised meanwhile only retargets.
      if (UE->synch_request.received_synch_request == 1) {
        UE->target_Nid_cell = UE->synch_request.synch_req.target_Nid_cell;
        UE->synch_request.received_synch_request = 0;
      }
      if (!sync_req)
        sync_req = ue_low_phy_client_request_sync(c, UE->target_Nid_cell, get_nrUE_params()->ue_fd_sync_timeout_ms);
      ue_low_phy_cell_t cell;
      // Short waits: time and RRC timers are ticked between them.
      const int rc = ue_low_phy_client_sync_result(c, sync_req, &cell, 10000);
      fd_tick_time(fp);
      if (rc <= 0)
        fd_tick_rrc(f, fd_radio_frame(fp));
      if (rc == 0)
        continue;
      sync_req = 0;
      if (rc < 0)
        continue; // the next pass asks for a fresh search
      // Start at the newest slot: whatever is older was received while searching.
      next_slot = ue_low_phy_client_next_published_slot(c);
      if (next_slot < cell.first_slot)
        next_slot = cell.first_slot;
      fd_apply_cell(UE, &cell, next_slot);
      f->rrc_next_frame = next_slot / nb_slot_frame;
      stream_status = STREAM_STATUS_UNSYNC;
      memset(tx_wait_for_dlsch, 0, sizeof(tx_wait_for_dlsch));
      for (int i = 0; i < NUM_PROCESS_SLOT_TX_BARRIERS; i++)
        dynamic_barrier_reset(&UE->process_slot_tx_barriers[i]);
      ta_samples = UINT32_MAX;
      // As after a monolithic sync: the TA of a previous connection does not apply.
      UE->timing_advance = 0;
      UE->N_TA_offset = determine_N_TA_offset(UE);
      f->last_tx_slot = next_slot + rx2tx - 1;
      ue_low_phy_progress_raise(&f->tx_completed, f->last_tx_slot);
      if (!ue_low_phy_client_join(c, next_slot + rx2tx, UE->N_TA_offset + UE->timing_advance + UE->timing_advance_ntn))
        LOG_E(NR_PHY, "[fd-ue] UE %d: could not join the Low-PHY uplink\n", UE->Mod_id);
      continue;
    }

    // MAC-triggered re-sync (handover, re-establishment).
    if (UE->synch_request.received_synch_request == 1) {
      UE->target_Nid_cell = UE->synch_request.synch_req.target_Nid_cell;
      const fapi_nr_config_request_t *cfg = &UE->nrUE_config;
      fp->ssb_start_subcarrier = nr_get_ssb_start_sc(fp->numerology_index,
                                                     cfg->ssb_table.ssb_offset_point_a,
                                                     cfg->ssb_table.ssb_subcarrier_offset,
                                                     fp->freq_range);
      // Every scheduled TX slot is either recorded by now or given up: leaving after
      // the last one is exact.
      fd_restart_tx(f, tx_wait_for_dlsch, &stream_status);
      if (!ue_low_phy_client_leave(c, f->last_tx_slot, 1000000))
        LOG_E(NR_PHY, "[fd-ue] UE %d: Low-PHY did not confirm leaving\n", UE->Mod_id);
      clean_UE_harq(UE);
      UE->is_synchronized = 0;
      f->rrc_next_frame = fd_radio_frame(fp);
      UE->synch_request.received_synch_request = 0;
      continue;
    }

    const int wait = ue_low_phy_client_wait_slot(c, next_slot, 100000);
    if (wait == 1)
      continue;
    if (wait == -2)
      break; // the Low-PHY stopped
    if (wait < 0) {
      // Fell more than the ring behind: restart the slot stream at the newest slot,
      // like a resync, so the TX barrier chain starts over instead of waiting for
      // slots that will never be processed. Still a member: the TX slots skipped
      // (or dropped with the barriers) are declared empty.
      const uint64_t newest = ue_low_phy_client_next_published_slot(c) - 1;
      LOG_W(NR_PHY, "[fd-ue] UE %d: slot %lu left the ring, skipping %lu slots\n", UE->Mod_id, next_slot, newest - next_slot);
      fd_restart_tx(f, tx_wait_for_dlsch, &stream_status);
      next_slot = newest;
      f->last_tx_slot = next_slot + rx2tx - 1;
      ue_low_phy_client_skip_through(c, f->last_tx_slot);
      ue_low_phy_progress_raise(&f->tx_completed, f->last_tx_slot);
      continue;
    }
    fd_tick_time(fp);

    // Another member stalling the Low-PHY backs this instance's TX up; give the
    // backlog up before the TX barrier chain wraps.
    const uint64_t tx_completed = ue_low_phy_progress_get(&f->tx_completed);
    if (f->last_tx_slot > tx_completed + FD_MAX_TX_LAG) {
      LOG_W(NR_PHY,
            "[fd-ue] UE %d: TX %lu slots behind (Low-PHY waiting for a member), giving up slots up to %lu\n",
            UE->Mod_id,
            f->last_tx_slot - tx_completed,
            f->last_tx_slot);
      fd_restart_tx(f, tx_wait_for_dlsch, &stream_status);
    }

    const uint64_t absolute_slot = next_slot++;
    const uint64_t abs_frame_rx = absolute_slot / nb_slot_frame;
    const int slot_nr = absolute_slot % nb_slot_frame;
    const uint64_t abs_slot_tx = absolute_slot + rx2tx;
    const uint64_t abs_frame_tx = abs_slot_tx / nb_slot_frame;

    // Steer the shared RX/TX boundary once per frame, as UE_thread() does (only
    // the port's timing master is listened to: one radio, one boundary).
    if (slot_nr == nb_slot_frame - 1) {
      ue_low_phy_client_adjust_timing(c, shiftForNextFrame);
      shiftForNextFrame = -(int)round(UE->max_pos_acc * get_nrUE_params()->time_sync_I);
    }

    nr_rxtx_thread_data_t curMsg = {.UE = UE};
    curMsg.proc.nr_slot_rx = slot_nr;
    curMsg.proc.nr_slot_tx = abs_slot_tx % nb_slot_frame;
    curMsg.proc.frame_rx = abs_frame_rx % MAX_FRAME_NUMBER;
    curMsg.proc.frame_tx = abs_frame_tx % MAX_FRAME_NUMBER;
    curMsg.proc.hfn_rx = abs_frame_rx / MAX_FRAME_NUMBER;
    curMsg.proc.hfn_tx = abs_frame_tx / MAX_FRAME_NUMBER;
    if (UE->received_config_request) {
      curMsg.proc.rx_slot_type = nr_ue_slot_select(&UE->nrUE_config, curMsg.proc.nr_slot_rx);
      curMsg.proc.tx_slot_type = nr_ue_slot_select(&UE->nrUE_config, curMsg.proc.nr_slot_tx);
    } else {
      curMsg.proc.rx_slot_type = NR_DOWNLINK_SLOT;
      curMsg.proc.tx_slot_type = NR_DOWNLINK_SLOT;
    }
    // The Low-PHY places the UL in time (TA included); no timestamp here.
    curMsg.proc.timestamp_tx = 0;

    fd_tick_rrc(f, abs_frame_rx + 1);

    notifiedFIFO_elt_t *newRx = newNotifiedFIFO_elt(sizeof(nr_rxtx_thread_data_t), curMsg.proc.nr_slot_tx, NULL, UE_dl_processing);
    nr_rxtx_thread_data_t *curMsgRx = NotifiedFifoData(newRx);
    *curMsgRx = (nr_rxtx_thread_data_t){.proc = curMsg.proc, .UE = UE};
    bool sl_stats_printed = false;
    const int ret = UE_dl_preprocessing(UE, &curMsgRx->proc, tx_wait_for_dlsch, &curMsgRx->phy_data, &stats_printed, &sl_stats_printed);
    if (ret != INT_MAX)
      shiftForNextFrame = ret;

    // n-TimingAdvanceOffset arrives in SIB1, after sync: re-evaluate every slot like UE_thread().
    UE->N_TA_offset = determine_N_TA_offset(UE);
    const uint32_t new_ta = UE->N_TA_offset + UE->timing_advance + UE->timing_advance_ntn;
    if (new_ta != ta_samples) {
      LOG_I(NR_PHY, "[fd-ue] UE %d timing advance %u samples (N_TA_offset %d)\n", UE->Mod_id, new_ta, UE->N_TA_offset);
      ta_samples = new_ta;
    }
    f->ta[abs_slot_tx % FD_SLOT_WINDOW] = new_ta;
    f->last_tx_slot = abs_slot_tx;
    // A slot processSlotTX() will not transmit in is complete already: tell the
    // Low-PHY now, so a burst before it ends without waiting for this slot's TX job.
    f->declared[abs_slot_tx % FD_SLOT_WINDOW] = 0;
    const bool may_send = curMsg.proc.tx_slot_type == NR_UPLINK_SLOT || curMsg.proc.tx_slot_type == NR_MIXED_SLOT;
    if (!may_send && ue_low_phy_client_try_slot_done(c, abs_slot_tx, 0, -1, new_ta))
      f->declared[abs_slot_tx % FD_SLOT_WINDOW] = abs_slot_tx + 1;

    if (get_nrUE_params()->num_dl_actors > 0)
      pushNotifiedFIFO(&f->dl_actors[curMsg.proc.nr_slot_rx % get_nrUE_params()->num_dl_actors].fifo, newRx);
    else {
      // inline: the actor thread is not there to free the message
      newRx->processingFunc(curMsgRx);
      delNotifiedFIFO_elt(newRx);
    }

    // writeBlockSize 0: processSlotTX()'s RU_write() does nothing, the Low-PHY transmits.
    notifiedFIFO_elt_t *newTx = newNotifiedFIFO_elt(sizeof(nr_rxtx_thread_data_t), 0, 0, fd_process_slot_tx);
    nr_rxtx_thread_data_t *curMsgTx = NotifiedFifoData(newTx);
    *curMsgTx = (nr_rxtx_thread_data_t){.proc = curMsg.proc, .UE = UE, .writeBlockSize = 0, .ul_actors = f->ul_actors};
    const int slot_tx = curMsgTx->proc.nr_slot_tx;
    const uint64_t saf = abs_slot_tx;
    const int wait_prev = stream_status == STREAM_STATUS_SYNCED ? 1 : 0;
    curMsgTx->next_barrier = &UE->process_slot_tx_barriers[(saf + 1) % NUM_PROCESS_SLOT_TX_BARRIERS];
    dynamic_barrier_update(&UE->process_slot_tx_barriers[saf % NUM_PROCESS_SLOT_TX_BARRIERS],
                           tx_wait_for_dlsch[slot_tx] + wait_prev,
                           start_process_slot_tx,
                           newTx);
    stream_status = STREAM_STATUS_SYNCED;
    tx_wait_for_dlsch[slot_tx] = 0;
  }
  return NULL;
}

static void fd_start_lowphy(const PHY_VARS_NR_UE *UE, int num_ues)
{
  ue_low_phy_device_cfg_t cfg = {
      .fp = &UE->frame_parms,
      .rx_link = link_type_dl,
      .tx_link = link_type_ul,
      // As filled by nrue_init_openair0() for the monolithic UE.
      .radio_cfg = openair0_cfg_g[UE->rf_map.card],
      // The rfsimulator gNB waits for this TX before sending later samples.
      .lockstep = IS_SOFTMODEM_RFSIM,
      .max_clients = num_ues,
  };

  fd_device = ue_low_phy_device_create(&cfg);
  // As a monolithic initial sync: the band's GSCNs with --ue-scan-carrier, else the configured SSB.
  const int scan_band = get_nrUE_params()->UE_scan_carrier ? nrue_get_band(UE) : 0;
  ue_low_phy_device_enable_cell_search(fd_device, scan_band, UE->frame_parms.ssb_start_subcarrier);
  AssertFatal(ue_low_phy_device_start(fd_device) == 0, "[fd-ue] failed to start the UE Low-PHY\n");
}

void init_NR_UE_fd(PHY_VARS_NR_UE **UE_list, int num_ues)
{
  AssertFatal(UE_list[0]->sl_mode == 0, "[fd-ue] sidelink is not supported in FD-UE mode\n");
  AssertFatal(usrp_tx_thread == 0,
              "[fd-ue] --usrp-tx-thread-config is not supported in FD-UE mode (the Low-PHY has its own TX thread)\n");
  fd_start_lowphy(UE_list[0], num_ues);

  for (int u = 0; u < num_ues; u++) {
    PHY_VARS_NR_UE *UE = UE_list[u];
    fd_ue_t *f = calloc(1, sizeof(*f));
    AssertFatal(f, "OOM\n");
    f->UE = UE;
    ue_low_phy_progress_init(&f->tx_completed, 0);
    ue_low_phy_progress_init(&f->tx_jobs, 0);
    const int num_dl_actors = get_nrUE_params()->num_dl_actors, num_ul_actors = get_nrUE_params()->num_ul_actors;
    f->dl_actors = calloc(num_dl_actors > 0 ? num_dl_actors : 1, sizeof(*f->dl_actors));
    f->ul_actors = calloc(num_ul_actors > 0 ? num_ul_actors : 1, sizeof(*f->ul_actors));
    AssertFatal(f->dl_actors && f->ul_actors, "OOM\n");
    init_ue_actors(NULL, f->dl_actors, f->ul_actors);
    AssertFatal(ue_low_phy_client_open(ue_low_phy_device_port(fd_device), &f->client) == 0,
                "[fd-ue] UE Low-PHY port has no free client slot for UE %d\n",
                u);
    f->dev = (nr_ue_fd_ifdevice_t){
        .read_symbol = fd_read_symbol,
        .write_slot = fd_write_slot,
        .write_prach = fd_write_prach,
        .priv = f,
    };
    UE->fd_ifdevice = &f->dev;

    char name[32];
    snprintf(name, sizeof(name), "UEfd%d", UE->Mod_id);
    threadCreate(&UE->main_thread, UE_fd_thread, f, name, -1, OAI_PRIORITY_RT_MAX);
    if (!IS_SOFTMODEM_NOSTATS) {
      snprintf(name, sizeof(name), "L1_UE_stats_fd_%d", UE->Mod_id);
      threadCreate(&UE->stat_thread, nrL1_UE_stats_thread, UE, name, -1, OAI_PRIORITY_RT_LOW);
    }
  }
}

static void join_thread(pthread_t thread)
{
  const int ret = pthread_join(thread, NULL);
  AssertFatal(ret == 0, "ret=%d\n", ret);
}

// After oai_exit: every instance's thread and actors stop before the port goes away.
void term_NR_UE_fd(PHY_VARS_NR_UE **UE_list, int num_ues)
{
  // Every instance's thread is stopped and asks to leave (without waiting) before any
  // instance waits for its leave: the Low-PHY waits for members, so waiting while
  // another instance is still a member would never finish.
  for (int u = 0; u < num_ues; u++) {
    PHY_VARS_NR_UE *UE = UE_list[u];
    join_thread(UE->main_thread);
    fd_ue_t *f = UE->fd_ifdevice->priv;
    ue_low_phy_client_leave(&f->client, f->last_tx_slot, 0);
  }
  for (int u = 0; u < num_ues; u++) {
    PHY_VARS_NR_UE *UE = UE_list[u];
    fd_ue_t *f = UE->fd_ifdevice->priv;
    for (int i = 0; i < get_nrUE_params()->num_ul_actors; i++)
      shutdown_actor(&f->ul_actors[i]);
    for (int i = 0; i < get_nrUE_params()->num_dl_actors; i++)
      shutdown_actor(&f->dl_actors[i]);
    if (!IS_SOFTMODEM_NOSTATS)
      join_thread(UE->stat_thread);
    if (!ue_low_phy_client_leave(&f->client, f->last_tx_slot, 200000))
      LOG_W(NR_PHY, "[fd-ue] UE %d: Low-PHY did not confirm leaving\n", UE->Mod_id);
    UE->fd_ifdevice = NULL;
    ue_low_phy_client_close(&f->client);
    free(f->dl_actors);
    free(f->ul_actors);
    ue_low_phy_progress_destroy(&f->tx_completed);
    ue_low_phy_progress_destroy(&f->tx_jobs);
    free(f);
  }
  ue_low_phy_device_destroy(fd_device);
  fd_device = NULL;
}

/* ============================================================================
 * Zero-FFT Frequency-Domain SHM UE (connects directly to OAI nr-oru via /oai_oru_fd)
 * ============================================================================ */

typedef struct {
  PHY_VARS_NR_UE *UE;
  nr_ue_fd_ifdevice_t dev;
  int shm_fd;
  oai_fd_shm_region_t *shm;
  int ue_slot;
  uint64_t cur_abs_slot;
  Actor_t *dl_actors;
  Actor_t *ul_actors;
} fd_shm_ue_t;

bool nrue_fd_shm_enabled(void)
{
  const char *env = getenv("OAI_ORU_FD_SHM");
  return (env && env[0] == '1');
}

static bool fd_shm_get_slot(nr_ue_fd_ifdevice_t *dev, uint16_t *ue_slot, uint64_t *abs_slot)
{
  fd_shm_ue_t *f = (fd_shm_ue_t *)dev->priv;
  if (!f || !f->shm || f->ue_slot < 0)
    return false;
  if (!__atomic_load_n(&f->shm->chanmod_daemon_ready, __ATOMIC_ACQUIRE))
    return false;
  *ue_slot = (uint16_t)f->ue_slot;
  *abs_slot = f->cur_abs_slot;
  return true;
}

static bool fd_shm_read_symbol(nr_ue_fd_ifdevice_t *dev, int frame, int slot, int symbol, c16_t *const *dst)
{
  fd_shm_ue_t *f = (fd_shm_ue_t *)dev->priv;
  const oai_fd_shm_region_t *shm = f->shm;
  const NR_DL_FRAME_PARMS *fp = &f->UE->frame_parms;
  if (!shm || symbol < 0 || symbol >= OAI_FD_SHM_SYMS_PER_SLOT)
    return false;

  const uint64_t abs_slot = f->cur_abs_slot;
  const oai_fd_c16_t *src = NULL;
  if (__atomic_load_n(&shm->chanmod_enabled, __ATOMIC_ACQUIRE)
      && __atomic_load_n(&shm->chanmod_daemon_ready, __ATOMIC_ACQUIRE)) {
    const oai_fd_ue_slot_t *us = &shm->ues[f->ue_slot];
    const uint32_t u_idx = (uint32_t)(abs_slot % OAI_FD_SHM_UE_DL_SLOTS);
    if (us->dl_abs_slot[u_idx] == abs_slot && (us->dl_sym_mask[u_idx] & (1U << symbol))) {
      src = us->dl_grid[u_idx][symbol];
    }
  } else {
    const uint32_t r_idx = (uint32_t)(abs_slot % OAI_FD_SHM_DL_RING_SLOTS);
    if (shm->dl_slot_abs[r_idx] == abs_slot && (shm->dl_sym_mask[r_idx] & (1U << symbol))) {
      src = shm->dl_grid[r_idx][symbol];
    }
  }

  const uint32_t fft_sz = fp->ofdm_symbol_size;
  const uint32_t n_sc = shm->n_sc_dl;
  if (!src) {
    memset(dst[0], 0, fft_sz * sizeof(c16_t));
    return true;
  }

  // nr_slot_fep / nr_symbol_fep outputs PRB-contiguous [0..n_sc-1] directly!
  memcpy(dst[0], src, n_sc * sizeof(c16_t));
  if (fft_sz > n_sc) {
    memset(dst[0] + n_sc, 0, (fft_sz - n_sc) * sizeof(c16_t));
  }
  return true;
}

static void fd_shm_write_slot(nr_ue_fd_ifdevice_t *dev,
                              int hfn,
                              int frame,
                              int slot,
                              int nb_ant_tx,
                              c16_t **txdataF,
                              const bool *was_symbol_used)
{
  (void)hfn;
  (void)nb_ant_tx;
  fd_shm_ue_t *f = (fd_shm_ue_t *)dev->priv;
  oai_fd_shm_region_t *shm = f->shm;
  if (!shm || f->ue_slot < 0)
    return;

  const NR_DL_FRAME_PARMS *fp = &f->UE->frame_parms;
  const uint32_t fft_sz = fp->ofdm_symbol_size;
  const uint32_t n_sc = shm->n_sc_ul;

  const uint64_t fs_key = (uint64_t)frame * (uint64_t)fp->slots_per_frame + (uint64_t)slot;
  const uint32_t ul_idx = (uint32_t)(fs_key % OAI_FD_SHM_UL_RING_SLOTS);
  oai_fd_ue_slot_t *us = &shm->ues[f->ue_slot];

  uint16_t mask = 0;
  for (int sym = 0; sym < fp->symbols_per_slot; sym++) {
    if (!was_symbol_used[sym])
      continue;
    const c16_t *src = &txdataF[0][sym * fft_sz];
    oai_fd_c16_t *dst = us->ul_grid[ul_idx][sym];
    // txdataF is already PRB-contiguous (FFT-shifted) at [0..n_sc-1]
    memcpy(dst, src, n_sc * sizeof(c16_t));
    mask |= (uint16_t)(1U << sym);
  }
  if (mask) {
    us->ul_abs_slot[ul_idx] = fs_key;
    __atomic_store_n(&us->ul_sym_mask[ul_idx], mask, __ATOMIC_RELEASE);
    us->telem.ul_tx_slots++;
  }
}

static void fd_shm_write_prach(nr_ue_fd_ifdevice_t *dev,
                               int frame,
                               int slot,
                               const c16_t *prachF,
                               int dftlen,
                               int Ncp,
                               int prach_start,
                               int repetitions)
{
  (void)Ncp;
  (void)repetitions;
  fd_shm_ue_t *f = (fd_shm_ue_t *)dev->priv;
  oai_fd_shm_region_t *shm = f->shm;
  if (!shm || f->ue_slot < 0 || !prachF || dftlen <= 0)
    return;

  const NR_DL_FRAME_PARMS *fp = &f->UE->frame_parms;
  oai_fd_ue_slot_t *us = &shm->ues[f->ue_slot];
  // prach_start is a time-domain sample offset; locate the actual start bin of the 139 non-zero
  // PRACH subcarriers in prachF[0..dftlen-1] (0->non-zero transition, wrapping mod dftlen).
  (void)prach_start;
  int k = -1;
  for (int i = 0; i < dftlen; i++) {
    int prev = (i == 0) ? (dftlen - 1) : (i - 1);
    if ((prachF[i].r != 0 || prachF[i].i != 0) && (prachF[prev].r == 0 && prachF[prev].i == 0)) {
      k = i;
      break;
    }
  }
  if (k < 0)
    return;
  for (int i = 0; i < OAI_FD_SHM_PRACH_LEN; i++) {
    us->prach_re[i].r = prachF[k].r;
    us->prach_re[i].i = prachF[k].i;
    if (++k == dftlen) k = 0;
  }
  us->prach_len = OAI_FD_SHM_PRACH_LEN;
  us->prach_abs_slot = (uint64_t)frame * (uint64_t)fp->slots_per_frame + (uint64_t)slot;
  __atomic_store_n(&us->prach_valid, 1U, __ATOMIC_RELEASE);
}

typedef struct {
  int num_ues;
  int shm_fd;
  oai_fd_shm_region_t *shm;
  pthread_t group_thread;
  fd_shm_ue_t ues[MAX_NUM_NR_UE_INST];
} fd_shm_group_t;

static fd_shm_group_t *g_fd_shm_group = NULL;

extern __thread int g_pdcch_defer_ue_idx;
extern __thread bool g_pdcch_deferred_ok;

extern bool nr_ue_pdcch_gpu_submit_async(int ue_idx, PHY_VARS_NR_UE *ue, const UE_nr_rxtx_proc_t *proc, nr_phy_data_t *phy_data);
extern int nr_ue_pdcch_gpu_kick_and_wait(const int *ue_idxs, int count);
extern void nr_ue_pdcch_gpu_complete(int ue_idx, PHY_VARS_NR_UE *ue, const UE_nr_rxtx_proc_t *proc, nr_phy_data_t *phy_data);

static void *UE_fd_shm_group_thread(void *arg)
{
  fd_shm_group_t *grp = (fd_shm_group_t *)arg;
  oai_fd_shm_region_t *shm = grp->shm;
  const int num_ues = grp->num_ues;
  const NR_DL_FRAME_PARMS *fp0 = &grp->ues[0].UE->frame_parms;
  const int nb_slot_frame = fp0->slots_per_frame;
  const int rx2tx = get_nrUE_params()->ue_capability_rx2tx;
  const int num_dl_actors = get_nrUE_params()->num_dl_actors;
  const int num_ul_actors = get_nrUE_params()->num_ul_actors;

  InitSinLUT();

  nr_rxtx_thread_data_t *inline_rxMsgs = calloc(num_ues, sizeof(*inline_rxMsgs));
  AssertFatal(inline_rxMsgs != NULL, "OOM\n");
  int (*tx_wait_for_dlsch)[NR_MAX_SLOTS_PER_FRAME] = calloc(num_ues, sizeof(*tx_wait_for_dlsch));
  bool *stats_printed = calloc(num_ues, sizeof(bool));
  bool *sl_stats_printed = calloc(num_ues, sizeof(bool));
  enum stream_status_e *stream_status = calloc(num_ues, sizeof(*stream_status));
  uint64_t *ue_start_slot = calloc(num_ues, sizeof(uint64_t));

  for (int u = 0; u < num_ues; u++) {
    PHY_VARS_NR_UE *UE = grp->ues[u].UE;
    for (int i = 0; i < NUM_PROCESS_SLOT_TX_BARRIERS; i++)
      dynamic_barrier_init(&UE->process_slot_tx_barriers[i]);
    stream_status[u] = STREAM_STATUS_UNSYNC;
  }

  // Wait until nr-oru publishes at least one slot, then align to the next even-frame slot 0 (SSB)
  while (!oai_exit && __atomic_load_n(&shm->dl_pub_abs_slot, __ATOMIC_ACQUIRE) == 0) {
    uint32_t seq = __atomic_load_n(&shm->dl_futex, __ATOMIC_ACQUIRE);
    if (__atomic_load_n(&shm->dl_pub_abs_slot, __ATOMIC_ACQUIRE) > 0) break;
    oai_fd_futex_wait(&shm->dl_futex, seq, 20000000L);
  }

  uint64_t cur = __atomic_load_n(&shm->dl_pub_abs_slot, __ATOMIC_ACQUIRE);
  uint64_t next_slot = ((cur / (uint64_t)nb_slot_frame) + 1ULL) * (uint64_t)nb_slot_frame;
  if (((next_slot / (uint64_t)nb_slot_frame) % 2ULL) != 0ULL)
    next_slot += (uint64_t)nb_slot_frame;

  for (int u = 0; u < num_ues; u++) {
    PHY_VARS_NR_UE *UE = grp->ues[u].UE;
    NR_DL_FRAME_PARMS *fp = &UE->frame_parms;
    fp->Nid_cell = shm->pci;
    fp->ssb_index = 0;
    fp->half_frame_bit = 0;
    UE->symbol_offset = 2;
    UE->is_synchronized = 1;
    UE->timing_advance = 0;
    UE->N_TA_offset = determine_N_TA_offset(UE);
    // Stagger intra-process UEs by 4 frames (80 ms) on even-frame boundaries so PRACH occasions don't collide
    ue_start_slot[u] = next_slot + (uint64_t)u * 4ULL * (uint64_t)nb_slot_frame;
    LOG_A(NR_PHY, "[FD_SHM_UE] inst %d (SHM slot %d) synchronized in FD (PCI %u, start abs_slot %lu)\n",
          UE->Mod_id, grp->ues[u].ue_slot, fp->Nid_cell, (unsigned long)ue_start_slot[u]);
  }

  while (!oai_exit && __atomic_load_n(&shm->running, __ATOMIC_ACQUIRE)) {
    uint64_t pub = __atomic_load_n(&shm->dl_pub_abs_slot, __ATOMIC_ACQUIRE);
    while (pub < next_slot && !oai_exit && __atomic_load_n(&shm->running, __ATOMIC_ACQUIRE)) {
      uint32_t seq = __atomic_load_n(&shm->dl_futex, __ATOMIC_ACQUIRE);
      pub = __atomic_load_n(&shm->dl_pub_abs_slot, __ATOMIC_ACQUIRE);
      if (pub >= next_slot) break;
      oai_fd_futex_wait(&shm->dl_futex, seq, 20000000L);
      pub = __atomic_load_n(&shm->dl_pub_abs_slot, __ATOMIC_ACQUIRE);
    }
    if (oai_exit || !__atomic_load_n(&shm->running, __ATOMIC_ACQUIRE))
      break;
    if (pub > next_slot + 32) {
      for (int u = 0; u < num_ues; u++) {
        PHY_VARS_NR_UE *UE = grp->ues[u].UE;
        for (int i = 0; i < NUM_PROCESS_SLOT_TX_BARRIERS; i++)
          dynamic_barrier_reset(&UE->process_slot_tx_barriers[i]);
        memset(tx_wait_for_dlsch[u], 0, sizeof(tx_wait_for_dlsch[u]));
        stream_status[u] = STREAM_STATUS_UNSYNC;
      }
      next_slot = pub;
    }

    const uint64_t absolute_slot = next_slot++;
    // Advance process-wide OAI time manager ONCE per slot regardless of num_ues
    time_manager_iq_samples(1, nb_slot_frame * 100);

    const int slot_nr = (int)(absolute_slot % (uint64_t)nb_slot_frame);
    const uint64_t abs_frame_rx = absolute_slot / (uint64_t)nb_slot_frame;
    const uint64_t abs_slot_tx = absolute_slot + (uint64_t)rx2tx;
    const uint64_t abs_frame_tx = abs_slot_tx / (uint64_t)nb_slot_frame;

    UE_nr_rxtx_proc_t base_proc = {0};
    base_proc.nr_slot_rx = slot_nr;
    base_proc.nr_slot_tx = (int)(abs_slot_tx % (uint64_t)nb_slot_frame);
    base_proc.frame_rx = (int)(abs_frame_rx % MAX_FRAME_NUMBER);
    base_proc.frame_tx = (int)(abs_frame_tx % MAX_FRAME_NUMBER);
    base_proc.hfn_rx = (int)(abs_frame_rx / MAX_FRAME_NUMBER);
    base_proc.hfn_tx = (int)(abs_frame_tx / MAX_FRAME_NUMBER);

    if (num_dl_actors == 0 && num_ul_actors == 0 && num_ues > 1) {
      // 2-phase pipelined multi-UE fast path:
      // Pass 1: preprocess all active UEs and submit their PDCCH to GPU non-blocking
      int pdcch_sub_ues[32];
      int n_pdcch_sub = 0;
      bool ue_active[MAX_NUM_NR_UE_INST];
      bool ue_pdcch_sub[MAX_NUM_NR_UE_INST];
      for (int u = 0; u < num_ues; u++) {
        ue_active[u] = (absolute_slot >= ue_start_slot[u]);
        ue_pdcch_sub[u] = false;
        if (!ue_active[u])
          continue;
        fd_shm_ue_t *f = &grp->ues[u];
        PHY_VARS_NR_UE *UE = f->UE;
        f->cur_abs_slot = absolute_slot;

        UE_nr_rxtx_proc_t cur_proc = base_proc;
        if (UE->received_config_request) {
          cur_proc.rx_slot_type = nr_ue_slot_select(&UE->nrUE_config, cur_proc.nr_slot_rx);
          cur_proc.tx_slot_type = nr_ue_slot_select(&UE->nrUE_config, cur_proc.nr_slot_tx);
        } else {
          cur_proc.rx_slot_type = NR_DOWNLINK_SLOT;
          cur_proc.tx_slot_type = NR_DOWNLINK_SLOT;
        }
        if (cur_proc.nr_slot_rx == 0)
          nr_ue_rrc_timer_trigger(UE->Mod_id, cur_proc.hfn_rx, cur_proc.frame_rx, cur_proc.gNB_id);

        nr_rxtx_thread_data_t *rxm = &inline_rxMsgs[u];
        rxm->proc = cur_proc;
        rxm->UE = UE;
        rxm->phy_data.phy_pdcch_config.nb_search_space = 0;
        rxm->phy_data.n_dlsch_codewords = 0;
        rxm->phy_data.dlsch[0].active = false;
        rxm->phy_data.dlsch[1].active = false;
        rxm->phy_data.sl_rx_action = 0;
        for (int c = 0; c < rxm->phy_data.num_csirs; c++)
          rxm->phy_data.csirs_vars[c].active = false;
        rxm->phy_data.num_csirs = 0;
        rxm->phy_data.csiim_vars.active = false;
        g_pdcch_defer_ue_idx = (u < 32 && n_pdcch_sub < 32) ? u : -1;
        g_pdcch_deferred_ok = false;
        UE_dl_preprocessing(UE, &rxm->proc, tx_wait_for_dlsch[u], &rxm->phy_data, &stats_printed[u], &sl_stats_printed[u]);
        g_pdcch_defer_ue_idx = -1;

        if (g_pdcch_deferred_ok) {
          pdcch_sub_ues[n_pdcch_sub++] = u;
          ue_pdcch_sub[u] = true;
        }
      }

      // Single GPU doorbell + single wait for all K UEs in this process!
      bool group_ok = (n_pdcch_sub == 0) || (nr_ue_pdcch_gpu_kick_and_wait(pdcch_sub_ues, n_pdcch_sub) == 0);

      // Pass 2: complete PDCCH, run remaining DL (PBCH/PDSCH/CSI-RS), and run inline TX
      for (int u = 0; u < num_ues; u++) {
        if (!ue_active[u])
          continue;
        fd_shm_ue_t *f = &grp->ues[u];
        PHY_VARS_NR_UE *UE = f->UE;
        nr_rxtx_thread_data_t *rxm = &inline_rxMsgs[u];
        if (ue_pdcch_sub[u] && group_ok) {
          nr_ue_pdcch_gpu_complete(u, UE, &rxm->proc, &rxm->phy_data);
        }
        UE_dl_processing(rxm);

        const int slot_tx = rxm->proc.nr_slot_tx;
        nr_tx_thread_data_t inline_txMsg = {
            .proc = rxm->proc,
            .UE = UE,
            .writeBlockSize = 0,
            .next_barrier = NULL,
            .absolute_deadline_us = 0,
            .ul_actors = f->ul_actors,
        };
        processSlotTX(&inline_txMsg);
        stream_status[u] = STREAM_STATUS_SYNCED;
        tx_wait_for_dlsch[u][slot_tx] = 0;
        if ((absolute_slot % 100ULL) == 0ULL && f->ue_slot >= 0) {
          oai_fd_ue_telemetry_t *tm = &shm->ues[f->ue_slot].telem;
          NR_UE_MAC_INST_t *mac = get_mac_inst(UE->Mod_id);
          if (mac) {
            tm->crnti = (uint32_t)mac->crnti;
            tm->mac_state = (uint32_t)mac->state;
          }
          tm->ssb_rsrp_dbm = (int32_t)UE->measurements.ssb_rsrp_dBm[0];
          tm->ssb_sinr_db = (float)UE->measurements.ssb_sinr_dB[0];
          tm->dlsch_rx = (uint32_t)UE->dlsch_received[0];
          tm->dlsch_err = (uint32_t)UE->dlsch_errors[0];
          tm->dlsch_fer = (uint32_t)UE->dlsch_fer[0];
          tm->timing_advance = (int32_t)UE->timing_advance;
          struct timespec ts_now;
          clock_gettime(CLOCK_MONOTONIC, &ts_now);
          tm->last_update_ns = (uint64_t)ts_now.tv_sec * 1000000000ULL + (uint64_t)ts_now.tv_nsec;
          __atomic_fetch_add(&tm->seq, 1U, __ATOMIC_RELEASE);
        }
      }
      continue;
    }

    for (int u = 0; u < num_ues; u++) {
      if (absolute_slot < ue_start_slot[u])
        continue;
      fd_shm_ue_t *f = &grp->ues[u];
      PHY_VARS_NR_UE *UE = f->UE;
      f->cur_abs_slot = absolute_slot;

      UE_nr_rxtx_proc_t cur_proc = base_proc;
      if (UE->received_config_request) {
        cur_proc.rx_slot_type = nr_ue_slot_select(&UE->nrUE_config, cur_proc.nr_slot_rx);
        cur_proc.tx_slot_type = nr_ue_slot_select(&UE->nrUE_config, cur_proc.nr_slot_tx);
      } else {
        cur_proc.rx_slot_type = NR_DOWNLINK_SLOT;
        cur_proc.tx_slot_type = NR_DOWNLINK_SLOT;
      }

      if (cur_proc.nr_slot_rx == 0)
        nr_ue_rrc_timer_trigger(UE->Mod_id, cur_proc.hfn_rx, cur_proc.frame_rx, cur_proc.gNB_id);

      if (num_dl_actors > 0) {
        notifiedFIFO_elt_t *newRx = newNotifiedFIFO_elt(sizeof(nr_rxtx_thread_data_t), cur_proc.nr_slot_tx, NULL, UE_dl_processing);
        nr_rxtx_thread_data_t *curMsgRx = (nr_rxtx_thread_data_t *)NotifiedFifoData(newRx);
        *curMsgRx = (nr_rxtx_thread_data_t){.proc = cur_proc, .UE = UE};
        UE_dl_preprocessing(UE, &curMsgRx->proc, tx_wait_for_dlsch[u], &curMsgRx->phy_data, &stats_printed[u], &sl_stats_printed[u]);
        pushNotifiedFIFO(&f->dl_actors[cur_proc.nr_slot_rx % num_dl_actors].fifo, newRx);
      } else {
        nr_rxtx_thread_data_t *rxm = &inline_rxMsgs[u];
        rxm->proc = cur_proc;
        rxm->UE = UE;
        rxm->phy_data.phy_pdcch_config.nb_search_space = 0;
        rxm->phy_data.n_dlsch_codewords = 0;
        rxm->phy_data.dlsch[0].active = false;
        rxm->phy_data.dlsch[1].active = false;
        rxm->phy_data.sl_rx_action = 0;
        for (int c = 0; c < rxm->phy_data.num_csirs; c++)
          rxm->phy_data.csirs_vars[c].active = false;
        rxm->phy_data.num_csirs = 0;
        rxm->phy_data.csiim_vars.active = false;
        UE_dl_preprocessing(UE, &rxm->proc, tx_wait_for_dlsch[u], &rxm->phy_data, &stats_printed[u], &sl_stats_printed[u]);
        UE_dl_processing(rxm);
      }

      const int slot_tx = cur_proc.nr_slot_tx;
      if (num_dl_actors == 0 && num_ul_actors == 0) {
        nr_tx_thread_data_t inline_txMsg = {
            .proc = cur_proc,
            .UE = UE,
            .writeBlockSize = 0,
            .next_barrier = NULL,
            .absolute_deadline_us = 0,
            .ul_actors = f->ul_actors,
        };
        processSlotTX(&inline_txMsg);
      } else {
        notifiedFIFO_elt_t *newTx = newNotifiedFIFO_elt(sizeof(nr_tx_thread_data_t), 0, 0, processSlotTX);
        nr_tx_thread_data_t *curMsgTx = (nr_tx_thread_data_t *)NotifiedFifoData(newTx);
        curMsgTx->proc = cur_proc;
        curMsgTx->writeBlockSize = 0;
        curMsgTx->UE = UE;
        curMsgTx->ul_actors = f->ul_actors;
        curMsgTx->absolute_deadline_us = 0;

        const int slot_and_frame = slot_tx + cur_proc.frame_tx * nb_slot_frame;
        const uint64_t next_tx_saf = absolute_slot + (uint64_t)rx2tx + 1ULL;
        const int wait_for_prev = (stream_status[u] == STREAM_STATUS_SYNCED) ? 1 : 0;
        curMsgTx->next_barrier = &UE->process_slot_tx_barriers[next_tx_saf % NUM_PROCESS_SLOT_TX_BARRIERS];
        dynamic_barrier_update(&UE->process_slot_tx_barriers[slot_and_frame % NUM_PROCESS_SLOT_TX_BARRIERS],
                               tx_wait_for_dlsch[u][slot_tx] + wait_for_prev,
                               start_process_slot_tx,
                               newTx);
      }
      stream_status[u] = STREAM_STATUS_SYNCED;
      tx_wait_for_dlsch[u][slot_tx] = 0;
    }
  }

  for (int u = 0; u < num_ues; u++) {
    for (int i = 0; i < num_ul_actors; i++)
      shutdown_actor(&grp->ues[u].ul_actors[i]);
    for (int i = 0; i < num_dl_actors; i++)
      shutdown_actor(&grp->ues[u].dl_actors[i]);
  }
  free(inline_rxMsgs);
  free(tx_wait_for_dlsch);
  free(stats_printed);
  free(sl_stats_printed);
  free(stream_status);
  free(ue_start_slot);
  return NULL;
}

void init_NR_UE_fd_shm(PHY_VARS_NR_UE **UE_list, int num_ues)
{
  AssertFatal(num_ues >= 1 && num_ues <= MAX_NUM_NR_UE_INST, "[FD_SHM_UE] invalid num_ues %d\n", num_ues);
  int fd = shm_open(OAI_FD_SHM_NAME, O_RDWR, 0);
  AssertFatal(fd >= 0, "[FD_SHM_UE] shm_open(%s) failed: %s (is nr-oru running with OAI_ORU_FD_SHM=1?)\n",
              OAI_FD_SHM_NAME, strerror(errno));
  void *ptr = mmap(NULL, sizeof(oai_fd_shm_region_t), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  AssertFatal(ptr != MAP_FAILED, "[FD_SHM_UE] mmap failed: %s\n", strerror(errno));
  oai_fd_shm_region_t *shm = (oai_fd_shm_region_t *)ptr;
  AssertFatal(shm->magic == OAI_FD_SHM_MAGIC && shm->version == OAI_FD_SHM_VERSION,
              "[FD_SHM_UE] invalid SHM header\n");

  fd_shm_group_t *grp = calloc(1, sizeof(*grp));
  AssertFatal(grp != NULL, "OOM\n");
  grp->num_ues = num_ues;
  grp->shm_fd = fd;
  grp->shm = shm;

  const uint32_t my_pid = (uint32_t)getpid();
  const char *cm_env = getenv("OAI_FD_CHAN_MODEL");
  const char *snr_env = getenv("OAI_FD_SNR_DB");
  const char *pl_env = getenv("OAI_FD_PATHLOSS_DB");
  const char *ds_env = getenv("OAI_FD_DS_NS");
  const char *dop_env = getenv("OAI_FD_DOPPLER_HZ");
  const char *mix_env = getenv("OAI_FD_CHAN_MIX");
  const bool chan_mix = (mix_env && mix_env[0] == '1');
  const int num_dl_actors = get_nrUE_params()->num_dl_actors;
  const int num_ul_actors = get_nrUE_params()->num_ul_actors;

  for (int u = 0; u < num_ues; u++) {
    PHY_VARS_NR_UE *UE = UE_list[u];
    int slot = -1;
    for (int i = 0; i < OAI_FD_SHM_MAX_UES; i++) {
      uint32_t st = __atomic_load_n(&shm->ues[i].state, __ATOMIC_ACQUIRE);
      if (st == OAI_FD_UE_ACTIVE) {
        pid_t old_pid = (pid_t)shm->ues[i].pid;
        if (old_pid > 0 && kill(old_pid, 0) != 0 && errno == ESRCH) {
          __atomic_compare_exchange_n(&shm->ues[i].state, &st, OAI_FD_UE_FREE, false,
                                      __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
        }
      }
      uint32_t expected = OAI_FD_UE_FREE;
      if (__atomic_compare_exchange_n(&shm->ues[i].state, &expected, OAI_FD_UE_ACTIVE, false,
                                      __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        shm->ues[i].pid = my_pid;
        shm->ues[i].prach_valid = 0;
        memset(&shm->ues[i].chan, 0, sizeof(shm->ues[i].chan));
        memset(&shm->ues[i].telem, 0, sizeof(shm->ues[i].telem));
        for (int s = 0; s < OAI_FD_SHM_UL_RING_SLOTS; s++)
          shm->ues[i].ul_sym_mask[s] = 0;
        if (chan_mix) {
          shm->ues[i].chan.chan_model = (uint32_t)((i % 4) + 1);
          shm->ues[i].chan.snr_db = (float)(18 + (i % 10));
          shm->ues[i].chan.pathloss_db = (float)((i % 3) * 2);
          shm->ues[i].chan.delay_spread_ns = (float)(30 + (i % 4) * 50);
          shm->ues[i].chan.doppler_hz = (float)(5 + (i % 5) * 10);
        } else {
          shm->ues[i].chan.chan_model = cm_env ? (uint32_t)atoi(cm_env) : OAI_FD_CHAN_NONE;
          shm->ues[i].chan.snr_db = snr_env ? (float)atof(snr_env) : 30.0f;
          shm->ues[i].chan.pathloss_db = pl_env ? (float)atof(pl_env) : 0.0f;
          shm->ues[i].chan.delay_spread_ns = ds_env ? (float)atof(ds_env) : 30.0f;
          shm->ues[i].chan.doppler_hz = dop_env ? (float)atof(dop_env) : 5.0f;
        }
        shm->ues[i].chan.rng_seed = 0x9E3779B9U ^ (uint32_t)(i + 1) * 2654435761U;
        slot = i;
        break;
      }
    }
    AssertFatal(slot >= 0, "[FD_SHM_UE] no free UE slots in %s (max %d)\n", OAI_FD_SHM_NAME, OAI_FD_SHM_MAX_UES);

    fd_shm_ue_t *f = &grp->ues[u];
    f->UE = UE;
    f->shm_fd = fd;
    f->shm = shm;
    f->ue_slot = slot;
    f->dl_actors = calloc(num_dl_actors > 0 ? num_dl_actors : 1, sizeof(*f->dl_actors));
    f->ul_actors = calloc(num_ul_actors > 0 ? num_ul_actors : 1, sizeof(*f->ul_actors));
    init_ue_actors(NULL, f->dl_actors, f->ul_actors);
    f->dev = (nr_ue_fd_ifdevice_t){
        .read_symbol = fd_shm_read_symbol,
        .write_slot = fd_shm_write_slot,
        .write_prach = fd_shm_write_prach,
        .get_fd_shm_slot = fd_shm_get_slot,
        .priv = f,
    };
    UE->fd_ifdevice = &f->dev;

    if (!IS_SOFTMODEM_NOSTATS) {
      char sname[32];
      snprintf(sname, sizeof(sname), "L1_UE_stats_%d", UE->Mod_id);
      threadCreate(&UE->stat_thread, nrL1_UE_stats_thread, UE, sname, -1, OAI_PRIORITY_RT_LOW);
    }
  }

  g_fd_shm_group = grp;
  threadCreate(&grp->group_thread, UE_fd_shm_group_thread, grp, "UEfdshm_grp", -1, OAI_PRIORITY_RT_MAX);
}

void term_NR_UE_fd_shm(PHY_VARS_NR_UE **UE_list, int num_ues)
{
  fd_shm_group_t *grp = g_fd_shm_group;
  if (!grp)
    return;
  if (grp->group_thread) {
    pthread_join(grp->group_thread, NULL);
    grp->group_thread = 0;
  }
  for (int u = 0; u < num_ues && u < grp->num_ues; u++) {
    PHY_VARS_NR_UE *UE = UE_list[u];
    if (UE && !IS_SOFTMODEM_NOSTATS && UE->stat_thread) {
      pthread_join(UE->stat_thread, NULL);
      UE->stat_thread = 0;
    }
    fd_shm_ue_t *f = &grp->ues[u];
    if (grp->shm && f->ue_slot >= 0) {
      grp->shm->ues[f->ue_slot].pid = 0;
      __atomic_store_n(&grp->shm->ues[f->ue_slot].state, OAI_FD_UE_FREE, __ATOMIC_RELEASE);
    }
    if (UE)
      UE->fd_ifdevice = NULL;
    free(f->dl_actors);
    free(f->ul_actors);
  }
  if (grp->shm)
    munmap(grp->shm, sizeof(oai_fd_shm_region_t));
  if (grp->shm_fd >= 0)
    close(grp->shm_fd);
  free(grp);
  g_fd_shm_group = NULL;
}
