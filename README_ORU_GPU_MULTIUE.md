# OAI O-RU + Zero-FFT FD-SHM v3 + Unified GPU Daemon Multi-UE Stack

This branch (`feat/oru-ocudu-gpu-chanmod`, rebased onto `origin/develop`) implements a high-density, GPU-accelerated 5G NR O-RAN 7.2x O-RU and multi-UE PHY/stack connecting an **O-RAN 7.2x O-DU / gNB** (e.g., OCUDU gNB) → **OAI `nr-oru`** → **Zero-FFT Frequency-Domain POSIX SHM v3** → **multi-UE `nr-uesoftmodem`** (`--num-ues K`) + **unified `oai_gpu_daemon`** (per-UE GPU DL & UL 3GPP TDL-A/B/C channel emulation, fused PDCCH Polar blind decoding, and PDSCH LDPC decoding).

### Key Capabilities
- **O-RAN 7.2x Open Fronthaul (`nr-oru`):**
  - Bandwidths from **20 MHz to 100 MHz** (`51`–`273` PRBs, up to `4096`-FFT, `μ=1` / 30 kHz SCS).
  - Multi-antenna O-RU support: **1T1R**, **2T2R**, and **4T4R** (DL, UL, and PRACH eAxC fanout).
  - IQ compression: **Uncompressed 16-bit (`none`)** and **BFP9** (dynamic `udCompHdr` for DL, UL, and PRACH).
- **Zero-FFT Frequency-Domain SHM v3 (`/dev/shm/oai_oru_fd`):**
  - Bypasses DL/UL OFDM IFFT/FFT between `nr-oru` and `nr-uesoftmodem` by exchanging frequency-domain resource grids directly in POSIX shared memory.
  - Dynamically sized, 64-byte-aligned layout computed from cell bandwidth and `max_ues` (~220 MiB at 20 MHz / 384 UEs, scaling automatically up to 100 MHz).
  - Built-in **live per-UE channel control** (DL & UL models, SNR, pathloss, delay spread, Doppler, UL timing offset, UL CFO, DRX/sleep) and **live per-UE & GPU daemon telemetry** exposed in SHM with zero process restart.
- **Unified GPU Daemon (`oai_gpu_daemon`):**
  - Zero-copy `cudaHostRegister` mapping on `/dev/shm/oai_oru_fd`.
  - **DL GPU channel emulation (`fd_chanmod_dl_kernel`):** per-UE 3GPP TDL-A/B/C + Jakes Doppler + AWGN with once-per-slot $H_{u,k}$ reuse.
  - **UL GPU channel emulation & combiner (`fd_chanmod_ul_kernel`):** per-UE UL TDL-A/B/C + pathloss + fractional timing offset + CFO + AWGN, coherently summed into the O-RU UL grid (`~7 µs` GPU).
  - **Fused GPU PDCCH Polar (`pdcch_polar_worker.cu`):** DMRS channel estimation, 2-stage energy/DMRS-coherence gating, Fast-SSC Polar SC + CRC24C, pipelined 2-phase multi-UE batching.
  - **Shared GPU PDSCH LDPC (`pdsch_ldpc_worker.cu`):** multi-UE batched LDPC decode over `/dev/shm/oai_ldpc_gpu` (`384` UEs, `512` HARQ contexts per process).
- **Multi-UE `nr-uesoftmodem` (`--num-ues K`):**
  - Runs up to `K <= 16` UEs per process on a shared group thread (`UE_fd_shm_group_thread`), skipping `mlockall()` for `K > 1` (`20–29 MiB/UE` RSS at 20 MHz) and scaling to **320 / 320 simultaneous PDU-attached UEs** on an NVIDIA DGX Spark (`aarch64`, 20 cores, GB10 `sm_121`, CUDA 13.0).

---

## 1. Architecture & Code Layout

```
O-RAN 7.2x gNB / O-DU (Ethernet or veth ocudu_du <-> oai_oru; 20–100 MHz, 1T1R–4T4R, none/BFP9)
   │
   ▼
OAI nr-oru  (OAI_ORU_FD_SHM=1 OAI_FD_CHANMOD=1)
   │  Bypasses DL/UL OFDM IFFT/FFT; writes raw DL grid & reads GPU-combined UL grid
   ▼
/dev/shm/oai_oru_fd  (FD-SHM v3: dynamic 64B-aligned layout, up to 384 UEs)
   ├──► oai_gpu_daemon (zero-copy cudaHostRegister on /oai_oru_fd)
   │      • fd_chanmod_worker.cu:  DL + UL per-UE 3GPP TDL-A/B/C + Doppler + CFO + TA + AWGN
   │      • pdcch_polar_worker.cu: fused PDCCH DMRS chest, 2-stage gating, Fast-SSC Polar + CRC24C
   │      • pdsch_ldpc_worker.cu:  multi-UE PDSCH LDPC decode (/dev/shm/oai_ldpc_gpu)
   └──► nr-uesoftmodem (--num-ues K, K <= 16 per process, 1 netns per group)
          • Shared group thread (UE_fd_shm_group_thread), zero-copy PDCCH IQ, zero-malloc inline TX
          • Pipelined 2-phase multi-UE GPU PDCCH batching
          • Periodic per-UE PHY/MAC telemetry updates (~50 ms) to /oai_oru_fd
```

### Module Organization
Custom functionality is isolated into dedicated files to keep upstream rebase surface minimal:

| Component | Files |
| :--- | :--- |
| **Shared SHM v3 & IPC primitives** | `openair1/PHY/oai_oru_fd_shm.h`, `openair1/PHY/oai_shm_common.h`, `openair1/PHY/gpu_alloc.h` |
| **O-RU FD-SHM server** | `executables/oru_fd_shm_server.c`, `executables/oru_fd_shm_server.h` (hooked from `executables/nr-oru.c`) |
| **UE FD-SHM transport & telemetry** | `executables/nr_ue_fd_shm.c` (hooked from `executables/nr-ue-fd.c` & `executables/nr-ue.c`) |
| **UE GPU PDCCH offload hooks** | `openair1/PHY/NR_UE_TRANSPORT/dci_nr_gpu.c` |
| **Unified GPU daemon** | `openair1/PHY/GPU_DAEMON/{CMakeLists.txt, gpu_daemon_common.h, fd_chanmod_worker.cu, pdcch_polar_worker.cu, pdsch_ldpc_worker.cu}` |
| **CUDA Polar & LDPC SHM clients** | `openair1/PHY/CODING/nrPolar_tools/nrPolar_cuda/*`, `openair1/PHY/CODING/nrLDPC_coding/nrLDPC_coding_cuda/*` |

---

## 2. Building

Build directory used in this workspace: `build-uesim` (Ninja, `RelWithDebInfo`, `CMAKE_CUDA_ARCHITECTURES=121` for GB10; adjust `-DCMAKE_CUDA_ARCHITECTURES` for other GPUs).

```bash
cd /path/to/openairinterface5g

# Configure (if build-uesim does not already exist)
cmake -B build-uesim -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DENABLE_CUDA=ON

# Build all required targets
cmake --build build-uesim -j16 --target \
  nr-oru \
  nr-uesoftmodem \
  oai_gpu_daemon \
  ldpc_cuda \
  polar_cuda \
  oai_usrpdevif
```

Key artifacts in `build-uesim/`:
- `nr-oru` — OAI O-RU 7.2x binary
- `nr-uesoftmodem` — OAI NR UE binary
- `oai_gpu_daemon` — Unified GPU daemon (DL/UL FD channel emulation + PDCCH Polar + PDSCH LDPC)
- `libldpc_cuda.so`, `libpolar_cuda.so` — CUDA SHM client libraries loaded via `--loader.ldpc.shlibversion _cuda --loader.polar.shlibversion _cuda` (they connect automatically to `/dev/shm/oai_ldpc_gpu` and `/dev/shm/oai_polar_gpu`)

---

## 3. Runtime Control & Telemetry API (`/dev/shm/oai_oru_fd`, FD-SHM v3)

The O-RU, GPU daemon, and UEs expose a lock-free, zero-restart runtime control and telemetry interface over POSIX shared memory (`/dev/shm/oai_oru_fd`), defined in `openair1/PHY/oai_oru_fd_shm.h` (`OAI_FD_SHM_MAGIC = 0x4F414946`, `OAI_FD_SHM_VERSION = 3`). Any external tool (C/C++, Python `mmap`/`ctypes`, etc.) can attach to this segment to inspect cell geometry, read live PHY/MAC/GPU telemetry, and modify per-UE DL/UL channel conditions on the fly.

### 3.1 Attachment & Dynamic Layout Protocol
1. Open `/oai_oru_fd` with `shm_open(OAI_FD_SHM_NAME, O_RDWR, 0)` (or `O_RDONLY` for telemetry-only monitoring).
2. Map the fixed header (`sizeof(oai_fd_shm_header_t)`) and verify:
   - `hdr->magic == OAI_FD_SHM_MAGIC` (`0x4F414946`)
   - `hdr->version == OAI_FD_SHM_VERSION` (`3`)
   - `hdr->running == 1`
3. Remap the region you need:
   - **Control + telemetry only (lightweight, <1 MiB):** map `hdr->off_ue_meta + hdr->max_ues * sizeof(oai_fd_ue_meta_t)` bytes.
   - **Full mapping (including IQ grids):** map `hdr->total_size` bytes.
4. Watch `hdr->running` and `hdr->epoch` to detect an O-RU shutdown or restart (re-open and re-map if `epoch` changes).

Cell geometry and daemon readiness fields in `oai_fd_shm_header_t`:
- `n_rb_dl`, `n_rb_ul`, `n_sc_dl`, `n_sc_ul`, `sc_stride`, `ofdm_symbol_size`, `slots_per_frame`, `symbols_per_slot`, `prach_msg1_start`, `pci`, `max_ues`
- `chanmod_enabled`, `chanmod_daemon_ready`, `ul_chanmod_ready`

Active UEs are discovered by scanning `ue_id` in `[0, hdr->max_ues)` using `oai_fd_ue_meta(base, hdr, ue_id)` (`base + hdr->off_ue_meta + ue_id * sizeof(oai_fd_ue_meta_t)`) where `meta->state == OAI_FD_UE_ACTIVE` (`1`), identified by `meta->pid` and `meta->telem.imsi`.

### 3.2 Live Per-UE Channel Control (`oai_fd_ue_meta_t.chan` / `oai_fd_chan_cfg_t`)
`oai_gpu_daemon` reads `meta->chan` every slot for every active UE; updates take effect on the next slot with zero process restart. Write all desired fields first, then atomically increment `cfg_seq` (`__atomic_add_fetch(&meta->chan.cfg_seq, 1, __ATOMIC_RELEASE)`).

| Field | Type | Values / Units | Runtime Effect |
| :--- | :--- | :--- | :--- |
| `chan_model` | `uint32_t` | `0`=`NONE`, `1`=`AWGN`, `2`=`TDL_A`, `3`=`TDL_B`, `4`=`TDL_C` | DL channel fading model (`0` = ideal unity gain) |
| `snr_db` | `float` | dB (e.g., `-5.0`..`40.0`) | Target DL SNR for AWGN injection |
| `pathloss_db` | `float` | dB (`0.0` = unity gain) | DL pathloss attenuation (ramping emulates mobility/fading/RLM) |
| `delay_spread_ns` | `float` | ns (e.g., `30`, `100`, `300`) | RMS delay spread for TDL-A/B/C tap scaling |
| `doppler_hz` | `float` | Hz (e.g., `5`, `30`, `100`) | Max Doppler shift (Jakes time-varying fading) |
| `rng_seed` | `uint32_t` | arbitrary seed | Deterministic per-UE fading/noise PRNG seed |
| `ul_chan_model` | `uint32_t` | `0`=`NONE`, `1`=`AWGN`, `2`=`TDL_A`, `3`=`TDL_B`, `4`=`TDL_C` | UL channel fading model (`0` = ideal unity gain) |
| `ul_snr_db` | `float` | dB (`<= 0` disables UL noise) | UL AWGN SNR injected by GPU UL combiner |
| `ul_pathloss_db` | `float` | dB (`0.0` = unity gain) | UL pathloss attenuation |
| `ul_timing_offset_ns` | `float` | ns | Fractional UL timing offset (frequency-domain phase ramp) |
| `ul_cfo_hz` | `float` | Hz | UL carrier frequency offset |
| `dl_sleep` | `uint32_t` | `0` or `1` | When `1`, `oai_gpu_daemon` skips DL chanmod for this UE (DRX/idle sleep) |
| `cfg_seq` | `uint32_t` | monotonic counter | Bump with release semantics after modifying channel fields |

### 3.3 Live Telemetry Readback
- **Per-UE Telemetry (`oai_fd_ue_meta_t.telem` / `oai_fd_ue_telemetry_t`, updated ~50 ms by `nr_ue_fd_shm.c`):**
  - `seq` (monotonic update counter), `imsi[16]` (null-terminated IMSI), `crnti`, `mac_state`, `ssb_rsrp_dbm`, `ssb_sinr_db`, `dlsch_rx`, `dlsch_err`, `dlsch_fer`, `timing_advance`, `ul_tx_slots`, `last_update_ns` (`CLOCK_MONOTONIC`).
  - Per-UE `nrL1_UE_stats_thread` file logging is disabled in FD-SHM mode to avoid `nrL1_UE_stats-*.log` clutter.
- **GPU Daemon Telemetry (`oai_fd_shm_header_t.daemon_telem` / `oai_fd_daemon_telemetry_t`, updated ~1 s by `oai_gpu_daemon`):**
  - `active_ues`, `chanmod_dl_gpu_us`, `chanmod_dl_tot_us`, `chanmod_ul_gpu_us`, `pdcch_gpu_us`, `pdcch_avg_ues`, `pdcch_batches_sec`, `ldpc_avg_us`, `ldpc_cbs_sec`, `last_update_ns`.

### 3.4 Minimal C Control Example
```c
#include <fcntl.h>
#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>
#include "openair1/PHY/oai_oru_fd_shm.h"

int main(void) {
  int fd = shm_open(OAI_FD_SHM_NAME, O_RDWR, 0);
  oai_fd_shm_header_t *hdr = mmap(NULL, sizeof(*hdr), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (hdr->magic != OAI_FD_SHM_MAGIC || hdr->version != OAI_FD_SHM_VERSION || !hdr->running)
    return 1;

  size_t ctrl_len = hdr->off_ue_meta + (size_t)hdr->max_ues * sizeof(oai_fd_ue_meta_t);
  munmap(hdr, sizeof(*hdr));
  void *base = mmap(NULL, ctrl_len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  hdr = (oai_fd_shm_header_t *)base;

  for (uint32_t u = 0; u < hdr->max_ues; u++) {
    oai_fd_ue_meta_t *m = oai_fd_ue_meta(base, hdr, u);
    if (m->state != OAI_FD_UE_ACTIVE) continue;

    /* Read live UE telemetry */
    printf("UE %u (%s) C-RNTI=0x%04x RSRP=%d dBm SINR=%.1f dB\n",
           u, m->telem.imsi, m->telem.crnti, m->telem.ssb_rsrp_dbm, m->telem.ssb_sinr_db);

    /* Apply a live DL+UL channel update (takes effect next slot) */
    m->chan.chan_model          = OAI_FD_CHAN_TDL_C;
    m->chan.snr_db              = 18.0f;
    m->chan.pathloss_db         = 6.0f;
    m->chan.delay_spread_ns     = 100.0f;
    m->chan.doppler_hz          = 30.0f;
    m->chan.ul_chan_model       = OAI_FD_CHAN_TDL_C;
    m->chan.ul_snr_db           = 20.0f;
    m->chan.ul_pathloss_db      = 6.0f;
    m->chan.ul_timing_offset_ns = 100.0f;
    __atomic_add_fetch(&m->chan.cfg_seq, 1U, __ATOMIC_RELEASE);
  }
  munmap(base, ctrl_len);
  close(fd);
  return 0;
}
```

---

## 4. Environment Variables

### `nr-oru`
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `OAI_ORU_FD_SHM=1` | `0` | Enable zero-FFT frequency-domain POSIX SHM v3 bridge (`/dev/shm/oai_oru_fd`) |
| `OAI_FD_CHANMOD=1` | `0` | Enable GPU per-UE DL + UL channel emulation via `oai_gpu_daemon` |
| `OAI_FD_MAX_UES` | `384` | Maximum UE slots allocated in `/dev/shm/oai_oru_fd` (up to `384`) |
| `OAI_FD_PCI` | `0` | Physical Cell ID advertised in `oai_fd_shm_header_t.pci` |

### `nr-uesoftmodem`
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `OAI_ORU_FD_SHM=1` | `0` | Attach to `/dev/shm/oai_oru_fd` instead of RF/time-domain I/Q |
| `CUDA_VISIBLE_DEVICES=""` | — | Prevent `nr-uesoftmodem` processes from creating per-process CUDA contexts (saves ~300 MiB/proc) |
| `OAI_FD_CHAN_MIX=1` | `0` | Assign heterogeneous per-UE 3GPP TDL-A/B/C + Doppler + SNR profiles automatically |
| `OAI_FD_CHAN_MODEL` | `none` | Initial DL channel model override: `none`/`ideal`, `awgn`, `tdl-a`, `tdl-b`, `tdl-c` |
| `OAI_FD_SNR_DB` | `30.0` | Initial DL SNR in dB (e.g., `15`, `20`, `25`) |
| `OAI_FD_PATHLOSS_DB` | `0.0` | Initial DL pathloss in dB (`0` = unity gain) |
| `OAI_FD_DS_NS` | `100.0` | Initial RMS delay spread in ns (e.g., `30`, `100`, `300`) |
| `OAI_FD_DOPPLER_HZ` | `5.0` | Initial max Doppler shift in Hz (e.g., `5`, `30`, `100`) |
| `OAI_POLAR_SHM_NAME` | `/oai_polar_gpu` | Optional override for the Polar GPU SHM segment name |

---

## 5. Host Prerequisites & Fronthaul Configuration

### 5.1 Open Fronthaul Link (Local `veth` or Physical NIC)
For local loopback testing between an O-DU/gNB and `nr-oru`, create a `veth` pair with matching MAC addresses:
```bash
sudo ip link add ocudu_du type veth peer name oai_oru
sudo ip link set ocudu_du address 02:00:00:00:00:01 mtu 9000 up
sudo ip link set oai_oru  address 02:00:00:00:00:02 mtu 9000 up
```
For a remote gNB/O-DU on another host, point `oru.conf` at the physical fronthaul NIC and match `du_mac_addr` / `ru_mac_addr` / VLAN / MTU 9000.

### 5.2 Bandwidths (`20–100 MHz`), Antennas (`1T1R–4T4R`), & BFP9 Compression
- **Bandwidth (`20` / `40` / `60` / `80` / `100 MHz`):** Match `tx_bw`/`rx_bw` in `oru.conf`, `channel_bandwidth_MHz` in the gNB config, and `-r` on `nr-uesoftmodem`. For n78 (`dl_arfcn = 640000`, `3600 MHz`, `30 kHz` SCS), compute `--ssb` from `dl_ssb_arfcn`:
  ```bash
  SSB_SC=$(( (dl_ssb_arfcn - 640000) / 2 + N_RB * 6 - 120 ))
  ```
  Reference n78 (`3600 MHz`) values: `20 MHz` (`-r 51 --ssb 10`), `40 MHz` (`-r 106 --ssb 4`), `60 MHz` (`-r 162 --ssb 148`), `80 MHz` (`-r 217 --ssb 190`), `100 MHz` (`-r 273 --ssb 190`).
- **Multi-Antenna O-RU (`2T2R` / `4T4R`):** Set `nb_tx`/`nb_rx` and `prach_eaxc_offset` (`2` or `4`) in `oru.conf`, and match `nof_antennas_dl`/`nof_antennas_ul` and `dl_port_id`/`ul_port_id`/`prach_port_id` (`[0,1]`/`[2,3]` for 2T2R; `[0,1,2,3]`/`[4,5,6,7]` for 4T4R) in the gNB config.
- **O-RAN 7.2x BFP9 Compression:** Set `comp_type = "bfp"` in `oru.conf`, and on OCUDU `gnb` set dynamic `udCompHdr` (`enable_dl_static_compr_hdr: false`, `enable_ul_static_compr_hdr: false`), `dl_compr: [bfp, 9]`, `ul_compr: [bfp, 9]`, `compr_method_prach: bfp`, `compr_bitwidth_prach: 9`. Verified on 2T2R with 0% ping loss.

### 5.3 5G Core Network (OAI CN5G via Docker)
- For >250 UEs, widen the `oai` DNN IP pool (e.g., `10.0.0.0/22`) and provision subscribers in MySQL `oai_db` (`001010000000001`..`001010000000384`).
- **Restart rule between runs:** Always restart `oai-nrf` first, then restart **all** 6 NFs (`oai-udr oai-udm oai-ausf oai-amf oai-smf oai-upf`) so SMF IP leases reset and NFs re-register with NRF (otherwise AMF rejects UEs with `Illegal_UE`):
  ```bash
  docker restart oai-nrf >/dev/null && sleep 2
  docker restart oai-udr oai-udm oai-ausf oai-amf oai-smf oai-upf >/dev/null && sleep 6
  ```

---

## 6. Step-by-Step Launch Procedure

### Recommended CPU Pinning (DGX Spark 20-core: `0-4,10-14` A725 + `5-9,15-19` X925)
- `nr-oru`: cores `10-12` (`nice -n -10`)
- `oai_gpu_daemon`: cores `9,15` (`nice -n -10`)
- `gnb` (if co-located): cores `5-8` (`nice -n -10`, at least 4 performance cores)
- `nr-uesoftmodem` groups: cores `0-4,13-14,16-19` (11 cores)

### 6.1 Start O-RU, GPU Daemon, and gNB (in strict order)
```bash
OAI_BUILD=/path/to/openairinterface5g/build-uesim
export LD_LIBRARY_PATH="${OAI_BUILD}:${LD_LIBRARY_PATH:-}"

# 1. Start OAI O-RU (creates /dev/shm/oai_oru_fd)
sudo --preserve-env=LD_LIBRARY_PATH OAI_ORU_FD_SHM=1 OAI_FD_CHANMOD=1 \
  nice -n -10 taskset -c 10-12 stdbuf -oL -eL "${OAI_BUILD}/nr-oru" -O oru.conf > oru.stdout 2>&1 &
sleep 1

# 2. Start Unified GPU Daemon (maps /oai_oru_fd zero-copy; creates /oai_polar_gpu and /oai_ldpc_gpu)
sudo nice -n -10 taskset -c 9,15 "${OAI_BUILD}/oai_gpu_daemon" > gpu.log 2>&1 &
sleep 1

# 3. Start O-RAN 7.2x gNB (local or remote)
sudo nice -n -10 taskset -c 5-8 stdbuf -oL -eL /path/to/gnb -c gnb_ofh.yml > gnb.stdout 2>&1 &
sleep 4
```

### 6.2 Launch Multi-UE Groups
Each `nr-uesoftmodem` process runs `K` UEs (`K <= 16`, bounded by `LDPC_SHM_MAX_HARQ = 512 = 16 × 32`) inside its own Linux network namespace (`ueg<G>`):

```bash
sudo ip netns add ueg1 2>/dev/null || true
sudo ip netns exec ueg1 ip link set dev lo up

sudo LD_LIBRARY_PATH="${OAI_BUILD}" \
  OAI_ORU_FD_SHM=1 OAI_FD_CHAN_MIX=1 CUDA_VISIBLE_DEVICES="" \
  ip netns exec ueg1 taskset -c 0-4,13-14,16-19 \
  setpriv --bounding-set=-sys_nice --inh-caps=-sys_nice --ambient-caps=-sys_nice \
  "${OAI_BUILD}/nr-uesoftmodem" \
    -O /tmp/ue_grp_1.conf \
    --num-ues 8 \
    -r 51 --numerology 1 --band 78 -C 3600000000 --ssb 10 \
    --uecap_file /path/to/uecap_ocudu_n78.xml \
    --loader.ldpc.shlibversion _cuda \
    --loader.polar.shlibversion _cuda \
    --num-dl-actors 0 --num-ul-actors 0
```

> **Note on `setpriv`:** Dropping `CAP_SYS_NICE` prevents UE threads from requesting RT priority and starving `nr-oru`/`gnb`.
> **Note on `K > 1` RAM:** `nr-uesoftmodem` skips `mlockall()` when `NB_UE_INST > 1`, reducing RSS from ~364 MiB/UE (`K=1`) to **20–29 MiB/UE** (`K=4..8` at 20 MHz).

### 6.3 Verify Attachment, Data Plane, & GPU Telemetry
```bash
# Count PDU-attached UEs in group 1
sudo ip netns exec ueg1 ip -4 addr show | grep -c "inet 10\."

# Ping UPF / external DN from UE 1 in group 1
sudo ip netns exec ueg1 ping -I oaitun_ue1 -c 5 192.168.70.135

# Inspect GPU daemon telemetry
grep -E "CHANMOD|GPU_DAEMON|LDPC|POLAR" gpu.log | tail -n 10
```

### 6.4 Clean Shutdown
```bash
sudo pkill -INT -x nr-uesoftmodem 2>/dev/null || true
sleep 1
sudo pkill -9 -x nr-uesoftmodem 2>/dev/null || true
sudo pkill -INT -x "oai_gpu_daemon|nr-oru|gnb" 2>/dev/null || true
sleep 1
sudo pkill -9 -x "oai_gpu_daemon|nr-oru|gnb" 2>/dev/null || true
```

---

## 7. Reference Scaling Results (DGX Spark, Per-UE GPU TDL-A/B/C + Doppler + AWGN)

### 7.1 UE Count Scaling (`20 MHz`, `1T1R`, `K=8`)

| Tier | Config | Attached | UE CPU/UE | UE RSS/UE | GPU Util | `[CHANMOD]` DL GPU / Total | Host Idle |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **64 UEs** | `K=8` (8 procs) | **64 / 64** | 1.82% | 20.4 MiB | 18% | 26.4 / 32.4 µs | 83.9% |
| **128 UEs** | `K=8` (16 procs) | **128 / 128** | 1.99% | 20.9 MiB | 42% | 45.0 / 57.7 µs | 78.3% |
| **192 UEs** | `K=8` (24 procs) | **192 / 192** | 2.04% | 21.3 MiB | 50% | 62.8 / 82.4 µs | 69.6% |
| **256 UEs** | `K=8` (32 procs) | **256 / 256** | 2.01% | 21.7 MiB | 60% | 84.7 / 110.3 µs | 58.7% |
| **320 UEs** | `K=8` (40 procs) | **320 / 320** | 2.00% | 22.1 MiB | 68% | 104.9 / 135.7 µs | 47.4% |
| **384 UEs** | `K=8` (48 procs) | 322 / 384* | 1.80% | 22.5 MiB | 73% | 125.8 / 162.6 µs | 43.8% |

*\*At 322+ UEs, the bottleneck shifts from OAI/GPU to the co-located OCUDU `gnb` FAPI/MAC scheduler (`Real-time failure in FAPI: Received late DL_TTI.request`).*

### 7.2 Bandwidth Scaling (`64 UEs`, `K=4`, `1T1R`, `20 → 100 MHz`)

| Bandwidth (PRB) | Attached | `gnb` CPU | `nr-oru` CPU | `nr-ue` CPU/UE | `nr-ue` RSS/UE | `gpu_daemon` | GPU Util | `[CHANMOD]` DL GPU / Total | Host Idle |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **20 MHz** (51) | **64/64** | 66.7% | 224.3% | 2.75% | 27.9 MiB | 62.1% | 27% | 26.4 / 38.2 µs | 82.9% |
| **40 MHz** (106) | **64/64** | 72.3% | 228.4% | 3.01% | 39.0 MiB | 65.3% | 32% | 42.6 / 54.3 µs | 81.3% |
| **60 MHz** (162) | **64/64** | 78.7% | 231.8% | 3.14% | 46.1 MiB | 69.8% | 36% | 62.4 / 74.1 µs | 79.7% |
| **80 MHz** (217) | **64/64** | 83.8% | 235.4% | 3.36% | 61.3 MiB | 74.6% | 39% | 79.8 / 91.1 µs | 78.0% |
| **100 MHz** (273) | **64/64** | 87.1% | 238.7% | 3.37% | 67.7 MiB | 76.9% | 43% | 99.9 / 111.4 µs | 73.4% |

### 7.3 O-RU Antenna Scaling (`64 UEs`, `K=4`, `20 MHz`, 1T1R UEs)

| O-RU Antennas | Attached | `gnb` CPU | `nr-oru` CPU | `nr-ue` CPU/UE | `gpu_daemon` | GPU Util | `[CHANMOD]` DL GPU / Total | Host Idle |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1T1R** | **64/64** | 66.7% | 224.3% | 2.75% | 62.1% | 27% | 26.4 / 38.2 µs | 82.9% |
| **2T2R** | **64/64** | 73.0% | 229.9% | 2.83% | 60.1% | 26% | 26.3 / 39.0 µs | 81.6% |
| **4T4R** | **64/64** | 83.9% | 234.6% | 2.80% | 58.7% | 23% | 26.5 / 38.9 µs | 81.6% |

### 7.4 Active Data Plane Load (`64 Attached UEs`, `K=4`, `20 MHz`, `iperf3` TCP)

| Direction | Active UEs | Aggregate Throughput | `gnb` CPU | `nr-ue` (64 UEs) | `gpu_daemon` | GPU Util | `[LDPC]` avg |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Idle | 0 | — | 65.9% | 173.2% | 59.6% | 25% | — |
| DL TCP | 1 / 2 / 8 | 16.9 / 22.4 / **27.9 Mbps** | 79–86% | 182–192% | 89–103% | 44–50% | 144–168 µs |
| DL TCP | 16 / 32 / 64 | 21.4 / 14.9 / 14.0 Mbps | 91–100% | 215–229% | 116–119% | 51–55% | 116–119 µs |
| UL TCP | 2 / 8 / 16 | 13.9 / 19.5 / 27.7 Mbps | 79–85% | 173–194% | 58–60% | 29–32% | 117–126 µs |
| UL TCP | 32 / 64 | 28.8 / **30.3 Mbps** | 87–88% | 207–217% | 60–63% | 32–34% | 115–120 µs |

*Use `iperf3 -B <ue_ip> --bind-dev oaitun_ue<u>` to target individual UEs inside a multi-UE netns (`K > 1`).*
*UL GPU channel emulation (`fd_chanmod_ul_kernel`) adds ~7.1 µs GPU time per UL slot.*

---

## 8. Known Gotchas & Troubleshooting

- **`Illegal_UE` on Registration:** `oai-nrf` was restarted without restarting `oai-udr`, `oai-udm`, and `oai-ausf`. Always restart all 6 NFs after `oai-nrf`.
- **OFH UL desync (`missed incoming User-Plane uplink messages`):** Caused by OS scheduling jitter starving `nr-oru` or `gnb`. Use `nice -n -10` on `nr-oru`, `oai_gpu_daemon`, and `gnb`, and isolate `nr-oru` / `gnb` onto dedicated cores.
- **`DL: No symbols processed in this window` in `nr-oru`:** Expected and normal when `OAI_ORU_FD_SHM=1` is enabled (the DL IFFT worker thread is intentionally bypassed).
- **`K > 16` UEs per process:** Do not exceed `K=16` without increasing `LDPC_SHM_MAX_HARQ` (currently `512 = 16 UEs × 32 HARQ IDs`).
- **BFP9 OFH mismatch:** Ensure `enable_dl_static_compr_hdr: false` and `enable_ul_static_compr_hdr: false` are set on OCUDU `gnb` when `comp_type = "bfp"` is enabled in `oru.conf`.
- **Shell backgrounding pitfall:** Never combine `cd /dir && cmd &` on one line when launching daemons/UEs; put `cd` on its own line first.
