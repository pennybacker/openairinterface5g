# OAI O-RU + Zero-FFT FD-SHM + Unified GPU Daemon Multi-UE Stack

This branch (`feat/oru-ocudu-gpu-chanmod`, rebased onto `origin/develop`) implements a high-density, GPU-accelerated 5G NR multi-UE emulation stack connecting **OCUDU gNB** (O-RAN 7.2x Open Fronthaul) → **OAI `nr-oru`** → **Zero-FFT Frequency-Domain POSIX SHM** → **multi-UE `nr-uesoftmodem`** (`--num-ues K`) + **unified `oai_gpu_daemon`** (PDCCH Polar + PDSCH LDPC + per-UE GPU 3GPP TDL-A/B/C channel emulation).

On an NVIDIA DGX Spark (`aarch64`, 20 cores, GB10 `sm_121`, CUDA 13.0), this stack scales to **320 / 320 simultaneous PDU-attached UEs** (`K=8`, `68%` GPU, `2.00% CPU/UE`, `22.1 MiB/UE`, `47.4%` host idle) with per-UE 3GPP TDL-A/B/C + Jakes Doppler + AWGN channel emulation.

---

## 1. Architecture Overview

```
OCUDU gNB (O-RAN 7.2x OFH over veth ocudu_du <-> oai_oru)
   │  20 MHz / 51 PRB / 3600 MHz / mu=1 / DDDSU
   ▼
OAI nr-oru (OAI_ORU_FD_SHM=1 OAI_FD_CHANMOD=1)
   │  Bypasses DL/UL OFDM IFFT/FFT; writes raw DL frequency grid & reads summed UL grid
   ▼
/dev/shm/oai_oru_fd  (Zero-FFT Frequency-Domain POSIX SHM, 384 UE slots)
   ├──► oai_gpu_daemon (zero-copy cudaHostRegister on /oai_oru_fd)
   │      • fd_chanmod_dl_kernel: per-UE 3GPP TDL-A/B/C + Doppler + AWGN (once-per-slot H_{u,k})
   │      • pdcch_chest_llr_kernel + polar_daemon_fused_kernel: fused PDCCH DMRS chest,
   │        2-stage energy/coherence gating, Fast-SSC Polar SC + CRC24C
   │      • LDPC GPU worker (/dev/shm/oai_ldpc_gpu): multi-UE PDSCH LDPC decode
   └──► nr-uesoftmodem (--num-ues K, K=4 or K=8 per process, 1 netns per group)
          • Shared group thread (UE_fd_shm_group_thread)
          • Pipelined 2-phase multi-UE GPU PDCCH batching
          • Zero-copy PDCCH IQ from /oai_oru_fd + inline TX (zero-malloc)
```

### Branch Commit Stack (`origin/develop..HEAD`)
1. `e397d66179` — `nrUE`: per-slot CPU optimizations (inline `time_manager` tick, zero-memset `rxMsg`/`txMsg`, `pdsch_processing` early return)
2. `ef7a13a722` — `nrLDPC_cuda`: shared GPU daemon SHM client for multi-UE PDSCH LDPC decode
3. `f267710d21` — `nrPolar_cuda`: fused GPU PDCCH pipeline and unified `oai_gpu_daemon` (Polar + LDPC)
4. `8866139598` — `nr-oru` / `nrUE`: zero-FFT frequency-domain POSIX SHM bridge (`OAI_ORU_FD_SHM=1`)
5. `178033ac0f` — `oai_gpu_daemon`: zero-copy GPU frequency-domain per-UE channel emulation (`OAI_FD_CHANMOD=1`)
6. `41ae816a74` — Zero-copy PDCCH IQ from `/oai_oru_fd`, O(1) Polar param LUT, and zero-malloc inline TX
7. `248d55d82f` — `nrUE` FD-SHM: multi-UE per process (`--num-ues K`) via shared group thread
8. `c917d14d60` — Pipelined 2-phase multi-UE GPU PDCCH batching and 384-UE SHM capacity
9. `96d44ed30e` — `oai_gpu_daemon`: once-per-slot $H_{u,k}$ chanmod reuse and 2-stage PDCCH energy gating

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
- `oai_gpu_daemon` — Unified GPU daemon (PDCCH Polar + PDSCH LDPC + FD channel emulation)
- `libldpc_cuda.so`, `libpolar_cuda.so` — CUDA SHM client shlibs loaded via `--loader.ldpc.shlibversion _cuda --loader.polar.shlibversion _cuda`

---

## 3. Prerequisites & Host Setup

### 3.1 Open Fronthaul `veth` Pair (OCUDU gNB ↔ OAI O-RU)
Create the `veth` pair with matching MAC addresses (referenced in `gnb_ofh.yml` and `oru.conf`):

```bash
sudo ip link add ocudu_du type veth peer name oai_oru
sudo ip link set ocudu_du address 02:00:00:00:00:01 mtu 9000 up
sudo ip link set oai_oru  address 02:00:00:00:00:02 mtu 9000 up
```

### 3.2 5G Core Network (OAI CN5G via Docker)
- Ensure `oai-cn5g` containers (`mysql`, `oai-nrf`, `oai-udr`, `oai-udm`, `oai-ausf`, `oai-amf`, `oai-smf`, `oai-upf`) are running.
- For >250 UEs:
  - Widen the `oai` DNN IP pool in `oai-cn5g/conf/config.yaml` (e.g., `10.0.0.0/22` = 1,022 IPs).
  - Provision subscribers in MySQL `oai_db` (`001010000000001`..`001010000000384`, key `fec86ba6eb707ed08905757b1bb44b8f`, OPC `C42449363BBAD02B66D16BC975D77CC1`).
- **Important restart rule between runs:** Always restart `oai-nrf` first, then restart **all** NFs (`oai-udr oai-udm oai-ausf oai-amf oai-smf oai-upf`) so SMF IP leases are reset and AUSF/UDM/UDR re-register with NRF (otherwise AMF rejects UEs with `Illegal_UE`):

```bash
docker restart oai-nrf >/dev/null && sleep 2
docker restart oai-udr oai-udm oai-ausf oai-amf oai-smf oai-upf >/dev/null && sleep 6
```

### 3.3 OCUDU gNB Configuration (`gnb_ofh.yml`)
Key settings for 20 MHz / 51 PRB / 384-UE capacity:
- `ru_ofh`: `network_interface: ocudu_du`, `du_mac_addr: 02:00:00:00:00:01`, `ru_mac_addr: 02:00:00:00:00:02`, `ul_compr: [none, 16]`, `dl_compr: [none, 16]`
- `prach_frequency_start: 16` (must match `oru.conf` `prach_msg1_start = 16`)
- `sr_period_ms: 80`, `csi_rs_period: 80`, `nof_cell_sr_res: 12`, `nof_cell_csi_res: 12` (`32 × 12 = 384` UE PUCCH/CSI capacity)

---

## 4. Environment Variables

### `nr-oru`
| Variable | Purpose |
| :--- | :--- |
| `OAI_ORU_FD_SHM=1` | Enable zero-FFT frequency-domain POSIX SHM bridge (`/dev/shm/oai_oru_fd`) |
| `OAI_FD_CHANMOD=1` | Enable GPU per-UE DL channel emulation (hands raw DL grid to `oai_gpu_daemon`) |

### `nr-uesoftmodem`
| Variable | Purpose |
| :--- | :--- |
| `OAI_ORU_FD_SHM=1` | Attach to `/dev/shm/oai_oru_fd` instead of RF/time-domain I/Q |
| `OAI_POLAR_USE_DAEMON=1` | Offload PDCCH DMRS chest + Polar blind decoding to `oai_gpu_daemon` |
| `OAI_LDPC_USE_DAEMON=1` | Offload PDSCH LDPC decoding to `oai_gpu_daemon` |
| `CUDA_VISIBLE_DEVICES=""` | Prevent `nr-uesoftmodem` processes from creating per-process CUDA contexts (saves ~300 MiB/proc) |
| `OAI_FD_CHAN_MIX=1` | Assign heterogeneous per-UE 3GPP TDL-A/B/C + Doppler + SNR profiles automatically |
| `OAI_FD_CHAN_MODEL` | Explicit model override: `ideal`, `awgn`, `tdl-a`, `tdl-b`, `tdl-c` |
| `OAI_FD_CHAN_SNR_DB` | Explicit SNR in dB (e.g., `15`, `20`, `25`) |
| `OAI_FD_CHAN_PL_DB` | Explicit pathloss in dB (e.g., `0`, `6`) |
| `OAI_FD_CHAN_DS_NS` | Explicit RMS delay spread in ns (e.g., `30`, `100`, `300`) |
| `OAI_FD_CHAN_DOPPLER_HZ` | Explicit max Doppler shift in Hz (e.g., `5`, `30`, `100`) |

---

## 5. Step-by-Step Launch Procedure

### Recommended CPU Pinning (DGX Spark 20-core: `0-4,10-14` A725 + `5-9,15-19` X925)
- `nr-oru`: cores `10-12` (`nice -n -10`)
- `oai_gpu_daemon`: cores `9,15` (`nice -n -10`)
- `gnb` (OCUDU): cores `5-8` (`nice -n -10`) — needs at least 4 performance cores
- `nr-uesoftmodem` groups: cores `0-4,13-14,16-19` (11 cores)

### 5.1 Start the Infrastructure (in strict order)
```bash
OAI_BUILD=/home/pennybacker/ocudu-work/external/openairinterface5g/build-uesim
export LD_LIBRARY_PATH="${OAI_BUILD}:${LD_LIBRARY_PATH:-}"

# 1. Start OAI O-RU (creates /dev/shm/oai_oru_fd)
sudo --preserve-env=LD_LIBRARY_PATH OAI_ORU_FD_SHM=1 OAI_FD_CHANMOD=1 \
  nice -n -10 taskset -c 10-12 stdbuf -oL -eL "${OAI_BUILD}/nr-oru" -O oru.conf > oru.stdout 2>&1 &
sleep 1

# 2. Start Unified GPU Daemon (attaches zero-copy to /oai_oru_fd, creates /oai_polar_gpu and /oai_ldpc_gpu)
sudo nice -n -10 taskset -c 9,15 "${OAI_BUILD}/oai_gpu_daemon" > gpu.log 2>&1 &
sleep 1

# 3. Start OCUDU gNB
sudo nice -n -10 taskset -c 5-8 stdbuf -oL -eL /path/to/ocudu/build/apps/gnb/gnb -c gnb_ofh.yml > gnb.stdout 2>&1 &
sleep 4
```

### 5.2 Launch Multi-UE Groups
Each `nr-uesoftmodem` process runs `K` UEs (`K=4` or `K=8`; hard cap `K <= 8` due to `LDPC_SHM_MAX_HARQ = 256 = 8 * 32`) inside its own Linux network namespace (`ueg<G>`).

```bash
# Example: launch group 1 with K=8 UEs (IMSI 001010000000001..008) in netns ueg1
sudo ip netns add ueg1 2>/dev/null || true
sudo ip netns exec ueg1 ip link set dev lo up

sudo LD_LIBRARY_PATH="${OAI_BUILD}" \
  OAI_ORU_FD_SHM=1 OAI_POLAR_USE_DAEMON=1 OAI_LDPC_USE_DAEMON=1 \
  OAI_FD_CHAN_MIX=1 CUDA_VISIBLE_DEVICES="" \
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
> **Note on `K > 1` RAM:** `nr-uesoftmodem` skips `mlockall()` when `NB_UE_INST > 1`, reducing RSS from ~364 MiB/UE (`K=1`) to **22–29 MiB/UE** (`K=4..8`).

### 5.3 Verify Attachment & Data Plane
```bash
# Count PDU-attached UEs in group G
sudo ip netns exec ueg1 ip -4 addr show | grep -c "inet 10\."

# Ping UPF / core from UE 1 in group 1
sudo ip netns exec ueg1 ping -I oaitun_ue1 -c 5 192.168.70.135

# Inspect GPU daemon telemetry
grep -E "CHANMOD|GPU_DAEMON" gpu.log | tail -n 10
```

### 5.4 Clean Shutdown
```bash
sudo pkill -INT -x nr-uesoftmodem 2>/dev/null || true
sleep 1
sudo pkill -9 -x nr-uesoftmodem 2>/dev/null || true
sudo pkill -INT -x "oai_gpu_daemon|nr-oru|gnb" 2>/dev/null || true
sleep 1
sudo pkill -9 -x "oai_gpu_daemon|nr-oru|gnb" 2>/dev/null || true
```

### 5.5 Wider Bandwidths (20–100 MHz) & Multi-Antenna O-RU (`1T1R`–`4T4R`)
- `/dev/shm/oai_oru_fd` supports up to **100 MHz** (`273` PRBs, `OAI_FD_SHM_MAX_SC = 3280`, `N_fft = 4096`) and `1T1R` / `2T2R` / `4T4R` O-RU eAxC streams.
- When changing bandwidth (`channel_bandwidth_MHz` in `gnb_ofh.yml`, `tx_bw`/`rx_bw` in `oru.conf`, `-r` on `nr-uesoftmodem`), compute `--ssb` directly from `gnb`'s `dl_ssb_arfcn` log line (for `dl_arfcn = 640000`, `scs = 30 kHz`):
  ```bash
  SSB_SC=$(( (dl_ssb_arfcn - 640000) / 2 + N_RB * 6 - 120 ))
  ```
  Reference n78 (`3600 MHz`) values: `20 MHz` (`-r 51 --ssb 10`), `40 MHz` (`-r 106 --ssb 4`), `60 MHz` (`-r 162 --ssb 148`), `80 MHz` (`-r 217 --ssb 190`), `100 MHz` (`-r 273 --ssb 190`).
- For `2T2R` / `4T4R` O-RU: set `nof_antennas_dl`/`nof_antennas_ul` in `gnb_ofh.yml`, `nb_tx`/`nb_rx` and `prach_eaxc_offset` (`2` or `4`) in `oru.conf`, and `dl_port_id`/`ul_port_id`/`prach_port_id` (`[0,1]`/`[2,3]` for 2T2R; `[0,1,2,3]`/`[4,5,6,7]` for 4T4R).

---

## 6. Reference Scaling Results (DGX Spark, Per-UE GPU TDL-A/B/C + Doppler + AWGN)

### 6.1 UE Count Scaling (`20 MHz`, `1T1R`, `K=8`)

| Tier | Config | Attached | UE CPU/UE | UE RSS/UE | GPU Util | `[CHANMOD]` GPU / Total | Host Idle |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **64 UEs** | `K=8` (8 procs) | **64 / 64** | 1.82% | 20.4 MiB | 18% | 26.4 / 32.4 µs | 83.9% |
| **128 UEs** | `K=8` (16 procs) | **128 / 128** | 1.99% | 20.9 MiB | 42% | 45.0 / 57.7 µs | 78.3% |
| **192 UEs** | `K=8` (24 procs) | **192 / 192** | 2.04% | 21.3 MiB | 50% | 62.8 / 82.4 µs | 69.6% |
| **256 UEs** | `K=8` (32 procs) | **256 / 256** | 2.01% | 21.7 MiB | 60% | 84.7 / 110.3 µs | 58.7% |
| **320 UEs** | `K=8` (40 procs) | **320 / 320** | 2.00% | 22.1 MiB | 68% | 104.9 / 135.7 µs | 47.4% |
| **384 UEs** | `K=8` (48 procs) | 322 / 384* | 1.80% | 22.5 MiB | 73% | 125.8 / 162.6 µs | 43.8% |

*\*At 322+ UEs, the bottleneck shifts from OAI/GPU to OCUDU `gnb`'s FAPI/MAC scheduler (`Real-time failure in FAPI: Received late DL_TTI.request`).*

### 6.2 Bandwidth Scaling (`64 UEs`, `K=4`, `1T1R`, `20 → 100 MHz`)

| Bandwidth (PRB) | Attached | `gnb` CPU | `nr-oru` CPU | `nr-ue` CPU/UE | `nr-ue` RSS/UE | `gpu_daemon` | GPU Util | `[CHANMOD]` GPU / Total | Host Idle |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **20 MHz** (51) | **64/64** | 66.7% | 224.3% | 2.75% | 27.9 MiB | 62.1% | 27% | 26.4 / 38.2 µs | 82.9% |
| **40 MHz** (106) | **64/64** | 72.3% | 228.4% | 3.01% | 39.0 MiB | 65.3% | 32% | 42.6 / 54.3 µs | 81.3% |
| **60 MHz** (162) | **64/64** | 78.7% | 231.8% | 3.14% | 46.1 MiB | 69.8% | 36% | 62.4 / 74.1 µs | 79.7% |
| **80 MHz** (217) | **64/64** | 83.8% | 235.4% | 3.36% | 61.3 MiB | 74.6% | 39% | 79.8 / 91.1 µs | 78.0% |
| **100 MHz** (273) | **64/64** | 87.1% | 238.7% | 3.37% | 67.7 MiB | 76.9% | 43% | 99.9 / 111.4 µs | 73.4% |

### 6.3 O-RU Antenna Scaling (`64 UEs`, `K=4`, `20 MHz`, 1T1R UEs)

| O-RU Antennas | Attached | `gnb` CPU | `nr-oru` CPU | `nr-ue` CPU/UE | `gpu_daemon` | GPU Util | `[CHANMOD]` GPU / Total | Host Idle |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1T1R** | **64/64** | 66.7% | 224.3% | 2.75% | 62.1% | 27% | 26.4 / 38.2 µs | 82.9% |
| **2T2R** | **64/64** | 73.0% | 229.9% | 2.83% | 60.1% | 26% | 26.3 / 39.0 µs | 81.6% |
| **4T4R** | **64/64** | 83.9% | 234.6% | 2.80% | 58.7% | 23% | 26.5 / 38.9 µs | 81.6% |

### 6.4 Active Data Plane Load (`64 Attached UEs`, `K=4`, `20 MHz`, `iperf3` TCP)

| Direction | Active UEs | Aggregate Throughput | `gnb` CPU | `nr-ue` (64 UEs) | `gpu_daemon` | GPU Util | `[LDPC]` avg |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Idle | 0 | — | 65.9% | 173.2% | 59.6% | 25% | — |
| DL TCP | 1 / 2 / 8 | 16.9 / 22.4 / **27.9 Mbps** | 79–86% | 182–192% | 89–103% | 44–50% | 144–168 µs |
| DL TCP | 16 / 32 / 64 | 21.4 / 14.9 / 14.0 Mbps | 91–100% | 215–229% | 116–119% | 51–55% | 116–119 µs |
| UL TCP | 2 / 8 / 16 | 13.9 / 19.5 / 27.7 Mbps | 79–85% | 173–194% | 58–60% | 29–32% | 117–126 µs |
| UL TCP | 32 / 64 | 28.8 / **30.3 Mbps** | 87–88% | 207–217% | 60–63% | 32–34% | 115–120 µs |

*Use `iperf3 -B <ue_ip> --bind-dev oaitun_ue<u>` to target individual UEs inside a multi-UE netns (`K > 1`).*

---

## 7. Known Gotchas & Troubleshooting

- **`Illegal_UE` on Registration:** `oai-nrf` was restarted without restarting `oai-udr`, `oai-udm`, and `oai-ausf`. Always restart all 6 NFs after `oai-nrf`.
- **OFH UL desync (`missed incoming User-Plane uplink messages`):** Caused by OS scheduling jitter starving `nr-oru` or `gnb`. Use `nice -n -10` on `nr-oru`, `oai_gpu_daemon`, and `gnb`, and give `gnb` at least 4 performance cores (`5-8`).
- **`DL: No symbols processed in this window` in `nr-oru`:** Expected and normal when `OAI_ORU_FD_SHM=1` is enabled (the DL IFFT worker thread is intentionally bypassed).
- **`K > 8` UEs per process:** Do not exceed `K=8` without increasing `LDPC_SHM_MAX_HARQ` (currently `256 = 8 UEs × 32 HARQ IDs`).
- **Shell backgrounding pitfall:** Never combine `cd /dir && cmd &` on one line when launching daemons/UEs; put `cd` on its own line first.
