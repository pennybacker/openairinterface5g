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
sudo pkill -INT -x oai_gpu_daemon nr-oru gnb 2>/dev/null || true
sleep 1
sudo pkill -9 -x oai_gpu_daemon nr-oru gnb 2>/dev/null || true
```

---

## 6. Reference Scaling Results (DGX Spark, Per-UE GPU TDL-A/B/C + Doppler + AWGN)

| Tier | Config | Attached | UE CPU/UE | UE RSS/UE | GPU Util | `[CHANMOD]` GPU / Total | Host Idle |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **64 UEs** | `K=8` (8 procs) | **64 / 64** | 1.82% | 20.4 MiB | 18% | 26.4 / 32.4 µs | 83.9% |
| **128 UEs** | `K=8` (16 procs) | **128 / 128** | 1.99% | 20.9 MiB | 42% | 45.0 / 57.7 µs | 78.3% |
| **192 UEs** | `K=8` (24 procs) | **192 / 192** | 2.04% | 21.3 MiB | 50% | 62.8 / 82.4 µs | 69.6% |
| **256 UEs** | `K=8` (32 procs) | **256 / 256** | 2.01% | 21.7 MiB | 60% | 84.7 / 110.3 µs | 58.7% |
| **320 UEs** | `K=8` (40 procs) | **320 / 320** | 2.00% | 22.1 MiB | 68% | 104.9 / 135.7 µs | 47.4% |
| **384 UEs** | `K=8` (48 procs) | 322 / 384* | 1.80% | 22.5 MiB | 73% | 125.8 / 162.6 µs | 43.8% |

*\*At 322+ UEs, the bottleneck shifts from OAI/GPU to OCUDU `gnb`'s FAPI/MAC scheduler (`Real-time failure in FAPI: Received late DL_TTI.request`).*

---

## 7. Known Gotchas & Troubleshooting

- **`Illegal_UE` on Registration:** `oai-nrf` was restarted without restarting `oai-udr`, `oai-udm`, and `oai-ausf`. Always restart all 6 NFs after `oai-nrf`.
- **OFH UL desync (`missed incoming User-Plane uplink messages`):** Caused by OS scheduling jitter starving `nr-oru` or `gnb`. Use `nice -n -10` on `nr-oru`, `oai_gpu_daemon`, and `gnb`, and give `gnb` at least 4 performance cores (`5-8`).
- **`DL: No symbols processed in this window` in `nr-oru`:** Expected and normal when `OAI_ORU_FD_SHM=1` is enabled (the DL IFFT worker thread is intentionally bypassed).
- **`K > 8` UEs per process:** Do not exceed `K=8` without increasing `LDPC_SHM_MAX_HARQ` (currently `256 = 8 UEs × 32 HARQ IDs`).
- **Shell backgrounding pitfall:** Never combine `cd /dir && cmd &` on one line when launching daemons/UEs; put `cd` on its own line first.
