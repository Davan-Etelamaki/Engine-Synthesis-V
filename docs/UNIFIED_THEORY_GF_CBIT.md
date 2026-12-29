# Unified Inference Theory — `GF-CBIT v3.0`

> **Document Scope:** Public architecture, multi-SKU hardware physics, empirical v2 falsification ledger (`H1`–`H18`), cross-disciplinary governance rules, and ranked `v3.1` engineering roadmap for the Cross-Modal Gauge-Factored Certified Bandwidth-Optimal Inference Theory (`GF-CBIT v3.0`). Formal derivations and error bounds live in [UNIFIED_THEORY_PROOFS.md](UNIFIED_THEORY_PROOFS.md).
>
> **Provenance Discipline:** Every metric below is copied verbatim from raw hardware/probe logs (`sm_120a`, `sm_89`, `sm_87`, and NVMe `O_DIRECT`) or standalone analytical/discrete-event C11 drivers. Analytical controls (`H1`, `H2`), C11 simulators (`H13`, `H16`, `H17`), formula drivers (`H5`–`H8`, `H11`–`H12`), and unprobed hypotheses (`H3`) are explicitly labeled and are never conflated with full-checkpoint end-to-end LLM or diffusion runs.

---

## 1. Objective Function & Version Evolution

### 1.1 Evolution (`v1.2 → v2.0 → v3.0` v2 Post-Audit)

| Revision | Milestone | Key Outcomes |
|---|---|---|
| **`v1.2`** | Initial cross-disciplinary synthesis | Established 5-tier memory taxonomy; contained 11 math/ISA defects later closed in `v2.0`. |
| **`v2.0`** | Four Unifying Theorems & formal proofs | Replaced serial roofline sum with overlapped DAG critical-path + `M/G/1` (`M/G/c`) objective in physical seconds; closed 11/11 math/ISA defects; pre-registered `H1`–`H18`. |
| **`v3.0` (v2)** | **Empirical v2 falsification (`H1`–`H18`) + library gap-fill audit** | **Retires/revises 7 falsified or corrected items:** `H1` prior `0.644531` Regime B kill retracted after `G2` skew-symmetry fix + planted `low_rank_r2` (`0.250000`), `H2` `VarBal` null/worse JSD (despite in-sample `v_scale[d]`), `H4` always-on inline overhead (`5.7374%` on `4/188` SMs), `H9` `v2.0` `L*` estimates + real `sm_89` FP8 kernel (`324.55 / 288.42`) + `counts_ev` `<1%` at `>=100 us/layer` GEMM, `H10` `bf16_ring` (`max_abs=3.637e+02`) & realistic `fp32_hoisted` vs already-hoisted `fp64_hoisted` (`2.338x–2.596x`, NOT `11x`), `H13` equal-work stable trade-off (`p99 -62.49%`, `goodput -19.61%`) & monomial `VIF=17.932`, and `H15` 1D `4 KiB`/row TMA/DSMEM (`47/48` & `48/48 <= 1.0`, independent parity). **Confirms:** `H14` NVMe `O_DIRECT` cliff (`87.430x`), `H16` directional GDN>KV asymmetry, `H17` `RLS lambda=0.96` + bounded-`[0,1]` `ADWIN` (`6` resets, `7.94x` vs cum-RLS on hard shock), and **`H18` Jetson Orin Nano Super 8GB (`sm_87`, `25W`) boosted UMA ceiling (`98.11 GB/s`)**. |

### 1.2 Overlapped Critical-Path Roofline + `M/G/c` Objective

Inference is modeled across memory tiers $\tau \in \{0:\text{Reg},\,1:\text{SMEM/L2},\,2:\text{HBM/GDDR/LPDDR},\,3:\text{Host RAM/PCIe},\,4:\text{NVMe SSD}\}$:

$$\min_{\mathcal{C},\,\Pi,\,\mathcal{T},\,\pi,\,(k,L_{\text{chunk}})} \; \mathbb{E}\!\left[\max_{g \in \mathcal{G}_{\text{overlap}}}\sum_{\tau \in g}\Bigl(t_{\text{stage},\tau} + L_{\tau}^{\text{unhidden}} N_{\tau}^{\text{unhidden}}\Bigr)\right] \;+\; W_q^{\text{M/G/}c}(\rho,\,C_s^2,\,c)$$

Every term is in **seconds**:

$$t_{\text{stage},\tau} = \begin{cases} \max\!\left(\dfrac{B_\tau}{BW_\tau^{\text{eff}}},\; \dfrac{F_\tau}{\eta_{\text{TC},\tau}\,P_\tau^{\text{peak}}}\right), & \tau \in \{0, 1, 2\}, \\[8pt] \dfrac{B_\tau}{BW_\tau^{\text{eff}}(\text{QD}, B_{\text{slab}})}, & \tau \in \{3, 4\}. \end{cases}$$

Here $\rho = \lambda\,\mathbb{E}[T_{\text{service}}]/c < 1$ and $C_s^2 = \mathrm{Var}(T_{\text{service}})/\mathbb{E}[T_{\text{service}}]^2$. At $c=1$, $W_q$ is exact Pollaczek-Khinchine; for $c>1$, it uses Allen-Cunneen (Proof 1 in [UNIFIED_THEORY_PROOFS.md](UNIFIED_THEORY_PROOFS.md)).

### 1.3 Hard Feasibility Constraints

1. **Coupled UMA Bus (`sm_87`):** On integrated SoCs (`cudaDevAttrIntegrated == 1`), CPU/DMA and GPU share one LPDDR5 controller: $(B_{\text{T2}} + B_{\text{T3}})/\Delta t = r_{\text{T2}} + r_{\text{T3}} \le BW_{\text{shared}}^{\text{eff}}$. Use measured boosted ceilings (`98.11 GB/s` on Jetson Orin Nano Super 8GB at `25W`; `204.8 GB/s` spec on Jetson AGX Orin 64GB) — never pre-boost `cudaDeviceGetAttribute` EMC clocks (`918,000 kHz` yields an invalid `29.38 GB/s`).
2. **Distortion & Support-Disjointness Floor:** Require $\mathrm{JSD}_{\text{nats}}(p_{\text{exact}}, p_{\mathcal{C}}) \le \varepsilon_{\text{JSD}}$ (base-$e$ nats) **paired with** $\mathrm{TV}$, `rel_l2`, or Wasserstein-1 ($W_1$) whenever hard top-$k$/MoE pruning creates disjoint supports (where `JSD` saturates flat at $\ln 2 \approx 0.693147$ nats; Proof 3.5), plus $\rho(T) < 1$.
3. **Device-Wide `O(1)` Arena & L2 Working-Set Cap:** Keep $\sum_{s\le S_{\text{cap}}} W_{\text{scratch}}(s) \le W_{\text{dev\_cap}}$ (tiling scores past `16.76M` tokens). On Jetson Orin Nano Super (`2 MiB` L2, `3/8` persist cap = `768 KiB`), active KV + working tiles fit in L2 only up to `4,096` FP16 KV tokens (`H_kv=1, D=128`) or `512` tokens (`H_kv=8, D=128`) before subtracting weights/activations.
4. **Endurance, Thermal & Exact Commit Soundness:** Calibrate TBW rate limits against **SSD FTL/NAND SMART write counters** (host block-layer write amplification is blind to NAND garbage collection), enforce `STACK:0 LOCAL:0`, monitor active power throttling (observed NVML `0x0000000000000004` `SwPowerCap` at `388.59 W` on `sm_120a`), and key commit/rollback by the full transitive input closure.

---

## 2. Multi-SKU Silicon Physics (`sm_120a`, `sm_89`, `sm_87`)

### 2.1 Five-SKU Reference & Measured v2 Calibration Table

| Parameter | RTX PRO 6000 Blackwell Workstation (`sm_120a`) | RTX 5090 (`sm_120a`) | RTX 4090 (`sm_89`) | Jetson AGX Orin 64GB (`sm_87`, spec) | Jetson Orin Nano Super 8GB (`sm_87`, `H18`) |
|---|---:|---:|---:|---:|---:|
| **SMs** | `188` | `170` | `128` | `16` | `8` |
| **Memory (usable / nominal) / Bus / UMA** | `95.01` / `96 GiB` (`102,012,944,384` B) GDDR7 / `512b` / `0` | `32 GiB` GDDR7 / `512b` / `0` | `23.59` / `24 GiB` (`25,334,448,128` B) GDDR6X / `384b` / `0` | `64 GiB` LPDDR5 / `256b` / `1` | `7.37` (`7546 MiB`) / `8 GiB` (`7,912,505,344` B) / `128b` / `1` |
| **L2 Cache / `3/8` Persist Cap** | `128 MiB` / `l2_arena=32 MiB` | `96 MiB` / `l2_arena=24 MiB` | `72 MiB` / `persist=8 MiB` | `4 MiB` / `1.5 MiB` (trunc. `l2_arena_mib=1` in `kv_sku_pthfa.cu:497`) | `2 MiB` / `768 KiB` (`l2_arena_mib=0`) |
| **Max SMEM Opt-In / Block** | `99 KiB` (`101,376` B) | `99 KiB` (`101,376` B) | `99 KiB` (`101,376` B) | `163 KiB` (`166,912` B) | `163 KiB` (`166,912` B) |
| **Max SMEM / SM** | `100 KiB` (`102,400` B) | `100 KiB` (`102,400` B) | `100 KiB` (`102,400` B) | `164 KiB` (`167,936` B) | `164 KiB` (`167,936` B) |
| **T2 Peak BW (Spec / Formula)** | `1,800` / `1,792.13 GB/s` | `1,792 GB/s` | `1,008` / `1,008.10 GB/s` | `204.8 GB/s` (shared) | `102.4 GB/s` spec (pre-boost `918 MHz` = bogus `29.38`) |
| **Measured DRAM / Boosted BW** | `1,579.18` R / `1,588.75` W (`H9` v2) | Unprobed | `872.22` R / `899.29` W (`H9` v2) | Unprobed | `89.47` R (`25%` stnp) / `98.11` `sum_gbs` (`25W`) |
| **Measured L2 Peak BW** | `4,622.46 GB/s` (`64 MiB` W) | Unprobed | `2,351.07 GB/s` (`32 MiB` W) | Unprobed | `674.04` (`1.5 MiB`, `50% stnp`) / `384.78` (`3.5 MiB`, `25% memcpy`) |
| **FP16/BF16 TC (Spec / Meas `M=8192`)** | `503.8 (f32 acc)` / `476.05 TF` (`eta=0.9449`) | `209.5 / 419.0 TF` (f32/f16 acc)* | `165.2 (f32 acc)` / `175.24 TF` (`eta=1.0608`)* | `~43.0 TF` (solver `42.6`) | No FP8/FP4 TC (`NV Power Mode: 25W`) |
| **FP8 TC Dense (Spec / Meas `M=8192`)** | `1,007.6` / `897.36 TF` (`eta=0.8906`) | `~419.1 / ~838.1 TF` | `330.3` / `346.91 TF` (`eta=1.0503`) | None | None |
| **FP4 TC Dense (Spec / Meas `M=8192`)** | `2,015.2` / `1,653.50 TF` (`eta=0.8205`) | `~1,676 TF` | None | None | None |
| **Phase-Split `L*(M=8192)` (`v2.0 → v3.0 v2`)** | `180/143 → 705.69 / 805.87` (`M=512: 521.35`, `M=1024: 773.14`) | Unprobed | `191/129 → 324.55 / 288.42` (`M=512: 437.17`, `M=1024: 348.96`) | N/A | N/A |
| **TMA / DSMEM / PDL / `tcgen05`** | Yes (non-mc) / Yes / Yes / No | Yes (non-mc) / Yes / Yes / No | No / No / No / No | No / No / No / No | No / No / No / No |

*\*Accumulator convention note: `src/scheduler/policy/placement_solver.v:8-83` stores FP16-accum `fp16_tflops` for `rtx_5090` (`419.0`) and `rtx_4090` (`330.3`), vs FP32-accum (`209.5`, `165.2`) above; `rtx_pro_6000` is `503.8` (f32 acc); `orin_nano_super_8g` lists `8192 MiB / 102.0 GB/s` vs measured `7546 MiB / 98.11 GB/s`.*

### 2.2 Architecture Capability & Microarchitectural Notes

- **`sm_120a` (Blackwell Workstation / Consumer):** Supports non-multicast TMA (`cp.async.bulk` + `mbarrier`), CTA Clusters/DSMEM (`mapa.shared::cluster`, `cluster_x=4` in repo kernels), Programmatic Dependent Launch (`griddepcontrol`, coordinated with `kernels/cuda/common/es_graph_switch_dma.cu`, `537` LOC), and warp-sync block-scaled `mma.sync.aligned.kind::mxf4nvf4.block_scale` (`UE4M3`, `SFVecSize=16`) / `kind::mxf4` (`UE8M0`, `SFVecSize=32`) / `kind::mxf8f6f4`. Lacks `wgmma`, `tcgen05`, TMEM, and multicast TMA.
- **CUTLASS `SfKMajorAtom` (512 B = 128 x 4):** Block scales map to physical byte offset `16 * (m % 32) + 4 * floor(m / 32) + k_sf` (`m in [0, 128), k_sf in [0, 4)`), aligning 4 row-quadrants x 4 contiguous `k_sf` groups per 16-byte transaction.
- **`sm_89` (Ada):** Fits 14B dense EXL3 (`7.0 GB` decimal) cleanly in `23.59 GiB` usable VRAM. Supports FP8 `mma.sync.m16n8k32` (FP22 internal accumulator), no FP4 TC, and `99 KiB`/block (`100 KiB`/SM usable) SMEM (`CPTC-10` 66 KiB LUT forces `1` CTA/SM -> mandatory `>= 8` warps/CTA = `16.67%` occupancy vs 1 warp = `2.08%`).
- **`sm_87` (Jetson Orin Family):** Unified LPDDR5 memory with ARM64 weak ordering, no hardware FP8/FP4 TC. `kernels/cuda/kv/index_photon/kv_sku_pthfa.cu:478-509` queries `cudaDevAttrL2CacheSize` at runtime to separate AGX Orin (`4 MiB` L2, `l2_arena_mib=1` integer-truncated from `1.5 MiB`) from Orin Nano (`2 MiB` L2, `l2_arena_mib=0`).
- **Compiler & Cache Laws:** Inspect compiled SASS via `cuobjdump` (`STACK:0 LOCAL:0`, register pressure, pre-ACQBULK `LDG > 0`) rather than relying on kernel-name scheduling heuristics (e.g., `ptxas` `"cutlass"` substring sensitivity). Power-of-2 strides alias into a single L1 set (`32 KB → 512 B`, `64x` loss).

---

## 3. The Four Unifying Theorems (`GF-CBIT v3.0`)

```mermaid
flowchart TD
    OBJ["Overlapped Critical-Path + M/G/c Objective (Seconds)"]
    T1["Theorem I: Dynamical Perturbation, Contraction & Grewal U-Curve"]
    T2["Theorem II: Gauge-Equivariant Factorization & HW-Atom Alignment"]
    T3["Theorem III: Joint Coupling (k, L_chunk, U_MoE, L*, Parareal, NVMe)"]
    T4["Theorem IV: Primal-Dual Residency & Certified Control Plane"]
    OBJ --> T1
    OBJ --> T2
    OBJ --> T3
    OBJ --> T4
    T1 --> T3
    T2 --> T3
    T3 --> T4
    T4 --> OBJ
```

1. **Theorem I — Discrete Dynamical Perturbation, Contraction & Grewal U-Curve:**
   - Discrete updates $x_{k+1} = T_k x_k + c_k$ remain bounded iff $\rho(T) < 1$ (Gershgorin certificate in $O(n^2)$). Total error obeys $\varepsilon_{\text{trunc}}(\Delta t) + \varepsilon_{\text{round}}(\Delta t, b)$.
   - **GDN `Unwrite`, `KronLSTM` & Neumann-64:** Exact `alpha == 0` fast-zero avoids `0 * Inf = NaN`; `0 <= beta_eff * ||k||^2 <= 2` prevents exponential amplification (`2.250e+09x` unclamped at `beta=2.4, W=64`); `exp(90) = 1.220e+39` overflows FP32 (`H11`). Neumann-64 ($M^4 = 0$) is exact. Riccati damping enforces $\rho_{\text{guard}} < 1/\phi = 0.6180339887498948$.
   - **`TaylorSeer` (`H10` v2 Revised Law):** Live `kernels/cuda/diffusion/vae_img/opt_kernels.cu:24-29,218-401,804-888` **already hoists FP64 reciprocals** (`fp64_hoisted`, zero device FP64 divisions). Converting inner math to **`fp32_hoisted`** yields a realistic **`2.596x` (`sm_120a`) / `2.338x` (`sm_89`)** speedup at `(order=4, n=16M)` (`83.80%` / `91.01%` DRAM peak, `rel_l2=1.282e-06, max_abs=3.527e-02`), distinct from `4.275x–4.454x` division hoisting (`10.414x–11.098x` combined vs un-hoisted proxy). **`bf16_ring` is banned for `order >= 2`** (size-invariant `max_abs = 3.637e+02` across `n=64K..16M`). Discontinuity flush cuts `20.2442 → 0.0100` (`99.95%`); `runge_spike_ratio = 0.0038` (`runge_edge_vs_smooth_interior = 88.3078`).
   - **Hybrid State Quantization Asymmetry (`H16`):** Directional GDN>KV asymmetry in C11 simulation (`(4,8)+EF` `rel_l2=0.02677, cos=0.999647` vs `(4,4)` no-EF `1.68016, cos=0.275654`). On Qwen4's `75/25` GDN/KV split, `(4,8)` uses `43.75%` of BF16 memory (`> 40%` target; no nats/GSM8K yet).

2. **Theorem II — Gauge-Equivariant Bandwidth Factorization & Hardware-Atom Alignment:**
   - By Schur's Lemma, no cross-frequency linear map commutes with RoPE $R(\Delta)$. After fixing the `G2` lower-triangle skew-symmetry bug (`H1` v2, `analytical_control`), planted `low_rank_r2` (`rank=2, M=8`) achieves Reg A `0.230469` and Reg B **`0.250000`** (`kill=false`, eqv `2.665e-15`), and `heavy_tail` (`rank=4, M=8`) drops from the retracted prior `0.644531` to **`0.375000`** (`kill=false`, eqv `3.553e-15`). Real checkpoint taps remain required.
   - **mRoPE Separation, YaRN & `VarBal`:** Keep LLM interleaved-mod-3 half-split (`kernels/cuda/ops/core/norm_rope_helpers.cuh`) separate from diffusion contiguous-section (`kernels/cuda/diffusion/attn_dit/dit_ops.cu`). YaRN rescales logits quadratically (`1.296477` at $s=4$, `err=4.441e-16`). `VarBal` (`e^{-u_t}` multiplicative, `diff=2.013199`) yielded no JSD win over `wht_2b` (`0.155634` @ `3.998 bpw` vs `0.154685` @ `3.888 bpw`) even with in-sample `v_scale[d]` fitting and shared Gaussian quantiles. G1–G3 preserve outputs; G4 (Hadamard across gated `v <-> o`) is forbidden.
   - **1D TMA/DSMEM Crossover (`H15` v2):** Independent parity passes (`async=0.000e+00`, `cluster=1.526e-05`), yet 1D `4 KiB`/row TMA (`[0.611, 1.005]`, `47/48 <= 1.0`) and 4-CTA DSMEM (`[0.295, 1.000]`, `48/48 <= 1.0`) lose to `__ldg`. Restrict TMA/DSMEM to high-reuse 2D MMA tiles exceeding L2 capacity.

3. **Theorem III — Joint Coupling of $(k^*, L_{\text{chunk}}^*, U_{\text{MoE}}, L^*, \text{Parareal}, \text{NVMe})$:**
   - **Equal-Work Stable Joint Control (`H13` v2):** Holding total prefill constant (`315392` tok, `rho_dec=0.7850, rho_jnt=0.7542`), `k*=3, L_chunk*=1024, U_MoE(R=36)=116.14` (sat `169.20`) cuts `p99_itl` **`184.879 → 69.353 ms` (`-62.49%`)** while trading off **`-19.61%` goodput** (`317.3 → 255.1 tok/s`; `cs2_dec=1.008 < 4.0`).
   - **Phase-Split `L*(M)` (`H9` v2):** Separates target prod DRAM floors (`16R+18W = 21.461 ms` `sm_120a` [`21.462 ms` from rounded `1579.18`/`1588.75`]; `7R+14W = 23.593 ms` `sm_89`) from probe traffic (`16R+24W = 40.0 GB`, `67.557 ms` `sm_120a`; `7R+14.4W = 21.4375 GB`, `25.661 ms` `sm_89` running real `exl3_to_fp8_e4m3`). Measured `L*(M=512/1024/8192)`: **`521.35 / 773.14 / 705.69`** (`l2_hot=805.87`) on `sm_120a`, and **`437.17 / 348.96 / 324.55`** (`l2_hot=288.42`) on `sm_89`.
   - **`counts_ev` Sync Bubble (`H9` v2):** Large bubbles (`40.99%/49.22%` `sm_120a`, `61.89%/7.08%` `sm_89`) appear **only** on bare `1.5–4.1 us` dummy writes; at realistic `>=100 us/layer` GEMMs, the bubble drops to **`-2.18%/0.47%` (`sm_120a`)** and **`0.59%/0.42%` (`sm_89`)**. Elimination remains P0 primarily to enable CUDA Graph capture.
   - **NVMe `O_DIRECT` Slab Cliff (`H14`) & `Parareal` (`H12`):** `1 MiB QD=16` (`6283.64 MB/s`) beats `4 KiB QD=1` (`71.87 MB/s`) by **`87.430x`** (`99.7333%` sparsity @ `5 ms`). Under assumed `C_G/C_F=0.05, T_comm/C_F=0.01`, `Parareal` gives `S_M1_K2=0.4608`, `S_M6_K2=1.9868`, `kmax_M6=4.1912`.

4. **Theorem IV — Online Primal-Dual Shadow-Price Residency & Certified Control Plane:**
   - **LP/KKT Residency & Belady Ban (`H6`):** `VPB` matches fractional primal-dual optimality; `FIFO` is banned (`cap=3 → 9, cap=4 → 10` vs `LRU` `10 → 8`).
   - **Softmax-Jacobian `h2/s2/u2` (`H4` v2):** GPU D2H vs CPU FP64 parity passes (`h2=9.920e-05..O=3.388e-05`), gap closure `0.9938`/`0.9983` (`sub_L=2048`), but always-on overhead is **`5.7374%`** (`4/188` SMs, `2.13%` occ) → sample `1/64` or run offline.
   - **`BraidKV` Orthogonal Basis (`H13`/`H17` v2):** Monomial `[ps, s^2, s, 1]` fails `VIF > 5` (`raw_kappa=34680.03, vif_s=17.932, vif_s2=17.427`). Replace with span-preserving **`[p_tilde * s, P_2(s_tilde), P_1(s_tilde), P_0(s_tilde)]`** (or 5-feature w/ explicit `p`; Proof 6.2). In `H17` v2 (`innov_bounds="[0,1]"`), `gradual_drift` `RLS lambda=0.96` hits `2.06%` (`0` resets), while `hard_step_shock` triggers `ADWIN` `6` times (`64.23%` vs cum-RLS `510.30%`, `7.94x` reduction, `13.3` steps, `pass=false` vs `15%`). Live `src/kv/core/braid_kv.v:17-21,175-190` uses a 3-consecutive-outlier `3*sigma` MAD/EWMA detector, NOT `ADWIN`.
   - **Coupled UMA L2 Isolation (`H18`, `sm_87` `25W`):** `1.5 MiB` L2-fit (`670.59–674.04 GB/s`) beats `3.5 MiB` **L2-overflow** (`383.01 GB/s`, `1.76x`) and boosted `64 MiB` DRAM (`89.47 GB/s`, `7.52x`). Raising CPU streaming from `3.68` (`25% stnp`) to `14.69–14.83 GB/s` (`Delta r_cpu = +11.01 to +11.15 GB/s`) drops GPU DRAM BW by `6.04–6.26 GB/s` (`6.75%–7.00%`) toward `98.11 GB/s`.
   - **System-Scope Mailboxes & Reference Monitor:** Off-path immutable epochs retired strictly when `epoch < min_synced_epoch && P_g == 0`; GPU/host ordering via `__threadfence_system()` + C11 acquire/release (`LDAR`/`STLR`/`DMB`; ARM64 `yield` is a spin-wait hint only); default-deny mediation on mutating control/tenant cache paths.

---

## 4. Complete `H1`–`H18` Empirical Falsification Ledger (`v2`)

| ID | Hypothesis | Provenance | Exact Key Measurement(s) | Verdict | Primary Caveat |
|---|---|---|---|---|---|
| **H1** | Pre-RoPE Reg A / Freq-Diag Reg B rank | `analytical_control` (`sm_120a` v2) | `low_rank_r2` (`r=2,M=8`): Reg A `0.230469`, Reg B **`0.250000`**, eqv `2.665e-15`; `heavy_tail` (`r=4,M=8`): Reg A `0.310547` (`r_eff=34.4276`), Reg B **`0.375000`** (`kill=false`, `G2` fixed), eqv `3.553e-15`; `gaussian`: `0.884766 / 1.000000`; YaRN `1.296477` (`4.441e-16`) | **PASS (synth `low_rank_r2` & `G2` fix) / INCONCLUSIVE (real)** | Real checkpoint taps still required. |
| **H2** | Gauge-mean + WHT / `VarBal` (`e^{-u_t}`) | `analytical_control` (`sm_120a` v2) | Heavy-tail kurtosis `182.6771 → 5.9762 → -0.4594`; JSD `sealkv=0.593901`, `wht=0.154685` (`3.888 bpw`), `varbal=0.155634` (`3.998 bpw`); `low_rank_r2`: `0.012671` vs `0.012604`; `mult_vs_add=2.013199`; `fwht128 rel_l2=2.044e-04` | **PARTIAL PASS (kurtosis) / INCONCLUSIVE (RD)** | In-sample `v_scale[d]` optimism & shared Gaussian quantiles; real PPL/needle pending. |
| **H3** | `split-r` & `KVBits` `r_layer=1536` | Not probed | Analytical reg proof only (`r=4096` FP32 `256>255`; `r_layer=1536` `96+28=124`) | **PENDING** | No standalone `probe_h3` run. |
| **H4** | Streaming `h2/s2/u2` Softmax-Jacobian | `sm_120a` CUDA v2 (`L=65536, sub_L=2048, 4/188 SMs`) | `gpu_vs_fp64_parity_ok=true` (`h2=9.920e-05, s2=9.919e-05, l=3.485e-05, U2=5.203e-06, O=3.388e-05`); CPU-FP64 `stream_err=2.426e-15`, `peak_1/8=0`; closure `0.9938/0.9983`; **overhead `5.7374%`** (`30.7634→32.5284 ms`) | **PASS (D2H parity & closure) / KILL (inline overhead)** | `4/188` SMs (`2.13%` occ); sample `1/64` or run offline. |
| **H5** | Device `O(1)` arena | C11 formula driver | `L_kv` tiling threshold `16.76M` tok | **INCONCLUSIVE (formula-only)** | Rely on repo CUDA proofs. |
| **H6** | `ARC` + `L2ARC` vs `FIFO`/`LRU` | C11 formula driver | `FIFO` `9 → 10` (`belady_confirmed=true`); `LRU` `10 → 8` | **INCONCLUSIVE (FIFO banned)** | Live trace un-run. |
| **H7** | `Zhang`-split recency curve | C11 formula driver | `alpha_0_5_example = 0.1131` | **INCONCLUSIVE (formula-only)** | Context ablation un-run. |
| **H8** | `R_sam` lossy `alpha<1` | C11 formula driver | `cfar_H0=2.2000, H1=5.9802, H2=16.2559` | **INCONCLUSIVE (formula-only)** | Real entropy vs `chi_FD` pending. |
| **H9** | Phase-split `L*(M)` & `counts_sync_matrix` | `sm_120a` & `sm_89` CUDA v2 + `cublasLt` | `sm_120a` (`NVFP4 16R+24W`): `L*(512/1024/8192)=521.35/773.14/705.69` (`l2_hot=805.87`), `gemm_100us/500us=-2.18%/0.47%` (`bare_16kib=49.22%`, `388.59 W`, `0x4`). `sm_89` (`FP8 7R+14.4W`): **`L*(512/1024/8192)=437.17/348.96/324.55`** (`l2_hot=288.42`), `gemm_100us/500us=0.59%/0.42%` (`bare_1kib=61.89%, bare_16kib=7.08%`) | **KILL (`v2.0 L*`) / REVISED (`counts_ev` `<1%` @ GEMM)** | `counts_ev` P0 is for CUDA Graph capture; re-measure `sm_120a` w/ PTX `e2m1x2` + `UE4M3` + locked clocks. |
| **H10** | `TaylorSeer` `f64u` vs `f64h` vs `f32h` vs `bf16` | `sm_120a` & `sm_89` CUDA v2 + 1D ODE | `o=4, 16M`: `sm_120a` `f64u=5.45485 → f64h=1.27590 (4.275x) → f32h=0.49152` (**`2.596x` vs `f64h`**, `83.80%` BW, `rel_l2=1.282e-06, max_abs=3.527e-02`, `11.098x` vs `f64u`); `sm_89` `8.37939 → 1.88122 (4.454x) → 0.80461` (**`2.338x` vs `f64h`**, `91.01%` BW, `10.414x` vs `f64u`). `bf16` `max_abs=3.637e+02` (all `n`). `runge=0.0038` (`edge_vs_smooth_interior=88.3078`), flush `99.95%` | **PASS (`f32h` `2.34–2.60x` vs live `f64h` & flush) / KILL (`bf16_ring`)** | Live `opt_kernels.cu` already hoists divs; live DiT `LPIPS`/`PSNR` pending. |
| **H11** | GDN `Unwrite` & `a_log>=89` | C11 formula driver | `beta_1_5=1.0`, `beta_2_4=2.250e+09`, `exp_88_finite=true`, `exp_90=1.220e+39`, `dl_chain_max_w=256` | **INCONCLUSIVE (math confirmed)** | Clamps verified in repo source. |
| **H12** | `MoE-Spec` `bsz>=2` & `Parareal` | C11 formula driver | `C_G/C_F=0.05, T_comm/C_F=0.01`: `S_M1_K2=0.4608`, `S_M6_K2=1.9868`, `kmax_M6=4.1912` | **INCONCLUSIVE (formula-only)** | Real `MoE-Spec` `V=256K` JSD/TV pending. |
| **H13** | Joint `(k*, L_chunk*, U_MoE)` & VIF | C11 discrete-event sim v2 (`equal_work_ok=true`, `315392` prefill tok) | `k*=3, L*=1024, rho_dec=0.7850, rho_jnt=0.7542, cs2_dec=1.008 (err=1.30%), cs2_jnt=0.245 (cs2_req=1.899)`; **`p99: 184.879→69.353 ms (-62.49%)`**, **`goodput: 317.3→255.1 (-19.61%)`**; `κ=34680.03, vif_s=17.932, vif_s2=17.427` | **PARTIAL / TRADE-OFF (`goodput -19.61%`, `C_s^2<4`) / KILL (monomial VIF)** | Replaces invalid unstable v1 run; live bimodal replay pending. |
| **H14** | NVMe `O_DIRECT` slab cliff | Real `O_DIRECT` (`256 MiB`) | `4K QD=1`: `71.87 MB/s`; `1M QD=16`: `6283.64 MB/s` (**`87.430x`**); `QD=32`: `6178.22 MB/s`; `99.7333%` sparsity @ `5 ms`; host WA `1.062`/`1.004` | **PASS (BW cliff) / INCONCLUSIVE (FTL WA & overlap)** | Host WA != NAND FTL WA; `B>=2` overlap un-run. |
| **H15** | `sm_120a` TMA / 4-CTA DSMEM vs `__ldg` | `sm_120a` CUDA v2 (`48` cells, `K=1024`) | `async_vs_ldg err=0.000e+00`, `cluster_vs_ldg err=1.526e-05`; `async [0.611, 1.005]` (`47/48 <= 1.0`), `cluster [0.295, 1.000]` (`48/48 <= 1.0`) | **KILL (1D `4 KiB`/row kernel)** | `1 MiB` (`<0.8%` L2) + `2.048 us` ticks; 2D MMA untested. |
| **H16** | Hybrid `4b KV + 6b/8b GDN` asymmetry | C11 recurrence sim (`T=512, D=64`) | `(4,4)` no-EF `1.68016` (`cos=0.275654`); `(4,6)+EF` `0.10506`; `(4,8)+EF` `0.02677` (`cos=0.999647`, `kv=0.10788`) | **PARTIAL / DIRECTIONAL PASS (sim; `rel_l2` only, no nats, `75/25=43.75% > 40%`)** | Real Qwen4 GSM8K/JSD pending. |
| **H17** | `BraidKV` RLS + bounded-`[0,1]` `ADWIN` | C11 sim v2 (`T=300`, 3 seeds) | `gradual_drift`: `38.42% → 2.06%` (`0` resets, `clipped=0`, `pass=true`). `hard_step_shock`: static `112.03%`, cum-RLS `510.30%`, `adwin_rls` **`64.23%`** (`7.94x`, `13.3` steps, `6` resets, `clipped=18`, `pass=false`) | **PASS (`gradual` RLS) / PARTIAL (`shock` ADWIN `6` resets, `>15%`)** | Live `braid_kv.v` uses `3*sigma` MAD/EWMA, NOT `ADWIN`. |
| **H18** | Jetson Orin Nano Super `sm_87` UMA & L2 | Real `sm_87` (`8` SMs, `2 MiB` L2, `25W`) | `STACK:0 LOCAL:0` (`REG 13/10/14`); boosted `98.11 GB/s` (vs bogus `29.38`); `1.5 MiB` (`670.59–674.04`) vs `3.5 MiB` **L2-overflow** (`383.01`, `1.76x`) vs DRAM (`89.47`, `7.52x`); `Delta r_cpu = +11.01..+11.15 GB/s` (`3.68→14.69–14.83`) → `-6.04..-6.26 GB/s` (`6.75%–7.00%`) | **PARTIAL PASS (L2 & `98.11 GB/s`) / NEUTRAL (`stnp`) / INCONCLUSIVE (`gpu_drop_pct`)** | Cold DVFS ramp on first cells; single `+256 B` `prfm pldl1strm`. |

---

## 5. Cross-Disciplinary Governance, ARM64 & Statistical Rules

- **ARM64 Non-Temporal Streaming & Numerics (`sm_87`):** Prefetch `prfm pldl1strm` (`+128/+256/+384`; `H18` probe emitted a single `+256 B` prefetch) + `stnp` non-temporal stores (neutral in 1-thread `H18`). Keep **`FPCR.FZ` flush-to-zero** (avoids denormal stalls) distinct from **`64 B` cache-line alignment** (avoids cache-line splits and false sharing).
- **Statistical Rigor:** Use **purged, embargoed, and combinatorial CV** on overlapping KV windows; report **DSR / MinBTL** across sweeps; use **HRP** where raw $\Sigma_q^{-1}$ inversion is ill-conditioned.
- **Disjoint-Support Metric Guard & Multicollinearity:** `JSD` saturates flat at `ln(2)` nats (base-$e$, `≈ 0.693147`; `1 bit` base-2) on disjoint supports — pair with `TV`, `rel_l2`, or $W_1$. Enforce `VIF <= 5` on online regressors (caught `BraidKV` monomial `17.932`/`17.427`).
- **Testing & Consensus Errata:** Use mutation testing (positive + sabotage-RED) on gates; avoid pairwise testing on strongly coupled knobs `(k, L_chunk, U_MoE)`. Crash-fault majority is **`f <= (n-1)/2`** (`n >= 2f+1`); unauthenticated BFT requires **`n >= 3f+1`** (control plane only; N/A intra-SM). `DSB` is a **completion-stalling barrier**, not equivalent to `DMB`.
- **Six Confirmed-Absent Canonical Domains:** Dedicated monographs were absent from the audited library in (1) Information/Coding Theory, (2) Stochastic Processes/Sequential Testing, (3) Compilers/Formal Memory Models, (4) Formal Verification/Consensus, (5) DSP/Control/Adaptive Filtering, and (6) GPU/NLA/Convex Optimization/Algorithmic Game Theory.

---

## 6. Verified Codebase State & Ranked `v3.1` Engineering Roadmap

### 6.1 Already Implemented in Source (Verified Directly)

- `kernels/cuda/gdn/core/gdn_unwrite.cu:48-58,108-117`: Exact `alpha == 0` / `!alpha_valid` fast-zero guard and `0 <= beta_eff * ||k||^2 <= 2`.
- `kernels/cuda/gdn/v2/state/gdn_v2_deltalog.cu:957,999`: Safe exponential decay/diff helpers.
- `kernels/cuda/moe/routing/moe_route_topk.cu:751-764`: Per-request root row pinning (`r % root_stride == 0`).
- `kernels/cpu/es_cpu_kernels.c:386-387`: ARM64 `yield` spin-wait hint (ordering relies on C11 acquire/release `LDAR`/`STLR`/`DMB`).
- `kernels/cuda/kv/index_photon/kv_sku_pthfa.cu:478-509`: Runtime `cudaDevAttrL2CacheSize` check (note AGX Orin `l2_arena_mib=1` integer truncation from `1.5 MiB` at `:497`).
- `kernels/cuda/common/es_graph_switch_dma.cu` (`537` LOC): Programmatic CUDA Graph dependency management.
- `kernels/cuda/diffusion/vae_img/opt_kernels.cu:24-29,218-401,804-888`: Host-precomputed `inv_jh1..4` and compile-time `kTaylorInvFact` (inner math still runs in FP64 `double`).

### 6.2 Ranked `v3.1` Engineering Roadmap

| Priority | Action | Target File(s) | Realistic Target / Gate |
|---|---|---|---|
| **P0** | Eliminate `counts_ev` syncs for CUDA Graph capture: CUTLASS 4.x device-side grouped **NVFP4** GEMM on `sm_120a`; device-side grouped **FP8/FP16** GEMM (or CUDA Graph conditional launch) on `sm_89` | `kernels/cuda/moe/prefill_cache/moe_nvfp4_prefill.cu:1003-1050` (`sm_120a`); `moe_prefill_fp8_cublas.cu:776-777,821,892` & `moe_prefill_cublas.cu:392-393,420,522` (`sm_89`) | Enables CUDA Graph capture + removes host sort/`h2d_ev` (`<1%` raw bubble at `>=100 us/layer` GEMM, NOT `42–62%`). |
| **P1** | Convert `taylor_record_elem` & `taylorseer_forecast_f32_kernel` from `fp64_hoisted` to `fp32_hoisted` + discontinuity flush; ban `bf16_ring` | `kernels/cuda/diffusion/vae_img/opt_kernels.cu:218-401` (+ launchers `:804-888`) | Realistic **`2.596x` (`sm_120a`) / `2.338x` (`sm_89`)** at `(order=4, n=16M)`, `83.80%/91.01%` BW, `99.95%` flush cut, live DiT `LPIPS`/`PSNR`. |
| **P1** | Replace collinear monomials with span-preserving `[p_tilde * s, P_2(s_tilde), P_1(s_tilde), P_0(s_tilde)]` (or 5-feature w/ `p`); keep `RLS lambda=0.96`; note live detector is `3*sigma` MAD/EWMA (`:17-21,175-190`), NOT `ADWIN` | `src/kv/core/braid_kv.v:9,61-70` (`src/kv/core/braid_kv_test.v`) | Eliminate monomial `VIF=17.932/17.427`; add MAD/EWMA reset test (or add bounded-`[0,1]` `ADWIN`). |
| **P2** | Reconcile `placement_solver.v` FP16-accum vs FP32-accum constants and Orin Nano specs (`rtx_4090: 330.3 → 165.2` if f32-acc; `orin_nano_super_8g: 8192 MiB / 102.0 GB/s → 7546 MiB / 98.11 GB/s`) | `src/scheduler/policy/placement_solver.v:8-83` | Consistent multi-SKU roofline predictions. |
| **P2** | Re-benchmark `sm_120a` `H9` w/ PTX `cvt.rn.satfinite.e2m1x2.f32`, packed `UE4M3` `8 B/row`, double-buffered L2 tiles, and locked clocks; verify `EXL3_MOE_FP8=1` default on `sm_89` (`L* ~ 325–437`) | `kernels/cuda/moe/prefill_cache/moe_runtime.cu:710-716` | Hold `sm_120a` gate `>= 700–775` tok until re-measured without `0x4` `388.59 W` throttling. |
| **P2** | Execute remaining live-checkpoint & hardware proofs: `H1` Reg A/B, `H2` `VarBal` vs `WHT`, `H3` `split-r`, sampled (`1/64`) `H4`, `H13` bimodal `C_s^2 >= 4`, `H14` SMART FTL WA + `B>=2` overlap, `H15` `> 128 MiB` 2D MMA TMA (`moe_sm120_mma_pdl.cu`), `H16` Qwen4 GSM8K `(4,8)+EF` (`43.75%`), warm EMC-locked multi-thread `H18` + `FPCR.FZ` | Standalone proofs + `tests/cuda/{gdn,kv,moe}/` | Promote only surviving hypotheses with `JSD + TV/rel_l2/W_1`, purged CV, and DSR/MinBTL. |
