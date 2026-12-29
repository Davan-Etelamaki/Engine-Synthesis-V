# `GF-CBIT v3.0` — Formal Mathematical Proofs, Derivations & `H1`–`H18` Specifications

> **Companion Document:** [UNIFIED_THEORY_GF_CBIT.md](UNIFIED_THEORY_GF_CBIT.md). Every derivation states explicit hypotheses, step-by-step algebra, dimensional checks, error bounds, and empirical `v3.0` v2 verification status (`PASS`, `PARTIAL`, `KILL`, `INCONCLUSIVE`, or `PENDING`).

---

## Proof 1 — Overlapped Critical-Path Roofline, Pollaczek-Khinchine `M/G/1` (`M/G/c`) & Coupled UMA Bus

**Hypotheses.** Execution forms a finite DAG $\mathcal{D} = (V, E)$ across tiers $\tau \in \{0..4\}$, where $\tau \in \{0,1,2\}$ execute arithmetic and $\tau \in \{3,4\}$ are pure byte-transport tiers ($F_3 = F_4 = 0$). Requests arrive at rate $\lambda > 0$ to $c$ servers with i.i.d. service times $S$ having mean $\mathbb{E}[S] = T_s$ and $\mathrm{Var}(S) = C_s^2 T_s^2$, satisfying $\rho = \lambda T_s / c < 1$.

1. **Stage Latency & Dimensional Check:** Bytes $B_\tau$ `[B]` divided by $BW_\tau^{\text{eff}}$ `[B/s]` yields `[s]`; operations $F_\tau$ `[FLOP]` divided by $\eta_{\text{TC},\tau} P_\tau^{\text{peak}}$ `[FLOP/s]` yields `[s]`:
   $$t_{\text{stage},\tau} = \max\!\left(\frac{B_\tau}{BW_\tau^{\text{eff}}},\; \frac{F_\tau}{\eta_{\text{TC},\tau}\,P_\tau^{\text{peak}}}\right) \;(\tau \in \{0,1,2\}), \qquad t_{\text{stage},\tau} = \frac{B_\tau}{BW_\tau^{\text{eff}}(\text{QD}, B_{\text{slab}})} \;(\tau \in \{3,4\}).$$
2. **DAG Critical-Path Makespan:** $T_{\text{service}} = \max_{g \in \mathcal{G}_{\text{overlap}}}\sum_{\tau \in g}\bigl(t_{\text{stage},\tau} + L_\tau^{\text{unhidden}} N_\tau^{\text{unhidden}}\bigr)$ `[s]`.
3. **Pollaczek-Khinchine (`c = 1`) & Allen-Cunneen (`c > 1`):** From mean residual service time $R = \lambda\,\mathbb{E}[S^2]/2 = \rho\,T_s(1 + C_s^2)/2$, Little's Law ($L_q = \lambda W_q$), and $W_q = R + T_s L_q$:
   $$W_q^{\text{M/G/1}} = \frac{\rho}{1-\rho}\cdot\frac{1+C_s^2}{2}\cdot T_s \quad [\text{s}], \qquad W_q^{\text{M/G/}c} \approx \frac{C(c,\rho)}{c\mu(1-\rho)}\cdot\frac{1+C_s^2}{2} \quad (c>1,\; \mu = 1/T_s).$$
   For bimodal prefill+decode ($C_s^2 = 12$) vs chunked ($C_s^2 = 0.05$), $(1+C_s^2)/2$ drops from `6.50` to `0.525` (`12.38x` wait-time reduction).
4. **Coupled UMA Bus (`sm_87`):** When CPU/DMA and GPU share one LPDDR5 controller, $(B_{\text{T2}} + B_{\text{T3}})/\Delta t = r_{\text{T2}} + r_{\text{T3}} \le BW_{\text{shared}}^{\text{eff}}$. Empirically (`H18`, Jetson Orin Nano Super 8GB, `25W`), boosted `sum_gbs` saturates at `98.11 GB/s` (`< 102.4 GB/s` spec), and increasing CPU streaming from `3.68 GB/s` (`25% stnp` baseline — no boosted `0%` cell exists) to `14.69–14.83 GB/s` (`100%`, **`Delta r_cpu = +11.01 to +11.15 GB/s`**) reduces GPU DRAM throughput from `89.47` to `83.21–83.43 GB/s` (`-6.04` to `-6.26 GB/s`, `-6.75%` to `-7.00%`). $\blacksquare$

---

## Proof 2 — Schur's Lemma (Regime B), YaRN $\mathrm{mscale}^2$, `VarBal`, G1–G4 & `KVBits` Register Proof

### 2.1 Schur's Lemma & Per-Head Regime B Contraction
Identify each RoPE 2D pair $(x_{2m}, x_{2m+1})$ with $x_m \in \mathbb{C}$, so $R(\omega_m p)$ acts as $e^{i\omega_m p}$. For pairwise distinct frequencies satisfying $\omega_m \not\equiv 0,\pi \pmod{2\pi}$ and $\omega_m \pm \omega_{m'} \not\equiv 0 \pmod{2\pi}$ ($m \ne m'$), the 2D real rotation irreps are pairwise non-isomorphic. By real Schur's Lemma, any $\mathbb{R}$-linear map $W_\ell$ intertwining $R_r(\Delta)$ and $R_D(\Delta)$ for all $\Delta \in \mathbb{Z}$ vanishes on all cross-frequency blocks ($W_{mm'} = 0$ for $m \ne m'$).

Assigning each query head $(\ell, h)$ a vector $w_{\ell,h,m} \in \mathbb{C}^{r_m}$ over shared latent $Z_{j,m} \in \mathbb{C}^{r_m}$ yields $k_{\ell,h,j,m} = w_{\ell,h,m}^{H} Z_{j,m} \in \mathbb{C}$ and:
$$\mathrm{logit}(\ell, h, t, j) = \operatorname{Re}\!\sum_{m=0}^{D/2-1} \bigl(e^{i\omega_m p_t} q_{\ell,h,t,m}\, w_{\ell,h,m}\bigr)^H \bigl(e^{i\omega_m p_j} Z_{j,m}\bigr).$$
- **Status (`H1` v2, `analytical_control` — NOT real checkpoints):** Exact equivariance **PASS** (`2.665e-15` `low_rank_r2`, `3.553e-15` `heavy_tail`, `1.332e-15` `gaussian`). After fixing the `G2` lower-triangle skew-symmetry bug, `low_rank_r2` (`rank=2, M=8`) yields `avg_r96/k = 0.250000` (`kill=false`), and `heavy_tail` (`rank=4, M=8`) drops from the retracted prior `0.644531` to `0.375000` (`kill=false`). Shifting $p_j \to p_j + \Delta p$ still requires in-place multiplication by $e^{i\omega_m \Delta p}$.

### 2.2 YaRN Quadratic Pre-Softmax Scaling
$$\frac{(\mathrm{mscale}(s)\,q)^\top (\mathrm{mscale}(s)\,k)}{\sqrt{D}} = \mathrm{mscale}(s)^2\,\frac{q^\top k}{\sqrt{D}} \implies \mathrm{logit}_{s_2} = \left(\frac{\mathrm{mscale}(s_2)}{\mathrm{mscale}(s_1)}\right)^2 \mathrm{logit}_{s_1}.$$
Verified (`H1` `analytical_control`, $s_1=1 \to s_2=4$): $1.138629^2 = 1.296477$ (quadrature error `4.441e-16`; linear underestimates by `12.18%`).

### 2.3 Orthonormal `VarBal` Multiplicative Recovery
For $H = \frac{1}{\sqrt{D}} H_{\text{Sylvester}}$ ($H^\top H = I_D$) and per-head $D_{v_h} = \mathrm{diag}(e^{v_{h,1}},\dots,e^{v_{h,D}})$, storing $\widetilde{K}_t \approx e^{u_t} D_{v_h} H k_t$ post-RoPE yields $q^\top k_t = e^{-u_t}(D_{v_h}^{-1} H q)^\top \widetilde{K}_t$. Since $\exp(e^{-u_t} z_t) \ne \exp(z_t - u_t)$, $e^{-u_t}$ is strictly multiplicative (absorbed into `k_scale_out`/`k_zp_out` in `kernels/cuda/kv/index_photon/es_kv_trellis_varbal.cu:482-483`; verified `H2` `mult_vs_add_exp_diff = 2.013199`).

### 2.4 Gauge Equilibration (`G1`–`G3` vs Forbidden `G4`) & `KVBits` Register Proof
- **G1:** $(\gamma/s, W\mathrm{diag}(s))$; **G2:** $(s_p q_p)^\top R(\omega_p\Delta)(k_p/s_p)$; **G3a/G3b:** LoRA input $A' = A\,\mathrm{diag}(s_{\text{in}})$ and rank $(B\,\mathrm{diag}(s_r)^{-1})(\mathrm{diag}(s_r)A)$. **G4 (Forbidden):** $H$ fails to commute with $\mathrm{diag}(\sigma(g))$.
- **`KVBits` Single-Warp Registers (`32` thr/warp, `255` cap, `~28` ctl regs):** Unified $r=4096$ FP32 needs $128+128 = 256 > 255$ (spill); FP16x2 needs $128+28 = 156$ (`12` warps/SM = `25%` occ). Active slice $r_{\text{layer}} = g + b = 1536$ FP32 needs $48+48+28 = 124$ (`16` warps/SM = `33.3%` occ); FP16x2 needs $24+24+28 = 76$ (`25` warps/SM = `52.1%` occ). $\blacksquare$

---

## Proof 3 — Softmax-Jacobian Sensitivity, `1/8` Peak, JSD `ln(2)` Saturation & KKT Water-Filling

**Hypotheses.** Fix layer $\ell$, head $g$, query $q \in \mathbb{R}^d$ ($\mathbb{E}[qq^\top]=\Sigma_q$), keys/values $k_j, v_j \in \mathbb{R}^d$, logits $z_j = q^\top k_j / \sqrt{d}$, softmax $w = \mathrm{softmax}(z)$, $y = \sum_j w_j v_j$, output map $J_O \in \mathbb{R}^{D_{\text{model}}\times d}$, and zero-mean perturbations $\delta k_j, \delta v_j$ independent of $q$.

1. **First-Order Perturbation:** With $J_w = \mathrm{diag}(w) - ww^\top$, $\delta y = \sum_j w_j \delta v_j + \sum_j w_j(v_j - y)\,\delta z_j$.
2. **Exact Second-Moment Logit Variance:** $\mathbb{E}[\delta z_j^2] = \frac{1}{d}\mathbb{E}[q^\top \delta k_j \delta k_j^\top q] = \frac{1}{d}\mathrm{tr}(\Sigma_q \Sigma_{\delta k})$ (replaces vanishing post-RoPE $\bar{q}^\top\Sigma_{\delta k}\bar{q}$).
3. **Output-Space Variance (Identical `[out^2]` Units):**
   $$\widehat{S}_K = \frac{\|J_O\|_F^2}{d^2}\!\left(\sum_j w_j^2\|v_j - y\|_2^2\right)\!\mathrm{tr}(\Sigma_q\Sigma_{\delta k})(1 + c_{\text{blk}}), \qquad \widehat{S}_V = \frac{\|J_O\|_F^2}{d}\!\left(\sum_j w_j^2\right)\!\mathrm{tr}(\Sigma_{\delta v}),$$
   with $c_{\text{blk}} = \frac{\sum_b\sum_{i\ne j\in b} w_i w_j (v_i-y)^\top(v_j-y)\rho_{\text{blk}}}{\sum_j w_j^2\|v_j-y\|_2^2}$.
4. **Exact 2-Token Borderline Peak (`1/8`):** At $w_a = w_b = \tfrac{1}{2}$, $\sum_{j\in\{a,b\}} w_j^2\|v_j - y\|_2^2 = (\tfrac{1}{16} + \tfrac{1}{16})\|v_a - v_b\|_2^2 = \tfrac{1}{8}\|v_a - v_b\|_2^2$ (CPU-FP64 `H4`: `0.000e+00`).
5. **JSD Disjoint-Support Saturation (`ln 2` nats, base-$e$) vs Local Fisher Form:** Let $M = \tfrac{1}{2}(P + Q)$. If $\mathrm{supp}(P) \cap \mathrm{supp}(Q) = \emptyset$, then $M(x) = \tfrac{1}{2}P(x)$ on $\mathrm{supp}(P)$ and $\tfrac{1}{2}Q(x)$ on $\mathrm{supp}(Q)$, so:
   $$\mathrm{JSD}_{\text{nats}}(P, Q) = \frac{1}{2}\sum_{x\in\mathrm{supp}(P)} P(x)\ln(2) + \frac{1}{2}\sum_{x\in\mathrm{supp}(Q)} Q(x)\ln(2) = \ln(2) \approx 0.693147\text{ nats},$$
   giving $\nabla_Q \mathrm{JSD} = 0$ (in base-2 logs, `1 bit`). Always pair `JSD` with `TV`, `rel_l2`, or $W_1$ on hard pruning. On shared support, $\nabla_q^2 \mathrm{JSD}_{\text{nats}}(p,q)|_{q=p} = \tfrac{1}{4}\mathrm{diag}(1/p_i)$ yields $\mathrm{JSD}_{\text{nats}}(p,q) = \tfrac{1}{8}\delta z^\top J_w \delta z + O(\|\delta z\|^3)$ (bounds K/logit error only).
6. **Output-MSE KKT Water-Filling:** Minimizing $\sum_{i=1}^N \widehat{S}_{i,0}\,2^{-2b_i}$ subject to $\frac{1}{N}\sum_{i=1}^N b_i \le b_{\text{avg}}$ gives stationarity:
   $$-2\ln(2)\,\widehat{S}_{i,0}\,2^{-2b_i^*} + \frac{\lambda}{N} = 0 \implies b_i^* = b_{\text{avg}} + \frac{1}{2}\log_2\!\left(\frac{\widehat{S}_{i,0}}{\bigl(\prod_{j=1}^N \widehat{S}_{j,0}\bigr)^{1/N}}\right),$$
   projected onto $[b_{\min}, b_{\max}]$ via dual $\lambda^*$ (the $1/N$ cancels inside the closed form). Verified (`H4` v2, `sub_L=2048`): GPU D2H parity `gpu_vs_fp64_parity_ok=true` (`h2=9.920e-05..O=3.388e-05`), gap closure `0.9938`/`0.9983`, inline overhead `5.7374%` (`4/188` SMs -> `KILL` always-on). $\blacksquare$

---

## Proof 4 — GDN `Unwrite`, `KronLSTM`, Neumann-64, Riccati `1/φ`, `H10` Taylor & Runge Bounds, `PHOTON` LSE

### 4.1 GDN `Unwrite` (`beta * ||k||^2 <= 2` Contraction & Full Rounding Error)
Let $U_t = \alpha_t(I - \beta_t k_t k_t^\top)U_{t-1}$ ($t=1..W$, $\alpha_t \in [0,1]$) and $S_{\text{after}} = \mathrm{fl}_{16}(S_{\text{before}} + U_W V^\top)$.
- **Exact Erasure & Eigenvalue Contraction:** Guarding `if (!alpha_valid || alpha == 0.0f) U_t = 0` avoids `0 * Inf = NaN` (`kernels/cuda/gdn/core/gdn_unwrite.cu:48-58`). Real symmetric $I - \beta_t k_t k_t^\top$ has eigenvalues $\{1, \dots, 1, 1 - \beta_t\|k_t\|_2^2\}$, so $\|I - \beta_t k_t k_t^\top\|_2 = \max(1, |1 - \beta_t\|k_t\|_2^2|) \le 1 \iff 0 \le \beta_t\|k_t\|_2^2 \le 2$ (`H11`: unclamped $1.4^{64} = 2.250\times 10^9$).
- **FP32 Tracking + MatMul + FP16 Apply Error ($\gamma_r = ru/(1-ru)$ with **$ru < 1$**, $u = 2^{-24}$, $\varepsilon_{\text{fp16}} = 2^{-11}$, plus $W$-step FP32 tracking drift $O(W\gamma_{D_k})$ with $D_k u < 1$, since $\gamma_{D_k} = D_k u / (1 - D_k u)$ already contains $u = \varepsilon_{\text{fp32}}$):**
  $$\frac{\|\delta S\|_F}{\|S_{\text{after}}\|_F} \lesssim \Bigl(\gamma_r + O(W\gamma_{D_k})\Bigr)\frac{\|U_W\|_F\|V\|_F}{\|S_{\text{after}}\|_F} + \frac{\|S_{\text{before}}\|_F + \|U_W V^\top\|_F}{\|S_{\text{after}}\|_F}\varepsilon_{\text{fp16}} + \sum_{t=1}^W\!\left(\prod_{j>t}\alpha_j\right)\varepsilon_{\text{fp16}}\frac{\|S_t\|_F}{\|S_{\text{after}}\|_F}.$$
- **`a_log` Overflow (`H11`):** FP32 `FLT_MAX` $\approx 3.4028 \times 10^{38} \approx e^{88.72}$ (`exp(88)` finite, `exp(90) = 1.220e+39` overflows).

### 4.2 `KronLSTM`, Block-Diagonal Neumann-64, Riccati `1/φ` & Gershgorin
- **`KronLSTM`:** $z_t = v_t \otimes k_t$, $\beta_t^* = \frac{\text{eig\_scale}\cdot\beta_t}{\max(\|v_t\|_2^2, 10^{-18})} \implies \beta_t^*\|z_t\|_2^2 \le \text{eig\_scale}\cdot\beta_t\|k_t\|_2^2$; 2-norm contraction holds for $g_{t,d} \le 0$ and $0 \le \text{eig\_scale}\cdot\beta_t\|k_t\|_2^2 \le 2$.
- **Neumann-64:** Four $16\times 16$ blocks give nilpotent $M = D^{-1}N$ ($M^4 = 0$), so $(I+A)^{-1} = (I-M)(I+M^2)D^{-1}$ exactly.
- **Riccati & Gershgorin:** $\rho \le \rho_{\text{guard}} < 1/\phi = 0.6180339887498948$ bounds $e_{k+1} = \rho e_k + \rho^2 e_{k-1}$ ($\lambda_+ = \rho\phi < 1$, tail $<\phi$); $\rho(A) \le \max_i(|a_{ii}| + \sum_{j\ne i}|a_{ij}|)$.

### 4.3 `H10` — Taylor Truncation, Separated `∇^p` vs `h^{-p}∇^p` Noise & Runge Bounds
For smooth $f \in C^{p+1}$, degree-$p$ Taylor forecast at $\Delta = kh$ has remainder $|R_p(\Delta)| \le \frac{\|f^{(p+1)}\|_\infty}{(p+1)!}|\Delta|^{p+1}$. Define the **raw backward difference** $\nabla^p f(t) := \sum_{j=0}^p (-1)^j \binom{p}{j} f(t - jh)$, so the **divided-difference derivative estimate** is $D_h^p f(t) := h^{-p}\nabla^p f(t)$. Under bounded node rounding $|\delta f| \le \varepsilon_q$:
- **Single-node (`ring[0]`) sensitivity:** $|h^{-p}(-1)^p \delta f(t)| \le h^{-p}\,\varepsilon_q$ (`1/h^4 = 1.6×10^5` at $p=4, h=0.05$).
- **Worst-case uncorrelated rounding across all `p+1` nodes:** $|\delta(D_h^p f)| \le h^{-p}\sum_{j=0}^p \binom{p}{j}\varepsilon_q = (2/h)^p \varepsilon_q$ (`(2/h)^4 = 2.56×10^6` at $p=4, h=0.05$).
- **BF16 Derivative Ring (`H10` v2 `KILL`):** Storing $D_h^p f$ in BF16 ($u_{\text{bf16}} = 2^{-8}$) yields size-invariant `max_abs = 3.637e+02` (`rel_l2 = 1.359e-02`) across all `n = 64K..16M` at $p=4, h=0.05$. `fp32_hoisted` achieves `rel_l2 = 1.282e-06, max_abs = 3.527e-02` at **`2.596x` (`sm_120a`, `83.80%` BW) / `2.338x` (`sm_89`, `91.01%` BW)** over `fp64_hoisted` (`10.414x–11.098x` over `fp64_unhoisted`).
- **Runge, Discontinuity & SDEs:** On the same `y_runge` function (`H10` v2), `runge_edge_err = 0.000832` vs `runge_interior_err = 0.216565` (`runge_spike_ratio = 0.0038`; separately, `smooth_interior_err = 0.000009` gives `runge_edge_vs_smooth_interior = 88.3078`). Note `runge_spike_ratio = 0.0038` compares the steep peak (`5 < s < 25`, `0.216565`) against the flat tail (`s >= 25`, `0.000832`) under a *local* 4th-order backward Taylor recurrence on `1/(1+25x^2)`, **not** global equispaced polynomial-interpolation Runge oscillation (the discontinuity flush test `20.2442 → 0.0100`, `99.95%`, is unaffected and valid). Step jump $J$ produces $O(J h^{-p})$ spikes; flushing cuts `20.2442 → 0.0100` (`99.95%`). On SDEs ($\eta > 0$), Brownian increments give $\nabla^p W / h^p = O_p(h^{1/2 - p}) \to \infty$ as $h \to 0$.

### 4.4 `PHOTON` LSE Inclusion-Exclusion
$Z_{\text{new}} = Z_{\text{tot}} - Z_{\text{sub}} + Z_{\text{add}}$ factored by $e^{m_{\text{ref}}}$; fallback to $O_{\text{add}}$ if `!has_tot`, $z_{\text{new}} \le 10^{-30}$, or $z_{\text{tot}} - z_{\text{sub}} \le 10^{-6}\max(z_{\text{tot}}, 10^{-30})$. $\blacksquare$

---

## Proof 5 — Joint Coupling, `counts_ev` Sync Bubble, Phase-Split `L*(M)`, `Parareal` & NVMe Sparsity

1. **`SuffixPolicy` & MoE Union:** $\mathbb{E}[\mathrm{tok}(k)] = 1 + p(1-p^k)/(1-p)$ (`Beta(7.2, 2.8)` Jensen gap `0.018327`); $U_{\text{MoE}}(R) = k_e + 0.65\max(0, E(1-(1-k_e/E)^R)-k_e)$ (`u_moe_R36=116.14, sat=169.20`).
2. **`counts_ev` Sync Bubble (Amdahl Drain):** Over $N_L$ MoE layers, $T_{\text{sync}} = T_{\text{async}} + N_L\delta_{\text{drain}}$, so:
   $$f_{\text{bubble}} = \frac{T_{\text{sync}} - T_{\text{async}}}{T_{\text{sync}}} = \frac{N_L\delta_{\text{drain}}}{T_{\text{async}} + N_L\delta_{\text{drain}}}.$$
   As layer compute $T_{\text{async}}/N_L$ grows, $f_{\text{bubble}} \to 0$ (`H9` v2, $N_L = 40$):
   - `bare_1kib_40l`: `sm_120a` `(0.277 - 0.163)/0.277 ≈ 41.16%` (`40.99%` unrounded); `sm_89` `(0.306 - 0.116)/0.306 ≈ 62.09%` (`61.89%` unrounded).
   - `bare_16kib_40l`: `sm_120a` `(0.279 - 0.142)/0.279 ≈ 49.10%` (`49.22%` unrounded); `sm_89` `(0.319 - 0.296)/0.319 ≈ 7.21%` (`7.08%` unrounded).
   - `gemm_100us_40l`: `sm_120a` `(4.292 - 4.385)/4.292 ≈ -2.17%` (`-2.18%` unrounded); `sm_89` `(4.253 - 4.228)/4.253 ≈ 0.59%` (`0.59%` unrounded).
   - `gemm_500us_40l`: `sm_120a` `(13.730 - 13.665)/13.730 ≈ 0.47%` (`0.47%` unrounded; hits `dram_v4` buffer cap, actual `332.61 us/layer`); `sm_89` `(20.193 - 20.108)/20.193 ≈ 0.42%` (`0.42%` unrounded).
   *(Single-trial note: each 40-layer sync/async loop runs once without warmup or median, explaining single-trial noise in `sm_120a gemm_100us_40l = -2.18%` and `sm_89 bare_16kib_40l = 7.08%` vs `bare_1kib_40l = 61.89%`.)* Hence `counts_ev` removal is P0 for CUDA Graph capture rather than a `42%–62%` MoE-prefill bubble.
3. **Phase-Split `L*(M)` (Prod Floors vs Probe Traffic):** $L^*(M) = T_{\text{re}} / \bigl(t_{\text{tok,base}}(M) - t_{\text{tok,TC}}(M)\bigr)$.
   - **`sm_120a` (`NVFP4`, `16R+24W = 40.0 GB` probe `67.557 ms` cold / `77.148 ms` l2-hot vs `16R+18W = 34.0 GB` prod floor `21.461 ms` [`21.462 ms` from rounded `1579.18`/`1588.75`]):** `L*(M=512/1024/8192) = 521.35 / 773.14 / 705.69` cold (`165.62 / 245.61 / 224.18` floor; `595.37 / 882.90 / 805.87` l2-hot).
   - **`sm_89` (`FP8 E4M3`, `7R+14.4W = 21.4375 GB` probe `25.661 ms` cold / `22.804 ms` l2-hot vs `7R+14W = 21.0 GB` prod floor `23.593 ms`):** `L*(M=512/1024/8192) = 437.17 / 348.96 / 324.55` cold (`401.93 / 320.83 / 298.39` floor; `288.42` l2-hot at `M=8192`).
4. **Unified `Parareal` Bound:** $T_{\text{par}} = (K+1)C_G + K(C_F/M_{\text{idle}} + T_{\text{comm}})$, $S_{\text{par}} > 1 \iff K < K_{\max} = \frac{M_{\text{idle}}(1-C_G/C_F)}{1+M_{\text{idle}}(C_G+T_{\text{comm}})/C_F}$. Under assumed `C_G/C_F=0.05, T_comm/C_F=0.01` (`H12`): $S(M=1,K=2)=0.4608$, $S(M=6,K=2)=1.9868$, $K_{\max}(M=6)=4.1912$.
5. **`H14` NVMe Little's Law & Sparsity:** $BW_{\text{SSD}}(\text{QD}, B_{\text{slab}}) = \min\!\bigl(BW_{\text{PCIe}}, \frac{\min(\text{QD}, P_{\text{bank}}) B_{\text{slab}}}{T_{\text{bank}} + B_{\text{slab}}/BW_{\text{ch}}}\bigr)$. For `10.97 GiB = 11,778.95 MB` @ `T_step = 5 ms`: `1 MiB QD=16` (`6283.64 MB/s`) moves `31.418 MB` (`s_req = 99.7333%`); `4 KiB QD=1` (`71.87 MB/s`) moves `0.3594 MB` (`s_req = 99.99695%`); cliff = `87.430x`. $\blacksquare$

---

## Proof 6 — Primal-Dual Residency, Span-Preserving `BraidKV` Legendre Basis, `ADWIN` & Synchronous BFT `3f+1`

1. **LP/KKT & Lyapunov Stability:** Dual complementary slackness gives $\lambda_\tau^* > 0$ iff tier $\tau$ is tight and $x_m^* = 1 \iff v_m/s_m > \lambda_\tau^*$. Potential $L(Q_t) = \tfrac{1}{2}\|Q_t\|_2^2$ bounds time-average backlog by $(B_0 + V\cdot\text{cost}^*)/\epsilon$ when $\mathbb{E}[\lambda_t \mid Q_t] \le (1-\epsilon)\mathbb{E}[\mu_t \mid Q_t]$.
2. **`BraidKV` Span-Preserving Legendre Orthogonalization (Fixing `VIF = 17.932` & Standalone-`p` Leak):**
   On $[s_{\min}, s_{\max}] = [64, 2048]$, monomials $\{1, s, s^2\}$ give `raw_gram_kappa = 34680.03`, `std_corr_kappa = 87.74`, `vif_s = 17.932` (`R^2 = 94.4%`), `vif_s2 = 17.427`, `vif_ps = 1.836`. Map $\tilde{s} = \frac{2s - (s_{\max}+s_{\min})}{s_{\max}-s_{\min}} \in [-1, 1]$ (`a*s + b`, with **`b = -(s_max+s_min)/(s_max-s_min) = -1.0645 != 0`**) and $\tilde{p} = (p - \bar{p})/\sigma_p$.
   - *Why `p_tilde * s_tilde` fails:* $\tilde{p}\tilde{s} = \frac{p-\bar{p}}{\sigma_p}(as + b)$ introduces a standalone $(b/\sigma_p)p$ term **outside** $\mathrm{span}\{ps, s^2, s, 1\}$.
   - *Span-preserving fix:* Use $\phi_{\text{Leg}}(\tilde{p}, s) = [\tilde{p}\cdot s,\; P_2(\tilde{s}),\; P_1(\tilde{s}),\; P_0(\tilde{s})]$ with $P_0(\tilde{s})=1, P_1(\tilde{s})=\tilde{s}, P_2(\tilde{s})=\tfrac{1}{2}(3\tilde{s}^2 - 1)$ (or a 5-feature basis adding explicit $\tilde{p}$ if expanding the model). Since $\tilde{p}\cdot s = \frac{1}{\sigma_p}ps - \frac{\bar{p}}{\sigma_p}s$ and $\{P_0, P_1, P_2\}$ spans $\{1, s, s^2\}$, the quadratic span is **preserved identically**.
   - *Orthogonality precondition:* $\int_{-1}^1 P_j(\tilde{s})P_k(\tilde{s})\,d\tilde{s} = 0$ ($j \ne k$) yields $\kappa = 1.0, \mathrm{VIF} = 1.0$ **only for idealized $\tilde{s} \sim U[-1,1]$ with $\tilde{p} \perp \tilde{s}$**; skewed/bimodal LLM `(p, s)` traces require empirical QR/Gram-Schmidt for exact orthogonality.
3. **`LinUCB` Sherman-Morrison & Bounded-`[0,1]` `ADWIN` Hoeffding Bound:**
   - $(A + xx^\top)^{-1} = A^{-1} - \frac{(A^{-1}x)(A^{-1}x)^\top}{1 + x^\top A^{-1}x}$ in $O(d^2)$ ops.
   - **Precondition:** Hoeffding's inequality requires **bounded variables $X_i \in [0, 1]$** (clip/normalize relative innovation before feeding `ADWIN` — verified in `H17` v2 `innov_bounds="[0,1]"`!). With $n = n_0 + n_1$ and $m = n_0 n_1 / n$, union-bounding $n$ splits gives $\varepsilon = \sqrt{\frac{1}{2m}\ln(4n/\delta)}$.
4. **Crash-Fault Majority, FLP vs Synchronous Pease-Shostak-Lamport `3f + 1` BFT & ARM64 `DSB`:**
   - **Crash-stop consensus:** Tolerates **`f <= (n - 1)/2`** (equivalently `n >= 2f + 1`, `f < n/2`) in partial synchrony; **FLP impossibility** rules out deterministic consensus in pure **asynchrony** even for a single crash fault ($f = 1$) at *any* $n$.
   - **Unauthenticated Byzantine consensus (PSL `n >= 3f + 1`, synchronous model):** Even in a **synchronous** round-based network where all messages arrive on time, $n = 3f$ nodes split into three equal groups `(A, B, C)` of size $f$ cannot guarantee both Agreement and Validity against $f$ Byzantine faults. Consider three synchronous 1-round executions with ordered `(A, B, C)` views: **(a)** `A, B` honest with `v0`, `C` Byzantine sending `v1` to `A` and `v0` to `B` — all honest nodes hold `v0`, so Validity forces `A` (seeing `(v0, v0, v1)`) to decide `v0`; **(b)** `B, C` honest with `v1`, `A` Byzantine sending `v1` to `B` and `v0` to `C` — all honest nodes hold `v1`, so Validity forces `C` (seeing `(v0, v1, v1)`) to decide `v1`; **(c)** `A` honest with `v0`, `C` honest with `v1`, `B` Byzantine sending `v0` to `A` and `v1` to `C` — `A` sees `(v0, v0, v1)` (indistinguishable from **(a)**, forcing `v0`) while `C` sees `(v0, v1, v1)` (indistinguishable from **(b)**, forcing `v1`), violating Agreement. A 6-node ring double-cover `A0(v0)–B0(v0)–C0(v0)–A1(v1)–B1(v1)–C1(v1)–A0(v0)` extends this indistinguishability to arbitrary `r >= 1` synchronous rounds (in **(a)** Byzantine `C` simulates `(C0, A1, B1, C1)`; in **(b)** Byzantine `A` simulates `(A1, C0, B0, A0)`; in **(c)** Byzantine `B` simulates `(B0, C0, A1, B1)`). Thus crash-fault optimal `f <= (n-1)/2` never suffices for unauthenticated BFT (control plane only; N/A intra-SM).
   - **ARM64 `DSB` vs `DMB`:** `DSB` stalls instruction execution until prior memory accesses complete (not a "soft barrier"); CPU-side acquire/release ordering uses `LDAR`/`STLR`/`DMB` (`yield` is only a spin-wait hint). $\blacksquare$

---

## Appendix A — `H1`–`H18` Mathematical Specification Matrix (`v2`)

| ID | Mathematical Claim / Quantity Tested | Pass Threshold | Kill Criterion | `v3.0` v2 Status |
|---|---|---|---|---|
| **H1** | `r96/(kD)` (Reg A), `avg_r96/k` (Reg B), YaRN `mscale^2` | `<= 0.25`, `JSD <= 0.005` | `> 0.40` | **PASS (synth `low_rank_r2`, `G2` fixed) / INCONCLUSIVE (real)** |
| **H2** | Excess kurtosis, `VarBal` $e^{-u_t}$ vs additive, JSD @ equal bpw | Kurtosis `< 1.0`, `dPPL <= +0.5%` | Worse RD at equal bpw | **PARTIAL PASS (kurtosis) / INCONCLUSIVE (RD)** |
| **H3** | `r_layer=1536` `split-r` register cap & BW | `STACK:0 LOCAL:0`, `>= 2.0x` | Spills or `< 1.0x` | **PENDING** |
| **H4** | GPU D2H parity, $\widehat{S}_K/\widehat{S}_V$ KKT closure & overhead | Closure `>= 0.80` AND `< 0.5%` | Overhead `>= 0.5%` | **PASS (D2H parity & closure) / KILL (inline `5.74%`)** |
| **H5** | `O(1)` device arena, `L_kv` tiling @ `16.76M` tok | `d(VRAM-KV) <= 1 MiB` | Linear growth | **INCONCLUSIVE (formula-only)** |
| **H6** | Belady monotonicity (`FIFO` vs `LRU`/`ARC`/`L2ARC`) | `>= 15%` hit win, `>= 40%` less WA | Non-monotonic | **INCONCLUSIVE (FIFO banned)** |
| **H7** | `Zhang`-split recency interpolation $\alpha^* \in (0,1)$ | Beats pure log/lin `>= 5 pp` | Boundary optimum | **INCONCLUSIVE (formula-only)** |
| **H8** | `R_sam` CFAR lossy trigger | `r_fire <= 0.33%`, `dPPL <= +0.3%` | Fails entropy baseline | **INCONCLUSIVE (formula-only)** |
| **H9** | Phase-split `L*(M)` & `counts_ev` drain $f_{\text{bubble}}$ | `L*` err `<= 15%`; bubble `< 8%` | `L*` err `> 15%` | **KILL (`v2.0 L*`) / REVISED (`counts_ev` `<1%` @ GEMM)** |
| **H10** | `fp32_hoisted` vs `fp64_hoisted` vs `bf16_ring` & flush | `>= 1.4x`, `LPIPS` ok, flush `>= 40%` | `bf16` error blowup | **PASS (`f32h` `2.34–2.60x` vs `f64h` & flush) / KILL (`bf16_ring`)** |
| **H11** | `beta * ||k||^2 <= 2`, `alpha=0`, `a_log < 88.72` | `rho_exc <= 5.0`, zero NaN/Inf | Unclamped overflow | **INCONCLUSIVE (math confirmed)** |
| **H12** | `Parareal` $K < K_{\max}$ (`0.05, 0.01`) & `MoE-Spec` `TV==0` | `S_par > 1`, `TV == 0` | `S_par <= 1` | **INCONCLUSIVE (formula-only)** |
| **H13** | Equal-work joint `(k*, L_chunk*, U_MoE)` & `VIF <= 5` | `>= 15%` p99, `>= 10%` gp, `C_s^2>=4`, `VIF<=5` | `VIF > 5` or `< 3%` | **PARTIAL / TRADE-OFF (`p99 -62.49%`, `gp -19.61%`) / KILL (monomial VIF)** |
| **H14** | `BW(QD, B_slab)` cliff & `s_req >= 1 - phi_xfer` | `>= 8x` vs `4K QD=1`, `WA <= 1.3` | `< 2x` cliff | **PASS (`87.430x`) / INCONCLUSIVE (FTL WA)** |
| **H15** | 1D TMA / 4-CTA DSMEM vs `__ldg` (independent parity) | `>= 1.15x` in high-reuse regime | `<= 1.0x` | **KILL (1D `4 KiB`/row kernel)** |
| **H16** | Hybrid `(b_kv, b_gdn)` + EF recurrence error | `<= 0.05` nats @ `<= 40%` mem | `(4,4) == (4,8)` | **PARTIAL / DIRECTIONAL PASS (sim; `rel_l2` only, no nats, `75/25=43.75% > 40%`)** |
| **H17** | `BraidKV` `RLS (lambda=0.96)` + bounded-`[0,1]` `ADWIN` | MAPE `<= 15%`, recovery `<= 20` | `> 30%` or `> 80` steps | **PASS (`gradual` RLS) / PARTIAL (`shock` ADWIN `6` resets, `64.23%`)** |
| **H18** | `sm_87` UMA `r_T2 + r_T3 <= BW_eff` & L2 arena | Tracks `<= 12%`, `>= 25%` drop cut | No L2 benefit | **PARTIAL PASS (L2 & `98.11 GB/s`) / NEUTRAL (`stnp`) / INCONCLUSIVE (`gpu_drop_pct`)** |
