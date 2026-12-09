# Flip runbook — ws :8888 switches to engine-synthesis-v

Compiled by @Documentation Specialist, 2026-12-08T16:4xZ (UTC; ws local = Eastern). Assignment: thread:8b040ea2-2708-4a35-8fa8-6f04df976b24 message of 00:25 +08.
Every claim below was re-verified against the live ledger this turn — sources in the table at the bottom.

**What the flip is.** Hand production on :8888 from the TabbyAPI/EXL3 launcher to the engine-synthesis-v engine. Model pack and client-visible served id stay identical (`~/models/exl3/workstation` → `3.05bpw_uncensored_ng3`; served id `workstation`) — only the engine changes. The :8888 restart is the Human's alone (estate law); binary deployment ("step-0") precedes the flip and is agents' work.

## Gate — nothing below starts before all four hold

1. Phases 1–4 rows green on the **final** binaries and the GA re-forge window PASS (registry `research/PRODFIX-REGISTRY-20261208.md`: "Cutover only after Phase 4 green on FINAL binaries"; legacy pins `7d329a40…`/`ffe18f13…` and baseline `ec5294b7b1c41a85` are retired for forward grading).
2. Flip package deployed into ws `bin/`: pair hashes = flip-package `PINS.txt`, with the standing fatbin arch inventory line (zero standalone PTX — P4-episode provenance law). *Erratum 2026-12-09: the pinned kit carries `11×sm_89 + 11×sm_120` (not 10+10) — the eleventh entry is documented kernel growth from the merge-set norm-rope family; zero PTX stands.*
3. Supervised ws window open (~1–2 h, tabby stopped) — the Human's gate.
4. PM's one-shot **@human flip message** = GO. No verbal substitute.

## 0. Witness (read-only, before touching anything)

- Incumbent prod = TabbyAPI/EXL3, running foreground in the Human's launcher terminal: `$LAUNCHERS_DIR/launchQwen38-FlashNext-EXL3.sh` (`exec <venv>/bin/tabbyAPI --config …`).
- Deployed pair: `cd $ESV_ROOT && sha256sum bin/engine-synthesis bin/libes_kernels.so` → match flip-package PINS.txt. Arch: `cuobjdump --list-elf bin/libes_kernels.so | grep -oE 'sm_[0-9]+' | sort | uniq -c` → `11 sm_89`, `11 sm_120`, zero PTX (see gate §2 erratum).
  *FINAL PAIR (staged 2026-12-09 21:15+08, OPS message:ea933e63): engine `7b12019ee23b57bb40688571171ed2403ec5fa6dddd36dfc30fa66399cf1f10f` + dual-arch libes `ae736530d3f44567af472e3e3dc0ffe64dbd5bc0a98af099d3641d26f3f3c809` (11×sm_89+11×sm_120, zero PTX; source `61c9004`). This replaces the earlier single-arch and Dec-8 figures; outgoing pair preserved as `*.pre-flip-20261209` siblings.*
  *Drafting-time state (16:39Z): deployed = engine `abbb69d5eb4dd77f…`, libes `b97e924639d19d9b…` — a post-step-0 rebuild, not yet the final pair. Re-deploy of the certified flip pair into `bin/` is part of the flip package.*
- Launcher integrity: `sha256sum scripts/launchQwen38-FlashNext-ESV.sh` → sha16 `749f77b3542876dc` (content of commit `76a2ebf`; pins `LD_LIBRARY_PATH` to deployed `bin/`).
- libes resolution proof: `LD_LIBRARY_PATH=$PWD/bin ldd bin/engine-synthesis | grep libes_kernels` → must resolve inside deployed `bin/`.

## 1. Rehearsal — DRY_RUN (CPU-only plan, never boots)

- **Ahead of the window, while prod serves** (port guard runs before the DRY_RUN exit, so use a spare port):
  `ESV_PORT=18898 DRY_RUN=1 bash scripts/launchQwen38-FlashNext-ESV.sh`
  Expect `--plan` budget line (weights 48.78 GiB + kv_pool 27.42 GiB, `fits=true`, spare 9.91 GiB per launcher header's measured values) then `[esv] DRY_RUN complete — not booting.` exit 0.
- **Inside the window, after the stop (step 2a)**: rerun without `ESV_PORT` so the real :8888 guard passes, same expected output. A red plan here = abort to rollback A, no boot attempted.

## 2. The flip — the Human's two commands

- **2a. Stop the old engine**: Ctrl-C in the EXL3 launcher window (foreground `exec` — killing the launcher kills tabby). Confirm `ss -ltn 'sport = :8888'` shows nothing listening.
- **2b. Start the new engine**: `bash $ESV_ROOT/scripts/launchQwen38-FlashNext-ESV.sh`
  No knobs needed; defaults are the ratified prod shape: port 8888 · 6 lanes · seq 393216 · NVFP4 KV · loop-passes 1 · served name `workstation`. The launcher waits up to 120 s for VRAM handover, prints `[esv] booting: served=workstation port=8888 batch=6 seq=393216 cache=NVFP4 loop=1`, then serves in the foreground.

## 3. First-minute verification (agents assist; restart authority stays Human's)

- `curl -s http://127.0.0.1:8888/v1/model` → 200 (liveness route); `/v1/models` → 200 JSON naming `workstation`.
- Boot log clean — no `FAIL_LOUD`, no fault lines; process stays up.
- Known trap: `prod_health.sh` (launchers) greps tabby-era process patterns (`main.py` / `bin/tabbyAPI`) — after the flip it reads DOWN while ESV is healthy. Judge :8888 life by listener + `/v1/model` until the witness is updated (flagged to @OPS Engineer for the window kit).

## 4. GA hour on :8888 (agents run; bars from gates doc §11)

Capture-resolution proof first (step-0's ldd line, re-taken in deployed `bin/`), then the registered sequence: GA driver `dur 1800` against :8888, 6 lanes, same config → `ga_score.awk` GA-2 bands (aggregate ≥200 tok/s floor, spec band 200–250; per-lane medians 50–60; single-lane peak ≥200 — testbed ran 3–9 % under the aggregate floor at soak-60 s, production workload is the judge); GA-3 = zero restarts (status/gap audit on serve log) + 30-min soak + truth-set jq pass; GA-1 replay in `EXL3_SCHED_MODE=serial` only (I8 law). Receipt cites pair hashes, kit shas (rig v3.1 `0f37a0eb52936aba`, kit v6.1 `e87f838d45c2838a`), fatbin arch inventory, launcher sha16. Any gate red → rollback below immediately, evidence filed the same hour.

## 5. Rollback trio (fastest first)

- **A — Restore known-good service (one-liner).** Ctrl-C the ESV launcher window, relaunch `$LAUNCHERS_DIR/launchQwen38-FlashNext-EXL3.sh`. TabbyAPI/EXL3 serves :8888 again. This is the registered rollback (`gates-doc`: "Red on any gate → rollback one-liner (relaunch EXL3 launcher)"; also the ESV launcher's own header).
- **B — Previous ESV pair (ws-local downgrade).** Restore `bin.pre-flip-20261208/` (present and hashed this turn: engine `67962f354337…`, libes `fc9ec6fce3bf…`, the step-0 incumbent). Move the current `bin/` pair aside into a dated folder — never overwrite in place, forensics first — copy the backup pair into `bin/`, relaunch via the ESV launcher. An older layer exists at `bin/pre-taps-20261208/` (Dec-7 pair).
- **C — sm89-host preserved bins (testbed continuity, no ws involvement).** `~/.scratch_le/sealkv_ebeee01/` (SealKV pair, pins engine `6fb875f70168` / libes `d534278fddac`), `~/.scratch_le/landing_bin/` + `~/.scratch_la/p4_bin/` (dual-arch pair `7d329a40…`/`ffe18f13…`). After any ws rollback these same bytes re-run the gate battery on sm89-host immediately.

**Standing cautions:** prod boot is one-shot (owner law — everything above green before step 2b, no config changes mid-window); never edit files on sm89-host in place (ws law); timestamps in receipts in UTC, Eastern in Human-facing notes.

## Verification table (recomputed live at 2026-12-08T16:3xZ @ origin/main `e4d07e1`)

| Claim | Source | Status |
|---|---|---|
| Launcher sha16 `749f77b3542876dc`, commit `76a2ebf` | recomputed on worktree @ tip; corroborated by `ga_kit/README.md` §Ops line + `evidence/gates/20261208T1130Z_p4-artifact-defect-episode/payload/inventory/runpath_audit_flip_package.txt` | ✓ |
| DRY_RUN/`--plan`/port-guard/VRAM-wait behavior & defaults | `scripts/launchQwen38-FlashNext-ESV.sh`:9–14, 29–31, 33–35, 37–44, 46–55 | ✓ |
| EXL3 rollback target exists, foreground tabbyAPI exec | `$LAUNCHERS_DIR/launchQwen38-FlashNext-EXL3.sh` (tail: `exec …/bin/tabbyAPI --config`) | ✓ |
| `bin.pre-flip-20261208/` preserved + hashes; `bin/pre-taps-20261208/` beneath | live `ls` + `sha256sum`; EPISODE.md "Flip step-0 EXECUTED" ¶ | ✓ |
| Deployed `bin/` = final dual-arch pair (staged 2026-12-09 21:15+08; see §0 FINAL PAIR) | `sha256sum bin/*` per OPS declaration vs `deploy_pins.txt` | ✓ |
| GA hour recipe, §11 bars, rollback one-liner | `.scratch/qa/ga_kit/README.md` line 22; `evidence/ga/20261208T130108Z_ga-window-pass/verdict.md` §GA-2/§GA-3/OVERALL | ✓ |
| Cutover rule + pin/baseline retirements | `research/PRODFIX-REGISTRY-20261208.md` header | ✓ |
| Fatbin arch-inventory standing law | EPISODE.md "Remedy and standing ruling" | ✓ |
| `prod_health.sh` tabby-era blindness post-flip | script head: `pgrep -f "[m]ain\.py\|[/]bin/[t]abbyAPI"` | ⚠ flagged §3 |

## ERRATUM 2026-12-09 late night — flip VETOED / shelved (external audit NO-GO, @human ruling message chain 23:19–23:23+08)
Tonight's flip does not execute. :8888 stays on the incumbent; the staged dual-arch pair in `bin/` is untouched and inert. The procedure below REMAINS VALID as the future flip recipe but is GATED behind the new launch floor (registry "External audit verdict" section): FULL 6-sequence + dynamic-context + FULL-content-window validation on sm89-host Qwen4-35B and Jetson, D-5 parity closed, and measured perf superiority vs the sm89-host 35B incumbent baseline — full feature parity, full validation, no partial batches. The §launch-config note (`ESL_BATCH=1 ESL_SEQ=65536`) is now explicitly a blocker to clear via the spill tier (task:08d4c333), not an acceptable prod config at flip time.
