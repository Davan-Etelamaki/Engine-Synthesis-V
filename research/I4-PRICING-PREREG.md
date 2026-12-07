# I-4 — Draft-budget EV pricing: methodology pre-registration

Filed 2026-12-08 21:53Z, BEFORE any boot #2/#3 cost-side datum is opened. Mirrors the §8
discipline: any formula/threshold edit after data contact demotes the dependent claims to
exploratory. Binding basis: ledger row I-4 ADAPT verdict (message:7cecca91) incl. FIX-1
tax term, FC1 single-row restriction, sequenced after I-5 telemetry lane (no fork).

## Estimand
Per cell (ctx_bucket × corpus), the draft budget `k* = argmax_k EV(accepted tokens per target
forward)` under target-cost model `L(T) = D·(1 + γT) + c·κ·T`, where:
- `D` — measured target-forward latency, EMA(α=0.2) (controller-parity smoothing);
- `c·κ·T` — FIX-1 canon-bonus-forward tax term. Denominators from boot #2, no modeling shortcuts:
  per-forward cost `c` from ratified step-count estimator (0.0316 fwd/token canon, re-fit on
  leg-a rows), tax magnitude from leg-(d) true-off (`replay_gate_rounds=100000 ∧ draft_tokens=0`)
  minus leg-(b) gate-OFF/draft-on at identical corpus+ctx; δ estimated, not assumed zero;
- `γ` — accept-decay fit (LMS) over recorded per-round accept rates, with the ratified
  correction: never-offered aged tokens decay −1 %/round.

## Inputs (pulled, not recomputed)
truth-set REQ_SERIES rows from `proofs/boot2_phase1/` + `proofs/boot3_graphoff/` pulls, scored
first via `score_arm_set.py --selftest` gate; by-source accepted/proposed series give per-corpus
acceptance profiles (shares per the attribution contract — accepted_by_source[s]/Σ accepted).

## Protocol
1. Replay only single-row episodes (FC1; rows==1 battery shape; multi-row episodes excluded and
   their exclusion count reported).
2. Compute per-cell `k*` from logged propose/accept + step telemetry; compare against widths
   actually used (`target_width` history in row readbacks).
3. Arm trigger (ratified, per Architect amendment `message:57765c58` 21:56Z): evaluated
   **per corpus × ctx cell** — |k* − used| / used ≥ 0.25 in a cell makes THAT cell a controller
   candidate; cells below trigger are declared no-op. Cross-cell mean is reported only as an
   advisory distribution stat and never drives the arm decision (pooled-nulls discipline; the
   trigger matches the estimand's granularity).
4. Secondary guard (mine, filed pre-data): even above trigger, require replayed-EV uplift
   estimate > measurement noise floor (paired-bootstrap CI excluding zero) before proposing
   implementation.
5. Verdict granularity: per corpus; a sign flip across corpora ⇒ report per-corpus, never pool-
   average (pooled nulls rule).

## Outputs
`I4-PRICING-RESULTS` section in this file: per-cell k* vs used (cell-local arm calls), advisory
cross-cell mean, uplift CI, arm/no-arm call, exclusions. Provenance duty (Architect ask): the
step-count estimator canon 0.0316 fwd/token cites its introducing commit — `5d02554`
(`research/I5-TELEMETRY-ATTRIBUTION.md` §8 context) — beside every use in the results pass. Ratified constants reused verbatim (ā = 1.2152; proposed/accepted ≈ 8.24 sanity
tripwire — replays implying outside ±20 % of ratified telemetry get re-checked, not believed).
