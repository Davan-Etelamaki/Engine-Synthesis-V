# Tap-Trace Mode T Contract Notes

Technical contract edges for Mode T (`tap_trace --golden`) comparisons against reference traces:

1. **`moe_out` stage coverage** — Dense test models without MoE layers emit zero `moe_out` sites; the trace comparator grades only the stages present in both traces.
2. **`rewind_event` derivation** — Rewind rows (`{"kind":"rewind_event","forced":true}`) may be derived from serve-log markers or banked-receipt structure; whichever basis is used is recorded in the trace manifest.
3. **Reference prefill boundary (`pt - 1` tokens)** — Reference captures that prefill `len(prompt) - 1` tokens emit `pt - 1` rows in step 1 and the final prompt token in step 2. Joining step 1 (`0..pt-2`) with step 2 (`pt-1`) aligns 1:1 by token position with full-prompt prefill (`0..pt-1`).
4. **Eager execution for tap capture** — Graph capture is disabled (`EXL3_FWD_GRAPH=0`) when capturing reference activation taps so per-layer instrumentation executes on every step.
5. **Tie-region argmax divergence** — Unconstrained greedy generation can diverge at near-tie logits across implementations; numerical equivalence is graded on teacher-forced traces rather than unconstrained long rollouts.
6. **Vanilla vs. adapted graph semantics** — Plain dense checkpoints (containing only standard `embed_tokens`, `self_attn`, `mlp`, `norm`, `lm_head` tensors) may differ slightly from adapted graph paths (e.g., YaRN/QSA wiring) in intermediate layers while maintaining high cosine similarity (`min-cos > 0.999`).
